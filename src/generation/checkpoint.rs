//! Pause before spatial enlargement and re-noising. The VAE sees the clean predictions.
//! The next diffusion step needs the original noisy audio and its velocity instead.

use super::{SamplingStep, Settings, session_adapters};
use crate::models::{DIT_FILE, option_path};
use mmh3_core::{
    dit::sampler::euler_step,
    random::NormalSampler,
    safetensors::{DType, SafeTensors, write_f32},
    tensor::Tensor,
};
use std::{collections::HashMap, error::Error, path::Path};

pub(super) fn validate(
    options: &HashMap<&str, &str>,
    settings: &Settings,
) -> Result<(), Box<dyn Error>> {
    let save = options.get("save-draft");
    let resume = options.get("resume-draft");
    if save.is_none() && resume.is_none() {
        return Ok(());
    }
    if settings.draft_steps == 0 {
        return Err("saving or resuming a draft requires --draft-steps".into());
    }
    if resume.is_some()
        && (save.is_some()
            || ["prompt", "prompt-file", "context"]
                .iter()
                .any(|name| options.contains_key(name)))
    {
        return Err("--resume-draft supplies its own context and cannot save another draft".into());
    }
    if let Some(path) = save
        && Path::new(path).try_exists()?
    {
        return Err(format!("draft already exists: {path}").into());
    }
    if let Some(path) = resume
        && !Path::new(path).is_file()
    {
        return Err(format!("--resume-draft needs an existing file: {path}").into());
    }
    if let Some(path) = save.or(resume) {
        check_output(options, Path::new(path))?;
    }
    Ok(())
}

fn check_output(options: &HashMap<&str, &str>, draft: &Path) -> Result<(), Box<dyn Error>> {
    let Some(out) = options.get("out").map(Path::new) else {
        return Ok(());
    };
    let normalise = |path: &Path| -> std::io::Result<_> {
        let path = std::path::absolute(path)?;
        match (path.parent(), path.file_name()) {
            (Some(parent), Some(name)) => Ok(parent.canonicalize()?.join(name)),
            _ => Ok(path),
        }
    };
    let same = if draft.try_exists()? && out.try_exists()? {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let (a, b) = (draft.metadata()?, out.metadata()?);
            (a.dev(), a.ino()) == (b.dev(), b.ino())
        }
        #[cfg(not(unix))]
        {
            draft.canonicalize()? == out.canonicalize()?
        }
    } else {
        normalise(out)? == normalise(draft)?
    };
    if same {
        return Err("the draft checkpoint and output video need different paths".into());
    }
    Ok(())
}

fn check_values(name: &str, data: &[f32]) -> Result<(), String> {
    if data.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(format!("non-finite draft {name} tensor"))
    }
}

fn metadata(
    options: &HashMap<&str, &str>,
    settings: &Settings,
) -> Result<Vec<(&'static str, String)>, Box<dyn Error>> {
    let path = option_path(options, "dit", DIT_FILE)?;
    let dit = crate::worker::digest(&SafeTensors::open(Path::new(&path))?);
    let adapters = session_adapters(options)?
        .iter()
        .map(|a| format!("{}:{}:{}", a.digest, a.strength, a.mode))
        .collect::<Vec<_>>()
        .join(",");
    let sigmas = |values: &[f32]| {
        values
            .iter()
            .map(f32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    let shape = settings.shape;
    Ok(vec![
        ("format", "mmh3-draft-v1".into()),
        (
            "canvas",
            format!("{}x{}x{}", shape.width, shape.height, shape.frames),
        ),
        ("seed", settings.seed.to_string()),
        ("draft_steps", settings.draft_steps.to_string()),
        (
            "draft_mode",
            options
                .get("draft-mode")
                .copied()
                .unwrap_or("spatial")
                .into(),
        ),
        (
            "sampler",
            options.get("sampler").copied().unwrap_or("euler").into(),
        ),
        ("video_schedule", sigmas(&settings.schedule.video)),
        ("audio_schedule", sigmas(&settings.schedule.audio)),
        (
            "shifts",
            format!("{},{}", settings.shift_video, settings.shift_audio),
        ),
        ("dit", dit.to_string()),
        ("adapters", adapters),
        ("patch", options.contains_key("patch").to_string()),
        ("dwd", options.contains_key("dwd").to_string()),
    ])
}

pub(super) struct Draft {
    pub video: Tensor,
    pub audio: Tensor,
    pub audio_velocity: Vec<f32>,
    pub noise: NormalSampler,
}

impl Draft {
    pub fn save(
        &self,
        path: &Path,
        options: &HashMap<&str, &str>,
        settings: &Settings,
        context: &Tensor,
    ) -> Result<(), Box<dyn Error>> {
        let mut fields = metadata(options, settings)?;
        fields.push(("noise", self.noise.checkpoint()));
        let fields = fields
            .iter()
            .map(|(k, v)| (*k, v.as_str()))
            .collect::<Vec<_>>();
        let tensors = [
            (
                "video",
                self.video.shape.as_slice(),
                self.video.data.as_slice(),
            ),
            ("audio", &self.audio.shape, &self.audio.data),
            ("audio_velocity", &self.audio.shape, &self.audio_velocity),
            ("context", &context.shape, &context.data),
        ];
        for (name, _, data) in tensors {
            check_values(name, data)?;
        }
        let temp = tempfile::NamedTempFile::new_in(path.parent().ok_or("invalid draft path")?)?;
        write_f32(temp.path(), &tensors, &fields)?;
        temp.persist_noclobber(path)?;
        // Case and Unicode aliases may only resolve to the same file once it exists.
        if let Err(error) = check_output(options, path) {
            std::fs::remove_file(path)?;
            return Err(error);
        }
        Ok(())
    }

    pub fn load(
        path: &Path,
        options: &HashMap<&str, &str>,
        settings: &Settings,
        text_dim: usize,
    ) -> Result<(Tensor, Self), Box<dyn Error>> {
        let file = SafeTensors::open(path)?;
        let field = |key: &str| {
            file.metadata()
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.as_str())
        };
        for (name, expected) in metadata(options, settings)? {
            if field(name) != Some(&expected) {
                return Err(format!("draft {name} does not match this generation").into());
            }
        }
        let noise = field("noise")
            .and_then(NormalSampler::restore)
            .ok_or("invalid draft noise state")?;
        let read = |name: &str, shape: &[usize]| -> Result<Tensor, String> {
            let info = file
                .get(name)
                .ok_or_else(|| format!("missing draft {name}"))?;
            if info.dtype != DType::F32 || info.shape != shape {
                return Err(format!("invalid draft {name} tensor"));
            }
            let tensor = Tensor::load(&file, info)?;
            check_values(name, &tensor.data)?;
            Ok(tensor)
        };
        let tokens = file
            .get("context")
            .and_then(|info| info.shape.first())
            .copied()
            .filter(|&n| n > 0)
            .ok_or("missing draft context tokens")?;
        let context = read("context", &[tokens, text_dim])?;
        let shape = settings.preview_shape(options)?;
        let draft = Self {
            video: read("video", &shape.video_latent_shape())?,
            audio: read("audio", &shape.audio_latent_shape())?,
            audio_velocity: read("audio_velocity", &shape.audio_latent_shape())?.data,
            noise,
        };
        Ok((context, draft))
    }

    pub fn preview(mut self, settings: &Settings) -> (Tensor, Tensor) {
        let sigma = settings.schedule.audio[settings.draft_steps - 1];
        euler_step(&mut self.audio.data, &self.audio_velocity, sigma, 0.0);
        (self.video, self.audio)
    }

    pub fn finish(
        self,
        options: &HashMap<&str, &str>,
        settings: &Settings,
    ) -> Result<(Tensor, Tensor, NormalSampler), Box<dyn Error>> {
        let Self {
            mut video,
            mut audio,
            audio_velocity,
            mut noise,
        } = self;
        let update = SamplingStep::new(
            settings.draft_steps - 1,
            settings,
            settings.draft_grid(options, false)?,
        );
        update.restart(&mut video, &mut noise, options)?;
        update.advance(
            &mut audio,
            &audio_velocity,
            &mut noise,
            &settings.schedule.audio,
        );
        Ok((video, audio, noise))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/dit_tiny.safetensors"
    );

    fn options() -> HashMap<&'static str, &'static str> {
        HashMap::from([
            ("width", "128"),
            ("height", "64"),
            ("frames", "22"),
            ("steps", "4"),
            ("draft-steps", "2"),
            ("dit", FIXTURE),
            ("seed", "7"),
        ])
    }

    #[test]
    fn a_saved_draft_continues_the_video_audio_and_noise_exactly() {
        let dir = tempfile::tempdir().unwrap();
        for mode in ["spatial", "temporal", "both"] {
            for sampler in ["euler", "renoise"] {
                let path = dir.path().join(format!("{mode}-{sampler}.safetensors"));
                let mut options = options();
                options.insert("draft-mode", mode);
                options.insert("sampler", sampler);
                let settings = Settings::parse(&options, &[]).unwrap();
                let shape = settings.preview_shape(&options).unwrap();
                let expected = if mode == "temporal" {
                    (128, 64, 22)
                } else {
                    (64, 32, 22)
                };
                assert_eq!((shape.width, shape.height, shape.frames), expected);
                let mut noise = NormalSampler::new(7);
                let mut tensor = |shape: Vec<usize>| {
                    Tensor::new(shape.clone(), noise.samples(shape.iter().product()))
                };
                let context = tensor(vec![3, 4]);
                let draft_grid = settings.draft_grid(&options, false).unwrap();
                let grid = draft_grid.video_shape(&settings.shape);
                let mut video = tensor(grid.clone());
                let slope = tensor(grid);
                let audio = tensor(shape.audio_latent_shape());
                let audio_velocity = tensor(shape.audio_latent_shape()).data;
                let mut reference_video = video.clone();
                let mut reference_audio = audio.clone();
                let mut reference_noise = NormalSampler::restore(&noise.checkpoint()).unwrap();
                let update = SamplingStep::new(settings.draft_steps - 1, &settings, draft_grid);
                update
                    .video(
                        &mut reference_video,
                        &slope.data,
                        &mut reference_noise,
                        &options,
                    )
                    .unwrap();
                update.advance(
                    &mut reference_audio,
                    &audio_velocity,
                    &mut reference_noise,
                    &settings.schedule.audio,
                );
                update.clean(&mut video, &slope.data).unwrap();
                assert_eq!(video.shape, shape.video_latent_shape());
                let mut draft = Draft {
                    video,
                    audio,
                    audio_velocity,
                    noise,
                };
                let finite = draft.audio_velocity[0];
                draft.audio_velocity[0] = f32::INFINITY;
                assert!(draft.save(&path, &options, &settings, &context).is_err());
                assert!(!path.exists());
                draft.audio_velocity[0] = finite;
                let mut alias = options.clone();
                alias.insert("out", path.to_str().unwrap());
                assert!(draft.save(&path, &alias, &settings, &context).is_err());
                assert!(!path.exists());
                draft.save(&path, &options, &settings, &context).unwrap();
                assert!(draft.save(&path, &options, &settings, &context).is_err());
                let (loaded, restored) = Draft::load(&path, &options, &settings, 4).unwrap();
                assert_eq!(context, loaded);
                let (video, audio, mut noise) = draft.finish(&options, &settings).unwrap();
                let (actual_video, actual_audio, mut actual_noise) =
                    restored.finish(&options, &settings).unwrap();
                assert_eq!(video, reference_video);
                assert_eq!(audio, reference_audio);
                assert_eq!(noise.checkpoint(), reference_noise.checkpoint());
                assert_eq!(actual_video, video);
                assert_eq!(actual_audio, audio);
                assert_eq!(actual_noise.samples(128), noise.samples(128));
                assert!(Draft::load(&path, &options, &settings, 5).is_err());
                options.insert("seed", "8");
                let other = Settings::parse(&options, &[]).unwrap();
                assert!(Draft::load(&path, &options, &other, 4).is_err());
            }
        }
    }

    #[test]
    fn fractional_shifts_keep_the_initial_noise_with_and_without_drafts() {
        let mut options = options();
        options.insert("shift-video", "0.2");
        options.insert("shift-audio", "1e-20");
        for draft_steps in ["2", "0"] {
            options.insert("draft-steps", draft_steps);
            let settings = Settings::parse(&options, &[]).unwrap();
            for sigmas in [&settings.schedule.video, &settings.schedule.audio] {
                assert_eq!(sigmas[0], 1.0);
                assert_eq!(sigmas[4], 0.0);
                assert!(sigmas.windows(2).all(|pair| pair[0] > pair[1]));
            }
        }
    }

    #[test]
    fn invalid_shifts_cannot_start_a_draft() {
        for flag in ["shift-video", "shift-audio"] {
            for value in ["0", "-1", "NaN", "inf"] {
                let mut options = options();
                options.insert(flag, value);
                assert!(Settings::parse(&options, &[]).is_err(), "{flag} {value}");
            }
        }
    }

    #[test]
    fn a_resume_never_accepts_another_prompt_or_a_missing_boundary() {
        let mut options = options();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("draft.safetensors");
        let name = path.to_str().unwrap();
        options.insert("resume-draft", name);
        assert!(Settings::parse(&options, &[]).is_err());
        std::fs::write(&path, b"draft").unwrap();
        assert!(Settings::parse(&options, &[]).is_ok());
        for key in ["prompt", "prompt-file", "context", "save-draft", "out"] {
            options.insert(key, name);
            assert!(Settings::parse(&options, &[]).is_err(), "{key}");
            options.remove(key);
        }
        #[cfg(unix)]
        {
            let alias = dir.path().join("alias.mp4");
            std::fs::hard_link(&path, &alias).unwrap();
            let mut with_alias = options.clone();
            with_alias.insert("out", alias.to_str().unwrap());
            assert!(Settings::parse(&with_alias, &[]).is_err());
        }
        options.remove("draft-steps");
        assert!(Settings::parse(&options, &[]).is_err());
    }
}
