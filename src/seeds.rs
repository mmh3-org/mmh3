//! Independent noise streams for a group of text-conditioned Metal samples.

use mmh3_core::dit::{
    inputs::{DitInputs, VideoPass},
    layout::PackedLayout,
    sampler::{Sampler, Schedule},
    sparse::SparseAttention,
};
use mmh3_core::{random::NormalSampler, tensor::Tensor};
use mmh3_metal::{dit::MetalDit, vae::dwd::DwdFeatures};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(crate) struct Batch {
    seeds: Vec<u64>,
    size: usize,
}

#[derive(PartialEq, Eq, Hash)]
enum Destination {
    Existing(u64, u64),
    New(PathBuf),
}

impl Destination {
    fn resolve(path: &Path) -> std::io::Result<Self> {
        use std::os::unix::fs::MetadataExt;
        match path.metadata() {
            Ok(file) => Ok(Self::Existing(file.dev(), file.ino())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                // A broken symlink could start pointing at an output as soon as it is created.
                if path.is_symlink() {
                    return Err(error);
                }
                let path = std::path::absolute(path)?;
                let name = path
                    .file_name()
                    .ok_or_else(|| std::io::Error::other("missing output name"))?;
                let parent = path
                    .parent()
                    .ok_or_else(|| std::io::Error::other("missing output directory"))?;
                Ok(Self::New(parent.canonicalize()?.join(name)))
            }
            Err(error) => Err(error),
        }
    }
}

impl Batch {
    pub fn parse(options: &HashMap<&str, &str>) -> Result<Option<Self>, Box<dyn Error>> {
        let Some(list) = options.get("seeds") else {
            if options.contains_key("batch-size") {
                return Err("--batch-size needs --seeds".into());
            }
            return Ok(None);
        };
        if options
            .get("devices")
            .is_some_and(|cards| cards.contains(','))
        {
            return Err("--seeds needs one local device".into());
        }
        if options.contains_key("seed") {
            return Err("give --seed or --seeds, not both".into());
        }
        for name in [
            "worker",
            "local-worker",
            "first-frame",
            "last-frame",
            "reference",
            "reference-video",
            "reference-audio",
        ] {
            if options.contains_key(name) {
                return Err(
                    format!("--seeds needs local text conditioning, without --{name}").into(),
                );
            }
        }
        let size = crate::cli::option_number(options, "batch-size", 2)?;
        if size == 0 {
            return Err("--batch-size must be positive".into());
        }
        let mut seeds = Vec::new();
        let mut distinct = HashSet::new();
        for value in list.split(',') {
            let seed = value
                .parse::<u64>()
                .ok()
                .filter(|_| value.bytes().all(|digit| digit.is_ascii_digit()))
                .ok_or("--seeds takes comma-separated integers")?;
            if !distinct.insert(seed) {
                return Err(format!("duplicate seed {seed}").into());
            }
            seeds.push(seed);
        }
        let template = options.get("out").ok_or("--seeds needs --out")?;
        if !Path::new(template)
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.contains("{seed}"))
        {
            return Err("--seeds needs {seed} in the --out filename".into());
        }
        for name in ["save-latent", "save-draft", "resume-draft"] {
            if options.contains_key(name) {
                return Err(format!("--{name} takes a single --seed").into());
            }
        }
        let batch = Self { seeds, size };
        batch.check_destinations(template, options.get("save-context").copied())?;
        Ok(Some(batch))
    }

    pub fn check_destinations(
        &self,
        template: &str,
        context: Option<&str>,
    ) -> Result<(), Box<dyn Error>> {
        let mut destinations = HashSet::new();
        if let Some(path) = context {
            destinations.insert(Destination::resolve(Path::new(path))?);
        }
        for &seed in &self.seeds {
            let path = Self::path(template, seed);
            if !destinations.insert(Destination::resolve(&path)?) {
                return Err(format!("{} shares a file with another output", path.display()).into());
            }
        }
        Ok(())
    }

    pub fn has_next(&self, seed: u64) -> bool {
        self.seeds.last() != Some(&seed)
    }

    pub fn first(&self) -> u64 {
        self.seeds[0]
    }

    pub fn path(template: &str, seed: u64) -> PathBuf {
        let path = Path::new(template);
        path.with_file_name(
            path.file_name()
                .and_then(|name| name.to_str())
                .expect("checked output filename")
                .replace("{seed}", &seed.to_string()),
        )
    }

    pub fn sample(
        &self,
        dit: &MetalDit,
        context: &Tensor,
        sampling: Sampling<'_>,
        mut finish: impl FnMut(u64, Tensor, Tensor, Option<DwdFeatures>) -> Result<(), Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let prepared = dit.prepare_text(context)?;
        let Sampling {
            full,
            audio,
            shift_video,
            shift_audio,
            schedule,
            sampler,
            options,
            draft_steps,
            draft,
            sparse,
            dwd,
        } = sampling;
        let steps = schedule.steps();
        let mut size = self.size.min(self.seeds.len());
        if size > 1 {
            let layout =
                PackedLayout::text_to_video(context.shape[0], full[1], full[2], full[3], audio[2]);
            let capacity = dit.batch_capacity(&layout)?;
            if capacity < size {
                println!("reducing the batch from {size} to {capacity} seeds to fit in memory");
                size = capacity;
            }
        }
        let video = draft.initial(full);
        for seeds in self.seeds.chunks(size) {
            let mut noises: Vec<_> = seeds.iter().copied().map(NormalSampler::new).collect();
            let mut inputs: Vec<_> = noises
                .iter_mut()
                .map(|noise| DitInputs {
                    video: Tensor::new(video.clone(), noise.samples(video.iter().product())),
                    audio: Tensor::new(audio.clone(), noise.samples(audio.iter().product())),
                    context: context.clone(),
                    context_modalities: Vec::new(),
                    keyframes: Vec::new(),
                    references: Vec::new(),
                    sigma: schedule.video[0],
                    shift_video,
                    shift_audio,
                })
                .collect();
            println!("sampling seeds {seeds:?}");
            let mut results = Vec::new();
            for step in 0..steps {
                let started = Instant::now();
                for input in &mut inputs {
                    input.sigma = schedule.video[step];
                }
                let routing = crate::models::phase_attention(options, sparse, step < draft_steps)
                    .filter(|s| s.applies_to_step(step, steps));
                let pass = if dwd && step + 1 == steps {
                    VideoPass::Dwd
                } else if step < draft_steps
                    && let Some(timeline) = draft.temporal
                {
                    VideoPass::TemporalDraft(timeline)
                } else {
                    VideoPass::Velocity
                };
                results = prepared.forward_batch_pass(&inputs, routing.as_ref(), pass)?;
                let update = crate::generation::SamplingStep {
                    step,
                    draft_steps,
                    sampler,
                    sigmas: &schedule.video,
                    draft,
                };
                for ((input, noise), (out, _)) in inputs.iter_mut().zip(&mut noises).zip(&results) {
                    update.video(&mut input.video, &out.video, noise, options)?;
                    if !out.audio.is_empty() {
                        update.advance(&mut input.audio, &out.audio, noise, &schedule.audio);
                    }
                }
                println!(
                    "step {}/{steps} for {} seeds in {:.3} s",
                    step + 1,
                    seeds.len(),
                    started.elapsed().as_secs_f64()
                );
            }
            for ((&seed, input), (_, features)) in seeds.iter().zip(inputs).zip(results) {
                finish(seed, input.video, input.audio, features)?;
            }
        }
        Ok(())
    }
}

pub(crate) struct Sampling<'a> {
    pub full: Vec<usize>,
    pub audio: Vec<usize>,
    pub shift_video: f32,
    pub shift_audio: f32,
    pub schedule: &'a Schedule,
    pub sampler: Sampler,
    pub draft_steps: usize,
    pub draft: crate::generation::DraftGrid,
    pub options: &'a HashMap<&'a str, &'a str>,
    pub sparse: Option<SparseAttention>,
    pub dwd: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_path_per_distinct_seed() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("{seed}");
        std::fs::create_dir(&dir).unwrap();
        let template = dir.join("image-{seed}.png");
        let template = template.to_str().unwrap();
        let mut options = HashMap::from([("out", template), ("seeds", "20,7,0")]);
        let batch = Batch::parse(&options).unwrap().unwrap();
        assert_eq!(batch.seeds, [20, 7, 0]);
        assert_eq!(Batch::path(template, 7), dir.join("image-7.png"));
        for value in [
            "",
            "5,05",
            "+5,6",
            "1,",
            "-1,2",
            "6,abc",
            "18446744073709551616",
        ] {
            options.insert("seeds", value);
            assert!(Batch::parse(&options).is_err());
        }
    }

    #[test]
    fn context_must_not_alias_a_seed_output() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let template = dir.join("out-{seed}.mp4");
        let out = dir.join("out-3.mp4");
        let check = |path: &Path| {
            Batch::parse(&HashMap::from([
                ("out", template.to_str().unwrap()),
                ("seeds", "2,3"),
                ("save-context", path.to_str().unwrap()),
            ]))
            .is_err()
        };
        std::fs::create_dir(dir.join("sub")).unwrap();
        assert!(check(&dir.join("sub/../out-3.mp4")));
        assert!(!check(&dir.join("context.bin")));
        let link = dir.join("link");
        std::os::unix::fs::symlink(&out, &link).unwrap();
        assert!(check(&link));
        std::fs::write(&out, []).unwrap();
        assert!(check(&link));
        let hard = dir.join("hard");
        std::fs::hard_link(&out, &hard).unwrap();
        assert!(check(&hard));
        let absolute = std::path::absolute("out-3.mp4").unwrap();
        let options = HashMap::from([
            ("out", "out-{seed}.mp4"),
            ("seeds", "2,3"),
            ("save-context", absolute.to_str().unwrap()),
        ]);
        assert!(Batch::parse(&options).is_err());
    }

    #[test]
    fn outputs_cannot_share_an_existing_file() {
        let temp = tempfile::tempdir().unwrap();
        let template = temp.path().join("out-{seed}.png");
        let options = HashMap::from([("out", template.to_str().unwrap()), ("seeds", "1,2")]);
        let first = temp.path().join("out-1.png");
        let second = temp.path().join("out-2.png");
        std::fs::write(&first, []).unwrap();
        std::fs::hard_link(&first, &second).unwrap();
        assert!(Batch::parse(&options).is_err());
        std::fs::remove_file(&second).unwrap();
        std::os::unix::fs::symlink(&first, &second).unwrap();
        assert!(Batch::parse(&options).is_err());
        std::fs::remove_file(&second).unwrap();
        std::fs::write(&second, []).unwrap();
        assert!(Batch::parse(&options).is_ok());
    }

    #[test]
    fn rechecks_a_new_context_using_the_filesystem_name_rules() {
        let temp = tempfile::tempdir().unwrap();
        let template = temp.path().join("out-{seed}.png");
        let context = temp.path().join("OUT-2.PNG");
        let out = template.to_str().unwrap();
        let save = context.to_str().unwrap();
        let options = HashMap::from([("out", out), ("seeds", "1,2"), ("save-context", save)]);
        let batch = Batch::parse(&options).unwrap().unwrap();
        std::fs::write(&context, []).unwrap();
        assert_eq!(
            batch.check_destinations(out, Some(save)).is_err(),
            temp.path().join("out-2.png").exists()
        );
    }

    #[test]
    fn unsafe_or_unsupported_combinations_are_refused_before_loading() {
        for (key, value) in [
            ("seed", "2"),
            ("devices", "0,0"),
            ("devices", "0,1"),
            ("out", "out.mp4"),
            ("batch-size", "0"),
            ("save-latent", "one.safetensors"),
            ("save-draft", "one.safetensors"),
            ("resume-draft", "one.safetensors"),
            ("save-context", "out-3.mp4"),
            ("local-worker", ""),
            ("reference-audio", "sound.wav"),
            ("reference-video", "clip.mp4"),
            ("last-frame", "picture.jpg"),
            ("worker", "example"),
            ("reference", "input.png"),
        ] {
            let mut options = HashMap::from([("out", "out-{seed}.mp4"), ("seeds", "2,3")]);
            options.insert(key, value);
            assert!(Batch::parse(&options).is_err(), "{key}");
        }
        assert!(Batch::parse(&HashMap::from([("batch-size", "2")])).is_err());
        assert!(Batch::parse(&HashMap::new()).unwrap().is_none());
    }
}
