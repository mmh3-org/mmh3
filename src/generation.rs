//! Sampling shared by `mmh3 generate` and `mmh3-tools latent`: the generation settings, the
//! prompt's text states and the DiT's steps from the seed's noise, with the keyframes of
//! first and last frame generation or the reference pictures of reference to video generation.

mod checkpoint;

use crate::audio::load_audio;
use crate::cli::{option_float, option_number, option_values};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::models::load_dit_from;
#[cfg(feature = "cuda")]
use crate::models::save_algorithm_cache;
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::models::{AUDIO_VAE_FILE, video_vae_path};
use crate::models::{DIT_FILE, DitFiles, REFERENCE_DIT_FILE, sparse_attention};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::models::{TEXT_ENCODER_FILE, option_path};
use crate::pictures::load_picture;
use crate::video::{ReferenceClip, block_seconds};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::video::{block_frames, load_clip};
use mmh3_core::dit::draft::TemporalDraft;
use mmh3_core::dit::sampler::{Sampler, Schedule};
use mmh3_core::dit::sparse::SparseMethod;
use mmh3_core::generation::{CANVAS_MULTIPLE, GenerationShape};
use mmh3_core::safetensors::SafeTensors;
use mmh3_core::tensor::Tensor;
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

/// The options that choose what is sampled and with which models.
pub const OPTIONS: &[&str] = &[
    "prompt",
    "prompt-file",
    "context",
    "models",
    "width",
    "height",
    "frames",
    "first-frame",
    "last-frame",
    "reference",
    "reference-audio",
    "reference-video",
    "steps",
    "schedule",
    "sampler",
    "draft-steps",
    "draft-mode",
    "latent-upscaler",
    "seed",
    "shift-video",
    "shift-audio",
    "dit",
    "text-encoder",
    "video-vae",
    "audio-vae",
    "patch",
    "dwd",
    "lora",
    "lora-strength",
    "lora-mode",
    "worker",
    "worker-units",
    "token",
    "attention",
    "attention-precision",
    "linear-precision",
    "sparse-tau",
    "sparse-min-tokens",
    "sparse-start",
    "vsa-sparsity",
    "veda-predictor",
    "veda-sparsity",
    "veda-reference-sparsity",
    "vram-budget",
    "devices",
];

/// The options that stand alone, taking nothing after them.
pub const FLAGS: &[&str] = &["local-worker", "consistent"];

/// A server keeps its models between requests. Images, local DWD and Metal Veda runs use the
/// device table directly. Ordinary video runs borrow its models through a worker.
static KEEPS_MODELS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Keeps the models of the runs this process leads loaded between them.
pub fn keep_models() {
    KEEPS_MODELS.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether this process keeps its models between runs.
pub fn keeps_models() -> bool {
    KEEPS_MODELS.load(std::sync::atomic::Ordering::Relaxed)
}

/// A machine this run may borrow, and what it may be asked for.
pub struct Machine {
    pub address: String,
    /// The capabilities this run will ask it for, which is every one it serves unless
    /// `--worker-units` named fewer.
    pub units: u32,
}

/// A machine of the run and the units it may be asked for, with no address for the worker in this
/// process, which starts only once the run has been checked.
type PlannedMachine = (Option<String>, u32);

/// Every unit there is, for a machine that was named with no units of its own.
fn every_unit() -> u32 {
    use mmh3_core::worker::{
        CAPABILITY_DECODE_AUDIO, CAPABILITY_DECODE_VIDEO, CAPABILITY_DIT_SHARD,
        CAPABILITY_ENCODE_TEXT,
    };

    CAPABILITY_DIT_SHARD
        | CAPABILITY_ENCODE_TEXT
        | CAPABILITY_DECODE_VIDEO
        | CAPABILITY_DECODE_AUDIO
}

/// The units of one `--worker-units`, as the capabilities a worker announces.
fn units(text: &str) -> Result<u32, Box<dyn Error>> {
    use mmh3_core::worker::{
        CAPABILITY_DECODE_AUDIO, CAPABILITY_DECODE_VIDEO, CAPABILITY_DIT_SHARD,
        CAPABILITY_ENCODE_TEXT,
    };

    text.split(',')
        .try_fold(0, |units, unit| -> Result<u32, Box<dyn Error>> {
            Ok(units
                | match unit.trim() {
                    "steps" => CAPABILITY_DIT_SHARD,
                    "prompt" => CAPABILITY_ENCODE_TEXT,
                    "video" => CAPABILITY_DECODE_VIDEO,
                    "audio" => CAPABILITY_DECODE_AUDIO,
                    other => {
                        return Err(format!(
                            "--worker-units takes steps, prompt, video or audio, not {other}"
                        )
                        .into());
                    }
                })
        })
}

/// How far the generation running here has got, and how long its last step took.
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub step: usize,
    pub steps: usize,
    pub seconds: f64,
}

/// What the run here has reached. There is one device and so one run at a time, which is what
/// makes one of these enough to say where it is.
static PROGRESS: std::sync::Mutex<Option<Progress>> = std::sync::Mutex::new(None);

/// Where the generation running here has got to, or None before one has taken a step.
pub fn progress() -> Option<Progress> {
    *PROGRESS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Says what the run here has reached.
pub fn reached(progress: Progress) {
    *PROGRESS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(progress);
}

/// Forgets where the run before this one had got to, so that a run is not reported at a step it
/// has not taken.
pub fn starting() {
    *PROGRESS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
}

/// The seed of the noise keyframes and reference pictures sample from the video VAE's posterior,
/// as the reference pipeline fixes it.
#[cfg(any(feature = "cuda", feature = "metal"))]
const KEYFRAME_POSTERIOR_SEED: u64 = 42;
/// Mixed into the seed for the noise of keyframes and reference pictures, which comes from its own
/// stream so that a seed keeps the target noise it has without them.
#[cfg(any(feature = "cuda", feature = "metal"))]
const KEYFRAME_NOISE_STREAM: u64 = 0x6b65_7966_7261_6d65;
/// The most reference pictures the official pipeline takes.
const MAX_REFERENCE_PICTURES: usize = 9;
/// The most reference sounds the official pipeline takes.
const MAX_REFERENCE_SOUNDS: usize = 3;
/// The most reference clips the official pipeline takes.
const MAX_REFERENCE_CLIPS: usize = 3;
/// Mixed into the seed for the noise of reference clips, so that they take their own stream.
#[cfg(any(feature = "cuda", feature = "metal"))]
const CLIP_NOISE_STREAM: u64 = 0x636c_6970_6e6f_6973;

/// A picture that a frame of the generation starts from or reaches, fitted to the canvas.
pub struct KeyframePicture {
    pub frame_index: usize,
    pub picture: mmh3_core::picture::Picture,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DraftGrid {
    spatial: bool,
    pub(crate) temporal: Option<TemporalDraft>,
}

impl DraftGrid {
    fn parse(
        options: &HashMap<&str, &str>,
        shape: &GenerationShape,
        steps: usize,
    ) -> Result<Self, Box<dyn Error>> {
        if steps == 0 {
            if options.contains_key("draft-mode") || options.contains_key("latent-upscaler") {
                return Err("--draft-mode and --latent-upscaler require --draft-steps".into());
            }
            return Ok(Self::default());
        }
        let (spatial, temporal) = match options.get("draft-mode").copied().unwrap_or("spatial") {
            "spatial" => (true, false),
            "temporal" => (false, true),
            "both" => (true, true),
            _ => return Err("--draft-mode must be spatial, temporal or both".into()),
        };
        if spatial
            && (!shape.width.is_multiple_of(2 * CANVAS_MULTIPLE)
                || !shape.height.is_multiple_of(2 * CANVAS_MULTIPLE))
        {
            return Err(format!(
                "spatial draft steps need a width and height of multiples of {}",
                2 * CANVAS_MULTIPLE
            )
            .into());
        }
        if !spatial && options.contains_key("latent-upscaler") {
            return Err("--latent-upscaler requires a spatial draft".into());
        }
        let temporal = if temporal {
            Some(
                TemporalDraft::new(shape.latent_frames)
                    .ok_or("a temporal draft needs more than two latent frames")?,
            )
        } else {
            None
        };
        Ok(Self { spatial, temporal })
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    pub(crate) fn image(draft_steps: usize) -> Self {
        Self {
            spatial: draft_steps > 0,
            temporal: None,
        }
    }

    fn video_shape(self, shape: &GenerationShape) -> Vec<usize> {
        self.initial(shape.video_latent_shape())
    }

    pub(crate) fn initial(self, mut video: Vec<usize>) -> Vec<usize> {
        if self.spatial {
            video[2] /= 2;
            video[3] /= 2;
        }
        if let Some(draft) = self.temporal {
            video[1] = draft.frames();
        }
        video
    }
}

pub struct Settings {
    pub shape: GenerationShape,
    /// The first frame, then the last frame, when given.
    pub keyframes: Vec<KeyframePicture>,
    /// Pictures of `--reference` in their order, each scaled to its size for the DiT.
    pub references: Vec<mmh3_core::picture::Picture>,
    /// Waveforms of `--reference-audio` in their order, `[2, samples]` at the audio VAE's rate.
    pub sounds: Vec<Tensor>,
    /// Clips of `--reference-video` in their order, each on its own canvas with its soundtrack.
    pub clips: Vec<ReferenceClip>,
    pub schedule: Schedule,
    pub sampler: Sampler,
    /// Steps on a smaller video grid before returning to the full grid.
    pub draft_steps: usize,
    pub steps: usize,
    pub seed: u64,
    pub shift_video: f32,
    pub shift_audio: f32,
    /// The machines this run borrows, in the order their ranks are numbered in: the `--worker`s and
    /// the `--local-worker` in the order given, or this machine's cards alone through the worker in
    /// this process for a run that names none. Empty for a run that takes every step on one card
    /// by itself.
    pub workers: Vec<Machine>,
    /// The shared secret of `--token`, empty when there is none.
    pub token: String,
}

impl Settings {
    fn draft_grid(
        &self,
        options: &HashMap<&str, &str>,
        shared_steps: bool,
    ) -> Result<DraftGrid, Box<dyn Error>> {
        let draft = DraftGrid::parse(options, &self.shape, self.draft_steps)?;
        if draft.temporal.is_some() && shared_steps {
            return Err("temporal drafts need local DiT steps because worker sessions carry no frame times. Use mmh3 generate with local steps or a single-device DWD request".into());
        }
        if self.draft_steps > 0 {
            if self.draft_steps >= self.steps {
                return Err("--draft-steps must leave at least one step at full size".into());
            }
            if !(self.keyframes.is_empty()
                && self.references.is_empty()
                && self.sounds.is_empty()
                && self.clips.is_empty())
            {
                return Err("--draft-steps cannot be combined with keyframes or references".into());
            }
        }
        Ok(draft)
    }

    pub(crate) fn preview_shape(
        &self,
        options: &HashMap<&str, &str>,
    ) -> Result<GenerationShape, Box<dyn Error>> {
        let mut shape = self.shape;
        if DraftGrid::parse(options, &shape, self.draft_steps)?.spatial {
            shape.width /= 2;
            shape.height /= 2;
        }
        Ok(shape)
    }

    /// The same as `workers_for`, for a caller that keeps the addresses.
    pub fn workers_owned(&self, unit: u32) -> Vec<String> {
        self.workers_for(unit)
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    /// The machines this run may ask for `unit`, in the order they were given.
    pub fn workers_for(&self, unit: u32) -> Vec<&str> {
        self.workers
            .iter()
            .filter(|machine| machine.units & unit != 0)
            .map(|machine| machine.address.as_str())
            .collect()
    }

    fn step_workers(&self, sparse: Option<&mmh3_core::dit::sparse::SparseAttention>) -> Vec<&str> {
        let ranks = self.workers_for(mmh3_core::worker::CAPABILITY_DIT_SHARD);
        if !ranks.is_empty()
            && sparse.is_some_and(|s| matches!(s.method, SparseMethod::Veda { .. }))
        {
            eprintln!(
                "note: Veda runs every step on this machine, since workers do not run it yet"
            );
            return Vec::new();
        }
        ranks
    }

    /// The machines of the run, with the units each may be asked for.
    ///
    /// A run that names a `--worker` hands its work out, and this machine is the leader and nothing
    /// else unless `--local-worker` lends it too: a leader reads no model, and a machine with no
    /// GPU can lead. A run that names none computes here, on every card `--devices` names, and
    /// needs a worker to share steps across cards. Ordinary server requests use one even
    /// on one card, since the local and sharded projection paths can round differently.
    ///
    /// The worker in this process is not started here. Its address is `None`, and `parse_then`
    /// starts it once everything else about the run has been checked.
    fn machines(
        options: &HashMap<&str, &str>,
        arguments: &[String],
    ) -> Result<(Vec<PlannedMachine>, Vec<usize>), Box<dyn Error>> {
        let borrowed = crate::cli::borrowed(arguments)?;
        let lent = borrowed
            .iter()
            .filter(|machine| machine.address.is_none())
            .count();
        let named = borrowed.len() > lent;
        if lent > 1 {
            return Err(
                "--local-worker lends this machine once, with the cards --devices names, so give \
                 it once"
                    .into(),
            );
        }
        if named && lent == 0 && options.contains_key("devices") {
            return Err(
                "--devices names the cards this machine lends, which a run with --worker \
                        lends only with --local-worker"
                    .into(),
            );
        }
        let cards = Self::cards(options)?;
        if options.contains_key("dwd") {
            if cards.len() != 1 || !borrowed.is_empty() {
                return Err(
                    "--dwd requires one local CUDA or Metal device and no worker options".into(),
                );
            }
            return Ok((Vec::new(), cards));
        }
        if cards.is_empty() && lent == 1 {
            return Err(
                "this build runs nothing of its own, so it has no --local-worker to give".into(),
            );
        }
        let mut machines = Vec::new();
        let alone = !named && lent == 0;
        if alone && (cards.len() > 1 || keeps_models()) {
            machines.push((None, every_unit()));
        }
        for borrowed in borrowed {
            let units = match borrowed.units {
                Some(text) => units(text)?,
                None => every_unit(),
            };
            machines.push((borrowed.address.map(str::to_owned), units));
        }
        Ok((machines, cards))
    }

    /// The cards of this machine `--devices` names, every card when it names none.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn cards(options: &HashMap<&str, &str>) -> Result<Vec<usize>, Box<dyn Error>> {
        crate::resident::cards(options)
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    fn cards(options: &HashMap<&str, &str>) -> Result<Vec<usize>, Box<dyn Error>> {
        match options.get("devices") {
            None => Ok(Vec::new()),
            Some(_) => Err("this build has no device of its own for --devices to name".into()),
        }
    }

    /// The address of the worker in this process that lends `cards` to the runs it leads.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn worker_here(
        options: &HashMap<&str, &str>,
        token: &str,
        cards: &[usize],
    ) -> Result<String, Box<dyn Error>> {
        let models = crate::models::models_directory(options).ok_or(
            "this machine's cards need a models directory, from --models DIR or MMH3_MODELS",
        )?;
        crate::worker::worker_here(&models, token, cards)
            .ok_or_else(|| "no worker could start on this machine".into())
    }

    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    fn worker_here(
        _options: &HashMap<&str, &str>,
        _token: &str,
        _cards: &[usize],
    ) -> Result<String, Box<dyn Error>> {
        Err("this build runs nothing of its own".into())
    }

    /// Checks the options that say which machines compute and how much of this one they may use,
    /// without starting a worker or reading a model, so that a server refuses them when it starts
    /// rather than when the first request reaches them.
    pub fn check_machines(
        options: &HashMap<&str, &str>,
        arguments: &[String],
    ) -> Result<(), Box<dyn Error>> {
        Self::machines(options, arguments)?;
        if option_float(options, "vram-budget", 0.0)? < 0.0 {
            return Err("--vram-budget must not be negative".into());
        }
        if let Some(path) = options.get("token") {
            std::fs::read_to_string(path).map_err(|error| format!("--token {path}: {error}"))?;
        }
        Ok(())
    }

    /// The canvas, step schedule, seed and schedule shifts of the options, with their defaults.
    /// `arguments` gives the repeated `--reference` and `--worker` options.
    pub fn parse(
        options: &HashMap<&str, &str>,
        arguments: &[String],
    ) -> Result<Self, Box<dyn Error>> {
        Self::parse_then(options, arguments, |_| Ok(())).map(|(settings, ())| settings)
    }

    /// `parse`, running `before_lending` on the settings before this machine's cards are lent to a
    /// worker in this process. A caller with more to check, such as where the video goes, checks it
    /// there, so that a run it refuses starts no worker and needs no models directory.
    pub fn parse_then<T>(
        options: &HashMap<&str, &str>,
        arguments: &[String],
        before_lending: impl FnOnce(&Self) -> Result<T, Box<dyn Error>>,
    ) -> Result<(Self, T), Box<dyn Error>> {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        crate::resident::take_budget(options)?;
        crate::worker::set_consistent(options.contains_key("consistent"));
        let token = match options.get("token") {
            Some(path) => std::fs::read_to_string(path)?.trim().to_owned(),
            None => String::new(),
        };
        let (machines, cards) = Self::machines(options, arguments)?;
        // Whatever this run computes on this thread goes to the first card it was given: every
        // step of a run alone on one card, and beside the cards lent through the worker in this
        // process, the canvases the decode puts together and the room it makes for them.
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if let Some(&card) = cards.first() {
            crate::resident::bind_device(card)?;
        }
        #[cfg(feature = "metal")]
        {
            // A run with no worker to hand a step to runs every one here, so what this machine
            // cannot run it can refuse now rather than after encoding a prompt. A run that means
            // to hand them out is judged by `load_dit`, which is reached only if it ends up
            // running them here after all.
            if machines
                .iter()
                .all(|(_, units)| units & mmh3_core::worker::CAPABILITY_DIT_SHARD == 0)
            {
                crate::metal::step_precision(options)?;
            } else if options.contains_key("dit-weights") {
                return Err("--dit-weights needs local Metal DiT steps".into());
            }
        }
        let mut settings = Self::read_inputs(options, arguments, &machines, token)?;
        let checked = before_lending(&settings)?;
        settings.workers = machines
            .into_iter()
            .map(|(address, units)| {
                let address = match address {
                    Some(address) => address,
                    None => Self::worker_here(options, &settings.token, &cards)?,
                };
                Ok(Machine { address, units })
            })
            .collect::<Result<_, Box<dyn Error>>>()?;
        Ok((settings, checked))
    }

    pub(crate) fn read_inputs(
        options: &HashMap<&str, &str>,
        arguments: &[String],
        machines: &[PlannedMachine],
        token: String,
    ) -> Result<Self, Box<dyn Error>> {
        let shift_video = option_float(options, "shift-video", 12.0)?;
        let shift_audio = option_float(options, "shift-audio", 3.0)?;
        if shift_video <= 0.0 || shift_audio <= 0.0 {
            return Err("--shift-video and --shift-audio must both be positive".into());
        }
        let schedule = match options.get("schedule").copied().unwrap_or("uniform") {
            "uniform" => {
                let steps = option_number(options, "steps", 20)?;
                if steps == 0 {
                    return Err("--steps must be at least 1".into());
                }
                Schedule::uniform(steps, shift_video, shift_audio)
            }
            "taomate" => {
                if options.contains_key("steps") {
                    return Err("--schedule taomate always runs 3 steps, leave out --steps".into());
                }
                Schedule::taomate(shift_video, shift_audio)
            }
            "pih3" => {
                let steps = option_number(options, "steps", 2)?;
                Schedule::pi_h3(steps, shift_video, shift_audio)
                    .ok_or("--schedule pih3 needs --steps 2 or 4")?
            }
            other => {
                return Err(
                    format!("--schedule must be uniform, taomate or pih3, not {other}").into(),
                );
            }
        };
        if schedule
            .video
            .iter()
            .chain(&schedule.audio)
            .any(|s| !(0.0..=1.0).contains(s))
        {
            return Err("the shifts must give finite sigmas between zero and one".into());
        }
        let sampler = match options.get("sampler").copied().unwrap_or("euler") {
            "euler" => Sampler::Euler,
            "renoise" => Sampler::Renoise,
            other => return Err(format!("--sampler must be euler or renoise, not {other}").into()),
        };
        let pictures: Vec<(bool, mmh3_core::picture::Picture)> =
            [("first-frame", true), ("last-frame", false)]
                .into_iter()
                .filter_map(|(name, first)| {
                    options
                        .get(name)
                        .map(|path| load_picture(Path::new(path)).map(|picture| (first, picture)))
                })
                .collect::<Result<_, _>>()?;
        let references = option_values(arguments, "reference");
        if references.len() > MAX_REFERENCE_PICTURES {
            return Err(
                format!("pass at most {MAX_REFERENCE_PICTURES} --reference pictures").into(),
            );
        }
        let files = option_values(arguments, "reference-audio");
        if files.len() > MAX_REFERENCE_SOUNDS {
            return Err(
                format!("pass at most {MAX_REFERENCE_SOUNDS} --reference-audio files").into(),
            );
        }
        let sounds = files
            .into_iter()
            .map(|path| load_audio(Path::new(path)))
            .collect::<Result<Vec<_>, _>>()?;
        let files = option_values(arguments, "reference-video");
        if files.len() > MAX_REFERENCE_CLIPS {
            return Err(
                format!("pass at most {MAX_REFERENCE_CLIPS} --reference-video files").into(),
            );
        }
        let references = references
            .into_iter()
            .map(|path| load_picture(Path::new(path)))
            .collect::<Result<Vec<_>, _>>()?;
        if !pictures.is_empty() && !(references.is_empty() && sounds.is_empty() && files.is_empty())
        {
            return Err(
                "--reference, --reference-audio and --reference-video cannot be combined with --first-frame or --last-frame"
                    .into(),
            );
        }
        // Without a canvas size, the first keyframe gives the aspect ratio.
        let (width, height) = match (
            pictures.first(),
            options.contains_key("width") || options.contains_key("height"),
        ) {
            (Some((_, picture)), false) => {
                mmh3_core::picture::canvas_for(picture.width, picture.height)
            }
            _ => (
                option_number(options, "width", 1344)?,
                option_number(options, "height", 768)?,
            ),
        };
        let shape = GenerationShape::new(width, height, option_number(options, "frames", 124)?)?;
        // A clip is never longer than the video it is a reference for.
        #[cfg(any(feature = "cuda", feature = "metal"))]
        let clips = files
            .into_iter()
            .map(|path| load_clip(Path::new(path), shape.frames))
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        let clips: Vec<ReferenceClip> = Vec::new();
        // The first picture stretches to the canvas and the other covers it, as the reference
        // pipeline fits them.
        let keyframes = pictures
            .into_iter()
            .enumerate()
            .map(|(index, (first, picture))| KeyframePicture {
                frame_index: if first { 0 } else { shape.frames - 1 },
                picture: picture.fit(width, height, index == 0),
            })
            .collect();
        // Each reference keeps its aspect ratio, stretched to its size on the 32-pixel grid.
        let references = references
            .into_iter()
            .map(|picture| {
                let (reference_width, reference_height) = mmh3_core::picture::reference_size(
                    picture.width,
                    picture.height,
                    width,
                    height,
                );
                picture.resize(reference_width, reference_height)
            })
            .collect();
        let draft_steps = option_number(options, "draft-steps", 0)?;
        let settings = Settings {
            shape,
            keyframes,
            references,
            sounds,
            clips,
            steps: schedule.steps(),
            schedule,
            sampler,
            draft_steps,
            seed: option_number(options, "seed", 0)? as u64,
            shift_video,
            shift_audio,
            workers: Vec::new(),
            token,
        };
        if options.contains_key("latent-upscaler") {
            crate::models::model_file(options, "latent-upscaler", &["latent_upscale_models"])?;
        }
        settings.draft_grid(
            options,
            machines
                .iter()
                .any(|(_, units)| units & mmh3_core::worker::CAPABILITY_DIT_SHARD != 0),
        )?;
        checkpoint::validate(options, &settings)?;
        Ok(settings)
    }
}

#[cfg(feature = "cuda")]
use mmh3_cuda::vae::dwd::DwdFeatures;
#[cfg(feature = "metal")]
use mmh3_metal::vae::dwd::DwdFeatures;

pub(crate) enum SampledVideo {
    Latent(Tensor),
    #[cfg(any(feature = "cuda", feature = "metal"))]
    Dwd(DwdFeatures),
}

/// Samples the final video and audio latents for the latent tool and the CPU leader.
pub fn sample(
    options: &HashMap<&str, &str>,
    settings: &Settings,
) -> Result<(Tensor, Tensor), Box<dyn Error>> {
    if options.contains_key("dwd") {
        return Err("--dwd is for mmh3 generate".into());
    }
    let mut result = None;
    sample_videos(
        options,
        settings,
        None,
        #[cfg(feature = "metal")]
        None,
        |_, video, audio| {
            match video {
                SampledVideo::Latent(video) => result = Some((video, audio)),
                #[cfg(any(feature = "cuda", feature = "metal"))]
                SampledVideo::Dwd(_) => unreachable!("a latent run cannot request DWD"),
            }
            Ok(())
        },
    )?;
    Ok(result.expect("one seed produces one latent"))
}

/// Encodes the prompt and samples audio and either video latents or final DWD features.
pub(crate) fn sample_videos(
    options: &HashMap<&str, &str>,
    settings: &Settings,
    dwd_file: Option<&SafeTensors>,
    #[cfg(feature = "metal")] batch: Option<&crate::seeds::Batch>,
    mut finish: impl FnMut(u64, SampledVideo, Tensor) -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    use mmh3_core::dit::inputs::{DitInputs, Keyframe, Reference};
    use mmh3_core::generation::FPS;
    use mmh3_core::random::NormalSampler;
    use mmh3_core::tokenizer::Tokenizer;
    use mmh3_core::vision::{PromptReference, VisionGrid};
    use std::time::Instant;

    let grid = settings.draft_grid(
        options,
        settings
            .workers
            .iter()
            .any(|worker| worker.units & mmh3_core::worker::CAPABILITY_DIT_SHARD != 0),
    )?;
    checkpoint::validate(options, settings)?;
    let prompt = match (options.get("prompt"), options.get("prompt-file")) {
        (Some(prompt), None) => Some((*prompt).to_owned()),
        (None, Some(path)) => Some(std::fs::read_to_string(path)?),
        (None, None) => None,
        _ => return Err("pass either --prompt or --prompt-file".into()),
    };
    // The prompt holds the keyframes or the references, whichever the settings have.
    let pictures: Vec<_> = settings
        .keyframes
        .iter()
        .map(|keyframe| &keyframe.picture)
        .chain(&settings.references)
        .collect();
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let clip_blocks: Vec<Vec<Tensor>> = settings
        .clips
        .iter()
        .map(|clip| block_frames(&clip.frames, FPS))
        .collect();

    // The pictures come first, then the clips with their soundtracks, then the standalone
    // sounds, the order of the official presentation.
    let mut prompt_references: Vec<PromptReference> = pictures
        .iter()
        .map(|picture| {
            PromptReference::Picture(VisionGrid::for_picture(picture.height, picture.width))
        })
        .collect();
    for clip in &settings.clips {
        if clip.sound.is_some() {
            prompt_references.push(PromptReference::Sound);
        }
        prompt_references.push(PromptReference::Clip {
            grid: VisionGrid::for_picture(clip.frames.shape[1], clip.frames.shape[2]),
            timestamps: block_seconds(clip.frames.shape[0], FPS),
        });
    }
    prompt_references.extend(settings.sounds.iter().map(|_| PromptReference::Sound));

    // Which DiT a run uses is the settings' business and not the prompt's, so the workers can be
    // told to read it, and this machine can read its own, while the prompt is still encoding.
    let has_references = !(settings.references.is_empty()
        && settings.sounds.is_empty()
        && settings.clips.is_empty());
    let dwd = dwd_file.is_some();
    if dwd
        && (has_references
            || settings.sampler != Sampler::Euler
            || options.get("schedule") != Some(&"pih3")
            || options.get("attention") == Some(&"vsa"))
    {
        return Err("--dwd needs the pi-H3 Euler schedule and FL2VA without VSA".into());
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let mut video_features = None;
    let dit_file = if has_references {
        REFERENCE_DIT_FILE
    } else {
        DIT_FILE
    };
    let files = DitFiles::open_with_dwd(options, "dit", dit_file, dwd_file)?;
    // A run that hands every step to its workers needs the DiT's shape and none of the weights
    // behind it. Opening a checkpoint maps the file, so this costs the header pages and nothing.
    let (config, gated) = dit_shape(&files)?;
    let sparse = sparse_attention(options, gated)?;
    // A prompt of plain text goes to a worker, which reads nothing ahead for it.
    let prompt_on_worker =
        prompt.is_some() && options.get("context").is_none() && prompt_references.is_empty();
    #[allow(unused_mut)]
    let (mut prepared_workers, encoding_slots) =
        prepare_workers(settings, &files, prompt_on_worker, sparse.as_ref());

    let encode_context = || -> Result<(Tensor, Vec<mmh3_core::dit::timestep::Modality>), String> {
        #[allow(unused_mut)]
        let mut context_modalities = Vec::new();
        let encode = || -> Result<Tensor, Box<dyn Error>> {
            Ok(match (prompt, options.get("context")) {
                (Some(prompt), None) => {
                    let started = Instant::now();
                    // A worker that holds the text encoder spares this machine 27 GB and the load, but only
                    // for a prompt of plain text: pictures and clips still go through the vision tower here.
                    let ids = prompt_references
                        .is_empty()
                        .then(|| Tokenizer::h3().encode(&prompt));
                    if let Some(ids) = &ids
                        && let Some(context) = encode_on_worker(settings, ids)?
                    {
                        println!(
                            "encoded {} prompt tokens on a worker in {:.1} s",
                            context.shape[0],
                            started.elapsed().as_secs_f64()
                        );
                        context
                    } else {
                        // The prompt is the one thing a machine that runs no block still cannot do
                        // for itself, so a build with no backend asks for a worker by name.
                        #[cfg(not(any(feature = "cuda", feature = "metal")))]
                        return Err(
                            "this build encodes no prompt of its own: name a worker that \
                                    holds the text encoder with --worker"
                                .into(),
                        );
                        #[cfg(any(feature = "cuda", feature = "metal"))]
                        {
                            #[cfg(feature = "metal")]
                            let options = &supporting_options(&settings.workers, options);
                            let (context, modalities) = encode_local_prompt(
                                options,
                                &prompt,
                                ids.as_deref(),
                                &prompt_references,
                                &pictures,
                                &clip_blocks,
                            )?;
                            context_modalities = modalities;
                            println!(
                                "prepared {} prompt tokens with {} pictures, {} clips and {} sounds in {:.1} s",
                                context.shape[0],
                                pictures.len(),
                                settings.clips.len(),
                                settings.sounds.len(),
                                started.elapsed().as_secs_f64()
                            );
                            context
                        }
                    }
                }
                (None, Some(path)) => {
                    let file = SafeTensors::open(Path::new(path))?;
                    let mut context = Tensor::load(
                        &file,
                        file.get("context")
                            .ok_or("the context file has no context tensor")?,
                    )?;
                    if context.shape.len() == 3 && context.shape[0] == 1 {
                        context.shape.remove(0);
                    }
                    context
                }
                _ => return Err("pass a prompt or --context, not both".into()),
            })
        };
        let context = encode().map_err(|error| error.to_string())?;
        Ok((context, context_modalities))
    };
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let hands_out = !prepared_workers.is_empty();
    // The prompt is encoded before the DiT is read, so the text encoder is gone by the time the
    // DiT arrives and the device holds one checkpoint at a time. The pictures, clips and sounds
    // encode in between, so that a DiT that does not fit keeps back what they leave free.
    let (context, context_modalities, resume) = if let Some(path) = options.get("resume-draft") {
        let (context, draft) =
            checkpoint::Draft::load(Path::new(path), options, settings, &files, config.text_dim)?;
        println!("resuming {path} after {} draft steps", settings.draft_steps);
        (context, Vec::new(), Some(draft))
    } else {
        let (context, modalities) =
            encode_context().map_err(|error| -> Box<dyn Error> { error.into() })?;
        (context, modalities, None)
    };
    if options.contains_key("context") && !prompt_references.is_empty() {
        return Err("keyframes and references need a prompt, not --context".into());
    }
    #[cfg(feature = "metal")]
    if let Some(batch) = batch {
        let sampling = crate::seeds::Sampling {
            full: settings.shape.video_latent_shape(),
            audio: settings.shape.audio_latent_shape(),
            shift_video: settings.shift_video,
            shift_audio: settings.shift_audio,
            schedule: &settings.schedule,
            sampler: settings.sampler,
            options,
            draft_steps: settings.draft_steps,
            draft: grid,
            sparse,
            dwd,
        };
        let dit = load_dit_from(options, &files)?;
        drop(files);
        return batch.sample(&dit, &context, sampling, |seed, video, audio, features| {
            let video = match features {
                Some(features) => SampledVideo::Dwd(features),
                None => SampledVideo::Latent(video),
            };
            finish(seed, video, audio)
        });
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let latents = encode_pictures(options, settings.seed, &pictures)?;
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let latents: Vec<Tensor> = Vec::new();
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let clip_latents = encode_clips(options, settings.seed, &settings.clips)?;
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let clip_latents: Vec<Tensor> = Vec::new();
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let sound_latents = encode_sounds(options, &settings.sounds)?;
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let sound_latents: Vec<Tensor> = Vec::new();
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let soundtrack_latents = encode_sounds(
        options,
        &settings
            .clips
            .iter()
            .filter_map(|clip| clip.sound.clone())
            .collect::<Vec<_>>(),
    )?;
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let soundtrack_latents: Vec<Tensor> = Vec::new();
    #[cfg(feature = "metal")]
    let mut held = None;
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let mut dit = match hands_out {
        true => None,
        #[cfg(feature = "metal")]
        false
            if keeps_models()
                && (dwd || matches!(sparse.map(|s| s.method), Some(SparseMethod::Veda { .. })))
                && options.get("dit-weights") != Some(&"int4") =>
        {
            let mut table = crate::resident::Table::new(crate::resident::current_device());
            // A new adapter may need room held by another idle model. A partially patched DiT
            // must be discarded before making room and starting again.
            let (model, key) = crate::resident::with_room(|| table.local_dit(options, &files))?;
            held = Some((table, key));
            Some(model)
        }
        false => Some(load_dit_from(options, &files)?),
    };
    // A build with no backend never holds a DiT. `Infallible` says so in the type: there is no
    // value this could be, which is what makes every arm that would use one unreachable here.
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let _dit: Option<std::convert::Infallible> = None;

    let (keyframes, references) = if !has_references {
        let keyframes = settings
            .keyframes
            .iter()
            .zip(latents)
            .map(|(keyframe, latent)| Keyframe {
                frame_index: keyframe.frame_index,
                video: Some(latent),
                audio: None,
            })
            .collect();
        (keyframes, Vec::new())
    } else {
        // The DiT takes the references in the order the prompt introduces them.
        let mut soundtracks = soundtrack_latents.into_iter();
        let references = latents
            .into_iter()
            .map(Reference::Picture)
            .chain(
                settings
                    .clips
                    .iter()
                    .zip(clip_latents)
                    .map(|(clip, video)| Reference::Video {
                        video,
                        audio: clip.sound.as_ref().and_then(|_| soundtracks.next()),
                    }),
            )
            .chain(sound_latents.into_iter().map(Reference::Audio))
            .collect();
        (Vec::new(), references)
    };
    let shape = &settings.shape;
    let resuming = resume.is_some();
    let (mut video, mut audio, mut noise) = if let Some(draft) = resume {
        draft.finish(options, settings)?
    } else {
        // The official pipeline draws video noise before audio noise.
        let mut noise = NormalSampler::new(settings.seed);
        let video_shape = grid.video_shape(shape);
        let audio_shape = shape.audio_latent_shape();
        if settings.draft_steps > 0 {
            println!(
                "draft video latent {video_shape:?} -> {:?}",
                shape.video_latent_shape()
            );
        }
        let video = Tensor::new(
            video_shape.clone(),
            noise.samples(video_shape.iter().product()),
        );
        let audio = Tensor::new(
            audio_shape.clone(),
            noise.samples(audio_shape.iter().product()),
        );
        (video, audio, noise)
    };
    let (steps, seed) = (settings.steps, settings.seed);
    println!(
        "{}×{}, {} frames ({:.2} s), {} text tokens, {steps} steps, seed {seed}",
        shape.width,
        shape.height,
        shape.frames,
        shape.frames as f64 / FPS as f64,
        context.shape[0]
    );

    let schedule = &settings.schedule;
    prepare_after_prompt(&mut prepared_workers, &encoding_slots, &files);
    // A run with draft steps opens one session for them and another for the steps at full size,
    // since a session holds one shape. The connections to the workers carry over between them.
    let draft_steps = settings.draft_steps;
    let phases = (draft_steps > 0 && !resuming)
        .then_some(0..draft_steps)
        .into_iter()
        .chain(std::iter::once(draft_steps..steps));
    let mut workers = prepared_workers;
    'phases: for phase in phases {
        let sparse = crate::models::phase_attention(options, sparse, phase.end <= draft_steps);
        // A machine that can take a share of every step, and a run whose shape one can be cut out
        // of.
        let mut target = shard_target(
            settings,
            options,
            &files,
            config.heads,
            sparse.as_ref(),
            &context,
            &context_modalities,
            &video,
            &audio,
            &keyframes,
            &references,
            std::mem::take(&mut workers),
        );
        let mut sharing = match &mut target {
            Some(target) => {
                match crate::worker::Coordinator::open(
                    &mut target.workers,
                    &target.open,
                    &target.payload,
                ) {
                    Ok(coordinator) => Some(Sharing::With(Box::new(coordinator))),
                    Err(error) => {
                        eprintln!("warning: opening a shared run: {error}");
                        None
                    }
                }
            }
            None => None,
        };
        // A run that meant to hand every step out and could not takes the steps itself, which is
        // the fallback everything else a worker does already has. It pays the load it had skipped.
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if dit.is_none() && !matches!(sharing, Some(Sharing::With(_))) {
            dit = Some(load_dit_from(options, &files)?);
        }
        #[cfg(feature = "metal")]
        let prepared = match &dit {
            Some(dit) => Some(crate::resident::with_room(|| {
                Ok(dit.prepare_text(&context)?)
            })?),
            None => None,
        };
        for step in phase {
            let started = Instant::now();
            let inputs = DitInputs {
                video: video.clone(),
                audio: audio.clone(),
                context: context.clone(),
                context_modalities: context_modalities.clone(),
                keyframes: keyframes.clone(),
                references: references.clone(),
                sigma: schedule.video[step],
                shift_video: settings.shift_video,
                shift_audio: settings.shift_audio,
            };
            let step_sparse = sparse.filter(|settings| settings.applies_to_step(step, steps));
            // The velocity of this step and, where a whole one ran here, what Sol-Attn routed.
            let (velocity, routed): (mmh3_core::shard::Velocity, Option<f64>) = match &mut sharing {
                // Every rank runs the same step over its own rows, and the exchanges inside the
                // blocks keep the attention whole. A rank that fails takes the run with it: there
                // is no halfway through a step to fall back from.
                Some(Sharing::With(coordinator)) => {
                    let velocity = crate::worker::step_shard(
                        coordinator,
                        &config,
                        &inputs,
                        step_sparse.as_ref(),
                        step,
                    )?;
                    (velocity, None)
                }
                // A run that shares a step with nobody takes the whole one, which on Metal goes
                // through the text this run refined once rather than through the DiT directly.
                None => {
                    #[cfg(not(any(feature = "cuda", feature = "metal")))]
                    {
                        return Err(
                            "this build runs no step of its own: name a worker with --worker"
                                .into(),
                        );
                    }
                    #[cfg(any(feature = "cuda", feature = "metal"))]
                    {
                        #[cfg(feature = "cuda")]
                        let model = dit.as_ref();
                        #[cfg(feature = "metal")]
                        let model = prepared.as_ref();
                        let model = model.ok_or("a step to take here and no DiT to take it")?;
                        let outputs = if dwd && step + 1 == steps {
                            let (outputs, features) =
                                model.forward_dwd(&inputs, step_sparse.as_ref())?;
                            video_features = Some(features);
                            outputs
                        } else if step < draft_steps
                            && let Some(draft) = grid.temporal
                        {
                            model.forward_temporal_draft(&inputs, step_sparse.as_ref(), draft)?
                        } else {
                            model.forward(&inputs, &[], step_sparse.as_ref())?
                        };
                        (whole_velocity(&outputs), outputs.routed_fraction)
                    }
                }
            };
            let update = SamplingStep::new(step, settings, grid);
            if step + 1 == draft_steps
                && let Some(path) = options.get("save-draft")
            {
                update.clean(&mut video, &velocity.video)?;
                let draft = checkpoint::Draft {
                    video,
                    audio,
                    audio_velocity: velocity.audio,
                    noise,
                };
                draft.save(Path::new(path), options, settings, &files, &context)?;
                println!("saved the draft at step {}/{steps} to {path}", step + 1);
                (video, audio) = draft.preview(settings);
                break 'phases;
            }
            let enlarging = update.video(&mut video, &velocity.video, &mut noise, options)?;
            update.advance(&mut audio, &velocity.audio, &mut noise, &schedule.audio);
            let routing = routed.map_or(String::new(), |fraction| {
                match step_sparse.map(|s| s.method) {
                    Some(SparseMethod::Veda { .. }) => {
                        format!(", Veda kept {:.1}% of the video tiles", 100.0 * fraction)
                    }
                    _ => format!(", Sol-Attn routed {:.1}%", 100.0 * fraction),
                }
            });
            let draft = if step < settings.draft_steps {
                " (draft)"
            } else {
                ""
            };
            let seconds = started.elapsed().as_secs_f64() - enlarging;
            println!(
                "step {}/{steps}{draft} at sigma {:.4} in {seconds:.1} s{routing}",
                step + 1,
                schedule.video[step],
            );
            reached(Progress {
                step: step + 1,
                steps,
                seconds,
            });
        }
        // The session closes before its connections go on to the next phase's.
        drop(sharing);
        if let Some(target) = target {
            workers = target.workers;
        }
    }
    #[cfg(feature = "metal")]
    if let Some((mut table, key)) = held {
        table
            .borrow()
            .keep_dit(key, dit.take().expect("a local DiT is present"));
    }
    drop(files);
    // A single run can fit the transformer and the decoder in turn even if
    // they cannot share the device. The callback may load either decoder.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    drop(dit);
    #[cfg(feature = "cuda")]
    save_algorithm_cache();
    #[cfg(any(feature = "cuda", feature = "metal"))]
    if let Some(features) = video_features {
        return finish(settings.seed, SampledVideo::Dwd(features), audio);
    }
    finish(settings.seed, SampledVideo::Latent(video), audio)
}

pub(crate) struct SamplingStep<'a> {
    pub step: usize,
    pub draft_steps: usize,
    pub sampler: Sampler,
    pub sigmas: &'a [f32],
    pub draft: DraftGrid,
}

impl<'a> SamplingStep<'a> {
    pub fn new(step: usize, settings: &'a Settings, grid: DraftGrid) -> Self {
        Self {
            step,
            draft_steps: settings.draft_steps,
            sampler: settings.sampler,
            sigmas: &settings.schedule.video,
            draft: grid,
        }
    }

    pub fn advance(
        &self,
        latent: &mut Tensor,
        velocity: &[f32],
        noise: &mut mmh3_core::random::NormalSampler,
        sigmas: &[f32],
    ) {
        use mmh3_core::dit::sampler::{euler_step, renoise_step};
        let (sigma, next) = (sigmas[self.step], sigmas[self.step + 1]);
        // The last step lands on the clean latent and consumes no fresh noise.
        if self.sampler == Sampler::Renoise && self.step + 2 < sigmas.len() {
            let fresh = noise.samples(latent.data.len());
            renoise_step(&mut latent.data, velocity, &fresh, sigma, next);
        } else {
            euler_step(&mut latent.data, velocity, sigma, next);
        }
    }

    /// Updates the video before audio draws from the same stream. Returns time spent enlarging.
    pub fn video(
        &self,
        latent: &mut Tensor,
        velocity: &[f32],
        noise: &mut mmh3_core::random::NormalSampler,
        options: &HashMap<&str, &str>,
    ) -> Result<f64, Box<dyn Error>> {
        self.video_with(latent, velocity, noise, |latent, height, width| {
            enlarge_draft(options, latent, height, width)
        })
    }

    /// Updates the video, consuming an optional preloaded latent upscaler on the draft boundary.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    pub fn video_with_upscaler(
        &self,
        latent: &mut Tensor,
        velocity: &[f32],
        noise: &mut mmh3_core::random::NormalSampler,
        options: &HashMap<&str, &str>,
        ahead: Option<UpscalerAhead>,
    ) -> Result<f64, Box<dyn Error>> {
        self.video_with(latent, velocity, noise, |latent, height, width| {
            enlarge_draft_with(options, latent, height, width, ahead)
        })
    }

    fn video_with(
        &self,
        latent: &mut Tensor,
        velocity: &[f32],
        noise: &mut mmh3_core::random::NormalSampler,
        enlarge: impl FnOnce(&Tensor, usize, usize) -> Result<Tensor, Box<dyn Error>>,
    ) -> Result<f64, Box<dyn Error>> {
        if self.step + 1 != self.draft_steps {
            // The DWD refiner takes the final video features in place of a velocity.
            if !velocity.is_empty() {
                self.advance(latent, velocity, noise, self.sigmas);
            }
            return Ok(0.0);
        }
        let started = std::time::Instant::now();
        self.clean(latent, velocity)?;
        self.restart_with(latent, noise, enlarge)?;
        Ok(started.elapsed().as_secs_f64())
    }

    fn clean(&self, latent: &mut Tensor, velocity: &[f32]) -> Result<(), Box<dyn Error>> {
        mmh3_core::dit::sampler::euler_step(
            &mut latent.data,
            velocity,
            self.sigmas[self.step],
            0.0,
        );
        if let Some(timeline) = self.draft.temporal {
            *latent = timeline.expand(latent)?;
        }
        Ok(())
    }

    fn restart(
        &self,
        latent: &mut Tensor,
        noise: &mut mmh3_core::random::NormalSampler,
        options: &HashMap<&str, &str>,
    ) -> Result<(), Box<dyn Error>> {
        self.restart_with(latent, noise, |latent, height, width| {
            enlarge_draft(options, latent, height, width)
        })
    }

    fn restart_with(
        &self,
        latent: &mut Tensor,
        noise: &mut mmh3_core::random::NormalSampler,
        enlarge: impl FnOnce(&Tensor, usize, usize) -> Result<Tensor, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        if self.draft.spatial {
            *latent = enlarge(latent, 2 * latent.shape[2], 2 * latent.shape[3])?;
        }
        let next = self.sigmas[self.step + 1];
        for value in &mut latent.data {
            *value = (1.0 - next) * *value + next * noise.sample();
        }
        Ok(())
    }
}

/// A background thread preloading `--latent-upscaler` while a draft step runs on the GPU.
#[cfg(any(feature = "cuda", feature = "metal"))]
pub(crate) struct UpscalerAhead {
    device: usize,
    thread: Option<std::thread::JoinHandle<Option<crate::resident::LatentUpscaler>>>,
}

#[cfg(any(feature = "cuda", feature = "metal"))]
impl UpscalerAhead {
    /// Starts reading `--latent-upscaler` on a background thread so the load overlaps sampling.
    /// Returns `Ok(None)` when no upscaler is requested, the device does not support one, or the
    /// thread cannot be spawned, leaving `enlarge_draft` to take the normal path.
    pub fn start(
        options: &HashMap<&str, &str>,
        device: usize,
        kept: bool,
    ) -> Result<Option<Self>, Box<dyn Error>> {
        #[cfg(feature = "cuda")]
        use mmh3_cuda::latent_upscaler::CudaLatentUpscaler as LatentUpscaler;
        #[cfg(feature = "metal")]
        use mmh3_metal::latent_upscaler::MetalLatentUpscaler as LatentUpscaler;

        let Some(path) =
            crate::models::model_file(options, "latent-upscaler", &["latent_upscale_models"])?
        else {
            return Ok(None);
        };
        if !LatentUpscaler::supported() {
            return Ok(None);
        }
        let thread = match std::thread::Builder::new()
            .name("latent upscaler".to_owned())
            .spawn(move || {
                let result: Result<Option<crate::resident::LatentUpscaler>, Box<dyn Error>> =
                    crate::resident::bind_device(device).and_then(|()| {
                        let path = Path::new(&path);
                        let file = SafeTensors::open(path)?;
                        if kept {
                            let key = file.local_identity();
                            crate::resident::Table::new(device).with_room(|models| {
                                models.latent_upscaler(path, key).map(|_| ())
                            })?;
                            Ok(None)
                        } else {
                            Ok(Some(LatentUpscaler::load(&file)?))
                        }
                    });
                match result {
                    Ok(upscaler) => upscaler,
                    Err(error) => {
                        eprintln!("warning: reading the latent upscaler during the steps: {error}");
                        None
                    }
                }
            }) {
            Ok(thread) => thread,
            Err(error) => {
                eprintln!("warning: starting the latent upscaler preload thread: {error}");
                return Ok(None);
            }
        };
        Ok(Some(Self {
            device,
            thread: Some(thread),
        }))
    }

    fn join(mut self) -> (usize, Option<crate::resident::LatentUpscaler>) {
        let upscaler = self
            .thread
            .take()
            .and_then(|thread| thread.join().ok().flatten());
        (self.device, upscaler)
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
impl Drop for UpscalerAhead {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The clean latent of the last draft step at `height × width`: through the latent upscaler of
/// `--latent-upscaler`, and bilinearly without one.
pub fn enlarge_draft(
    options: &HashMap<&str, &str>,
    latent: &Tensor,
    height: usize,
    width: usize,
) -> Result<Tensor, Box<dyn Error>> {
    #[cfg(any(feature = "cuda", feature = "metal"))]
    return enlarge_draft_with(options, latent, height, width, None);
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    {
        if options.contains_key("latent-upscaler") {
            return Err("this build runs no latent upscaler".into());
        }
        println!("enlarged the draft bilinearly");
        Ok(mmh3_core::dit::latent::resize_video(latent, height, width))
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn enlarge_draft_with(
    options: &HashMap<&str, &str>,
    latent: &Tensor,
    height: usize,
    width: usize,
    ahead: Option<UpscalerAhead>,
) -> Result<Tensor, Box<dyn Error>> {
    #[cfg(feature = "cuda")]
    use mmh3_cuda::latent_upscaler::CudaLatentUpscaler as LatentUpscaler;
    #[cfg(feature = "metal")]
    use mmh3_metal::latent_upscaler::MetalLatentUpscaler as LatentUpscaler;

    if let Some(path) =
        crate::models::model_file(options, "latent-upscaler", &["latent_upscale_models"])?
    {
        if !LatentUpscaler::supported() {
            return Err("this GPU cannot run the latent upscaler".into());
        }
        let path = Path::new(&path);
        let started = std::time::Instant::now();
        let (table_device, preloaded) = match ahead {
            Some(ahead) => ahead.join(),
            None => (crate::resident::current_device(), None),
        };
        // A process that keeps its models keeps the upscaler with them, in the table of the device
        // this run computes on.
        let enlarged = if let Some(upscaler) = preloaded {
            upscaler.upscale(latent)?
        } else if KEEPS_MODELS.load(std::sync::atomic::Ordering::Relaxed) {
            let key = SafeTensors::open(path)?.local_identity();
            crate::resident::Table::new(table_device)
                .with_room(|models| Ok(models.latent_upscaler(path, key)?.upscale(latent)?))?
        } else {
            LatentUpscaler::load(&SafeTensors::open(path)?)?.upscale(latent)?
        };
        println!(
            "enlarged the draft with the latent upscaler in {:.1} s",
            started.elapsed().as_secs_f64()
        );
        return Ok(enlarged);
    }
    println!("enlarged the draft bilinearly");
    Ok(mmh3_core::dit::latent::resize_video(latent, height, width))
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn encode_local_prompt(
    options: &HashMap<&str, &str>,
    text: &str,
    ids: Option<&[u32]>,
    references: &[mmh3_core::vision::PromptReference],
    pictures: &[&mmh3_core::picture::Picture],
    clips: &[Vec<Tensor>],
) -> Result<(Tensor, Vec<mmh3_core::dit::timestep::Modality>), Box<dyn Error>> {
    use crate::resident::{ContextKey, ContextPicture, PromptInput, encode_prompt};
    use mmh3_core::tokenizer::Tokenizer;
    use mmh3_core::vision::vision_prompt;
    #[cfg(feature = "cuda")]
    use mmh3_cuda::vision::CudaVisionEncoder as VisionEncoder;
    #[cfg(feature = "metal")]
    use mmh3_metal::vision::MetalVisionEncoder as VisionEncoder;

    let path = option_path(options, "text-encoder", TEXT_ENCODER_FILE)?;
    let file = SafeTensors::open(Path::new(&path))?;
    let prompt = ids
        .is_none()
        .then(|| vision_prompt(&Tokenizer::h3(), text, references));
    let tokens = ids.unwrap_or_else(|| &prompt.as_ref().expect("vision prompt").ids);
    #[cfg(feature = "metal")]
    let attention = crate::metal::attention_precision(options)?;
    // Sounds and clips introduce labels and timestamps that a picture key cannot describe.
    let key = (keeps_models() && references.len() == pictures.len()).then(|| ContextKey {
        references: pictures
            .iter()
            .map(|p| ContextPicture::Video(crate::pictures::digest(p)))
            .collect(),
        #[cfg(feature = "metal")]
        attention,
        ..ContextKey::text(file.local_identity(), tokens.to_vec())
    });
    let input = prompt
        .as_ref()
        .map_or(PromptInput::Text(tokens), PromptInput::Vision);
    encode_prompt(&file, key, options, input, || {
        let mut embeddings = Vec::new();
        if !pictures.is_empty() || !clips.is_empty() {
            #[allow(unused_mut)]
            let mut vision = VisionEncoder::load(&file)?;
            #[cfg(feature = "metal")]
            vision.set_precision(crate::metal::default_linear_precision(), attention)?;
            for picture in pictures {
                embeddings.push(vision.encode(&picture.to_tensor())?);
            }
            for blocks in clips {
                for [first, second] in blocks.as_chunks::<2>().0 {
                    embeddings.push(vision.encode_frames(first, second)?);
                }
            }
        }
        Ok(embeddings)
    })
}

/// Asks the first worker that holds the text encoder, or returns `None` so the caller encodes here.
/// A worker that fails is reported and skipped: a generation never depends on one.
///
/// Nothing in this is a backend's. It asked on one of them only because the client it uses was
/// that backend's once, and a machine with the smaller memory is the one that most wants the text
/// encoder to load somewhere else.
fn encode_on_worker(settings: &Settings, ids: &[u32]) -> Result<Option<Tensor>, Box<dyn Error>> {
    use crate::worker::{TEXT_ENCODER_ROLE as ROLE, Worker};
    use mmh3_core::worker::CAPABILITY_ENCODE_TEXT;

    for address in settings.workers_for(CAPABILITY_ENCODE_TEXT) {
        let mut worker = match Worker::connect(address, &settings.token) {
            Ok(worker) => worker,
            // A machine that cannot be reached at all offered nothing, so the next one is asked.
            Err(error) => {
                eprintln!("warning: worker {address}: {error}");
                continue;
            }
        };
        if !worker.serves(CAPABILITY_ENCODE_TEXT) || worker.checkpoint(ROLE).is_none() {
            continue;
        }
        return worker
            .encode_text(ROLE, ids)
            .map(Some)
            .map_err(|error| format!("the prompt on {address}: {error}").into());
    }
    Ok(None)
}

/// The posterior means of the reference sounds, `[latent channels, stereo channels, frames]` each.
/// They take no condition noise, as the reference pipeline leaves reference audio clean.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn encode_sounds(
    options: &HashMap<&str, &str>,
    sounds: &[Tensor],
) -> Result<Vec<Tensor>, Box<dyn Error>> {
    use mmh3_core::audio::LATENT_RATE;
    #[cfg(feature = "cuda")]
    use mmh3_cuda::audio_encoder::CudaAudioEncoder as AudioEncoder;
    #[cfg(feature = "metal")]
    use mmh3_metal::audio_encoder::MetalAudioEncoder as AudioEncoder;
    use std::time::Instant;

    if sounds.is_empty() {
        return Ok(Vec::new());
    }
    let started = Instant::now();
    let path = option_path(options, "audio-vae", AUDIO_VAE_FILE)?;
    let encoder = AudioEncoder::load(&SafeTensors::open(Path::new(&path))?, "")?;
    let latents = sounds
        .iter()
        .map(|waveform| encoder.encode(waveform))
        .collect::<Result<Vec<Tensor>, _>>()?;
    let frames: usize = latents.iter().map(|latent| latent.shape[2]).sum();
    println!(
        "encoded {} sounds, {:.2} s of audio, in {:.1} s",
        latents.len(),
        frames as f64 / LATENT_RATE as f64,
        started.elapsed().as_secs_f64()
    );
    Ok(latents)
}

/// The latents of the reference clips, sampled from the video VAE's posterior and mixed with the
/// condition noise, as the reference pictures are.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn encode_clips(
    options: &HashMap<&str, &str>,
    seed: u64,
    clips: &[ReferenceClip],
) -> Result<Vec<Tensor>, Box<dyn Error>> {
    use mmh3_core::dit::timestep::VIDEO_CONDITION_TIMESTEP;
    use mmh3_core::random::NormalSampler;
    #[cfg(feature = "cuda")]
    use mmh3_cuda::video_encoder::{
        CudaVideoEncoder as VideoEncoder, DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE, Temporal,
    };
    #[cfg(feature = "metal")]
    use mmh3_metal::video_encoder::{
        DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE, MetalVideoEncoder as VideoEncoder, Temporal,
    };
    use std::time::Instant;

    if clips.is_empty() {
        return Ok(Vec::new());
    }
    let started = Instant::now();
    let path = video_vae_path(options)?;
    let encoder = VideoEncoder::load(
        &SafeTensors::open(Path::new(&path))?,
        Temporal::Clip,
        DEFAULT_TILE_SIZE,
        DEFAULT_TILE_OVERLAP_MIN,
    )?;
    let mut noise = NormalSampler::new(seed ^ KEYFRAME_NOISE_STREAM ^ CLIP_NOISE_STREAM);
    let latents = clips
        .iter()
        .map(|clip| {
            let posterior = encoder.encode_clip(&clip.frames)?;
            let count = posterior.mean.data.len();
            let mut latent = posterior
                .sampled_latent(&NormalSampler::new(KEYFRAME_POSTERIOR_SEED).samples(count));
            for (value, noise) in latent.data.iter_mut().zip(noise.samples(count)) {
                *value =
                    VIDEO_CONDITION_TIMESTEP * *value + (1.0 - VIDEO_CONDITION_TIMESTEP) * noise;
            }
            Ok(latent)
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let frames: usize = clips.iter().map(|clip| clip.frames.shape[0]).sum();
    println!(
        "encoded {} clips, {frames} frames, with {path} in {:.1} s",
        latents.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(latents)
}

/// The latents of keyframes or reference pictures as the DiT sees them: a sample of the video VAE's
/// posterior for each picture with 0.1% of noise mixed in.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn encode_pictures(
    options: &HashMap<&str, &str>,
    seed: u64,
    pictures: &[&mmh3_core::picture::Picture],
) -> Result<Vec<Tensor>, Box<dyn Error>> {
    use mmh3_core::dit::timestep::VIDEO_CONDITION_TIMESTEP;
    use mmh3_core::random::NormalSampler;
    use std::time::Instant;

    if pictures.is_empty() {
        return Ok(Vec::new());
    }
    let started = Instant::now();
    let path = video_vae_path(options)?;
    let file = SafeTensors::open(Path::new(&path))?;
    let posteriors = crate::resident::picture_posteriors(&file, pictures)?;
    let mut noise = NormalSampler::new(seed ^ KEYFRAME_NOISE_STREAM);
    let latents: Vec<_> = posteriors
        .iter()
        .map(|posterior| {
            let count = posterior.mean.data.len();
            let mut latent = posterior
                .sampled_latent(&NormalSampler::new(KEYFRAME_POSTERIOR_SEED).samples(count));
            for (value, noise) in latent.data.iter_mut().zip(noise.samples(count)) {
                *value =
                    VIDEO_CONDITION_TIMESTEP * *value + (1.0 - VIDEO_CONDITION_TIMESTEP) * noise;
            }
            latent
        })
        .collect();
    println!(
        "prepared {} pictures with {path} in {:.1} s",
        latents.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(latents)
}

/// The velocity a whole step answered with, in the words a shared one answers in, so that the
/// step loop reads one thing whichever way the step was taken.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn whole_velocity(outputs: &crate::worker::DitStep) -> mmh3_core::shard::Velocity {
    mmh3_core::shard::Velocity {
        video: outputs.video.clone(),
        audio: outputs.audio.clone(),
    }
}

/// The DiT's shape and whether it carries VSA gates, from the checkpoint headers alone. A patch
/// may add the gates, so the patch's header is read beside the DiT's: the shape a leader hands out
/// has to be the shape its workers will load, adapters and all.
fn dit_shape(
    files: &DitFiles,
) -> Result<(mmh3_core::dit::config::DitConfig, bool), Box<dyn Error>> {
    use mmh3_core::dit::config::DitConfig;
    let file = &files.base;
    let config = DitConfig::of(file, "")
        .map_err(|error| format!("reading {}: {error}", file.path().display()))?;
    let gated = DitConfig::gated(file, "")
        || files
            .patch
            .iter()
            .chain(&files.lora)
            .any(|adapter| DitConfig::gated(adapter, "diffusion_model."));
    Ok((config, gated))
}

/// A worker that will take a share of every step, ready to open. Held apart from the exchange
/// because the exchange borrows it for the whole run.
struct ShardTarget {
    workers: Vec<crate::worker::Worker>,
    open: Vec<mmh3_core::worker::OpenSession>,
    payload: Vec<u8>,
}

/// Connects to the workers a shared-out run would use and names the DiT it will share, so that
/// they read it while this machine still has a prompt to encode. The connections are the ones the
/// session opens on, since what a worker reads early is only there for the connection it came on.
///
/// The card that encodes the prompt, when `prompt_on_worker` says a worker does, is not told, for
/// any slot on it. Its reads take turns, so the DiT read ahead would only hold the prompt up, and
/// on a card without the room for both it would be let go for the text encoder and read again for
/// the steps. Those slots come back as indices, for `prepare_after_prompt`.
fn prepare_workers(
    settings: &Settings,
    files: &DitFiles,
    prompt_on_worker: bool,
    sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
) -> (Vec<crate::worker::Worker>, Vec<usize>) {
    use crate::worker::{TEXT_ENCODER_ROLE, Worker};
    use mmh3_core::worker::{CAPABILITY_DIT_SHARD, CAPABILITY_ENCODE_TEXT};

    // A machine that only encodes the prompt and decodes some chunks is worth 9% of a run, which
    // is not worth a second machine. Sharing every step is worth 35%, so a machine named with no
    // units of its own takes a rank as well.
    let ranks = settings.step_workers(sparse);
    if ranks.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let checkpoint = files.checkpoint();
    // The machine `encode_on_worker` asks first, which is the one that encodes.
    let encoder = prompt_on_worker
        .then(|| {
            settings
                .workers_for(CAPABILITY_ENCODE_TEXT)
                .first()
                .copied()
        })
        .flatten();
    // A connection per card, since each card of a worker is a rank of its own.
    let mut workers = Vec::new();
    let mut encoding = Vec::new();
    for address in ranks {
        let cards = match Worker::connect_every_card(address, &settings.token) {
            Ok(cards) => cards,
            Err(error) => {
                eprintln!("warning: worker {address}: {error}");
                continue;
            }
        };
        // The first slot is the one `encode_on_worker` asks, and every slot on its card shares its
        // turns at reading.
        let encoding_card = cards.first().map(|worker| worker.welcome.card);
        for mut worker in cards {
            if !worker.serves(CAPABILITY_DIT_SHARD) {
                continue;
            }
            let encodes = encoder == Some(address)
                && Some(worker.welcome.card) == encoding_card
                && worker.serves(CAPABILITY_ENCODE_TEXT)
                && worker.checkpoint(TEXT_ENCODER_ROLE).is_some();
            if encodes {
                encoding.push(workers.len());
                workers.push(worker);
                continue;
            }
            if let Err(error) = worker.prepare(&checkpoint) {
                eprintln!("warning: worker {}: {error}", worker.name());
                continue;
            }
            workers.push(worker);
        }
    }
    if workers.is_empty() {
        println!("no worker can take a share of a step, so the DiT stays here");
    }
    (workers, encoding)
}

/// Tells the slots on the card that encoded the prompt to read the DiT, now that the prompt is
/// done. A slot whose process has another card that read it ahead copies it from that card, and
/// this waits for the copy, since the other card's session would otherwise take its DiT out of
/// reach first. Any other slot reads it as its session opens.
fn prepare_after_prompt(
    workers: &mut [crate::worker::Worker],
    encoding: &[usize],
    files: &DitFiles,
) {
    if encoding.is_empty() {
        return;
    }
    let checkpoint = files.checkpoint();
    for &index in encoding {
        let (process, card) = (workers[index].welcome.process, workers[index].welcome.card);
        let read_ahead = workers.iter().enumerate().any(|(other, worker)| {
            !encoding.contains(&other)
                && worker.welcome.process == process
                && worker.welcome.card != card
        });
        if !read_ahead {
            continue;
        }
        let worker = &mut workers[index];
        if let Err(error) = worker
            .prepare(&checkpoint)
            .and_then(|()| worker.ping().map(drop))
        {
            eprintln!("warning: worker {}: {error}", worker.name());
        }
    }
}

// The first rank refines all the text. Only move boundaries that cross the prompt or
// would leave a rank empty, keeping the independently measured head ranges intact.
fn keep_prompt_together(shard: &mut mmh3_core::shard::Shard, text: usize) -> Option<()> {
    let total = shard.tokens.last()?.end;
    if total.checked_sub(text)? < shard.ranks() - 1
        || shard.heads.iter().any(std::ops::Range::is_empty)
    {
        return None;
    }
    for rank in 1..shard.ranks() {
        let boundary = shard.tokens[rank].start.max(text + (rank - 1));
        shard.tokens[rank - 1].end = boundary;
        shard.tokens[rank].start = boundary;
    }
    Some(())
}

/// The first worker that can take a share of the DiT, or `None` to keep the whole step here.
#[allow(clippy::too_many_arguments)]
fn shard_target(
    settings: &Settings,
    options: &HashMap<&str, &str>,
    files: &DitFiles,
    heads: usize,
    sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
    context: &Tensor,
    context_modalities: &[mmh3_core::dit::timestep::Modality],
    video: &Tensor,
    audio: &Tensor,
    keyframes: &[mmh3_core::dit::inputs::Keyframe],
    references: &[mmh3_core::dit::inputs::Reference],
    workers: Vec<crate::worker::Worker>,
) -> Option<ShardTarget> {
    use crate::worker::{session_conditions, session_payload};
    use mmh3_core::dit::inputs::DitInputs;
    use mmh3_core::dit::layout::PackedLayout;
    use mmh3_core::shard::Shard;
    use mmh3_core::worker::OpenSession;

    if workers.is_empty() {
        return None;
    }
    // The LoRAs and patches this run added, in the order `load_dit` adds them. A worker that
    // cannot find one refuses the session rather than running a different DiT.
    let adapters = match files.session_adapters(options) {
        Ok(adapters) => adapters,
        Err(error) => {
            eprintln!("warning: naming the adapters for a worker: {error}");
            return None;
        }
    };
    let checkpoint = files.checkpoint();

    // The workers `prepare_workers` reached, which are already reading this DiT.
    let mut workers = workers;
    // What each rank says it can do. This machine is not one of them: it hands the work out and
    // puts the answers together, and runs no block of its own.
    let mut measured: Vec<Option<mmh3_core::worker::Speed>> =
        workers.iter().map(|worker| worker.speed()).collect();
    // A machine that says nothing cannot be given a share in proportion to it. Where some
    // measured and some did not, the ones that did not take no share of a step rather than an
    // equal one on no evidence: a share too large for a machine holds every other rank at every
    // barrier of every block. They are still asked for a prompt and for chunks. Where none
    // measured, which is a cluster whose backend cannot measure itself, the shares stay even,
    // since machines that all say nothing are most likely alike.
    if measured.iter().any(Option::is_some) && measured.iter().any(Option::is_none) {
        let refused: Vec<String> = workers
            .iter()
            .filter(|worker| worker.speed().is_none())
            .map(crate::worker::Worker::name)
            .collect();
        if !refused.is_empty() {
            println!(
                "{} takes no share of a step, since it measures nothing to cut one by",
                refused.join(", ")
            );
        }
        let mut keep = measured.iter().map(Option::is_some).collect::<Vec<bool>>();
        keep.reverse();
        workers.retain(|_| keep.pop().unwrap_or(false));
        measured.retain(Option::is_some);
    }
    let precision = session_precision(options);
    if let Some(rank) = workers.iter().find(|rank| {
        !mmh3_core::worker::accepts_precision(
            rank.welcome.backend,
            rank.welcome.capabilities,
            precision,
        )
    }) {
        eprintln!(
            "warning: {} cannot accept the requested CUDA attention precision, keeping the steps here",
            rank.name()
        );
        return None;
    }
    // A rank that cannot be filled is one the run does without: the ranks are what the machines
    // that answered add up to, not what the arguments named.
    let ranks = workers.len();
    let inputs = DitInputs {
        video: video.clone(),
        audio: audio.clone(),
        context: context.clone(),
        context_modalities: context_modalities.to_vec(),
        keyframes: keyframes.to_vec(),
        references: references.to_vec(),
        sigma: 1.0,
        shift_video: settings.shift_video,
        shift_audio: settings.shift_audio,
    };
    let layout = PackedLayout::for_inputs(&inputs);
    let tokens = layout.len();
    let shape = |dimensions: &[usize]| -> Vec<u32> {
        dimensions.iter().map(|value| *value as u32).collect()
    };
    // A block is two kinds of work and a machine is not equally good at both. The projections
    // and the MLP follow a rank's tokens, and attention follows its heads, since a rank attends
    // its own heads over the whole sequence however few tokens it carries. So the two axes are
    // cut by their own measurements. A machine that measured no attention is priced by its
    // product on both, which is what every cut did before.
    let products: Vec<f64> = measured
        .iter()
        .map(|speed| speed.map_or(1.0, |speed| speed.gemm_tops as f64))
        .collect();
    let attentions: Vec<f64> = measured
        .iter()
        .zip(&products)
        .map(
            |(speed, product)| match speed.map(|speed| speed.attention_tops as f64) {
                Some(attention) if attention > 0.0 => attention,
                _ => *product,
            },
        )
        .collect();
    let mut shard = if measured.iter().all(Option::is_some) && ranks > 0 {
        let say = |what: &str, weights: &[f64]| {
            format!(
                "{what} {}",
                weights
                    .iter()
                    .map(|weight| format!("{weight:.0}"))
                    .collect::<Vec<String>>()
                    .join(", ")
            )
        };
        println!(
            "the shares follow what the machines measured: {}, {} TOPS",
            say("tokens by", &products),
            say("heads by", &attentions)
        );
        Shard::weighted(0, &products, &attentions, tokens, heads, 1)
    } else {
        println!("every machine takes the same share, since none of them measures itself");
        Shard::even(0, ranks, tokens, heads, 1)
    };
    keep_prompt_together(
        &mut shard,
        layout
            .segment(mmh3_core::dit::layout::SegmentKind::Text)
            .end,
    )?;
    let spans: Vec<mmh3_core::worker::ShardSpan> = shard
        .tokens
        .iter()
        .zip(&shard.heads)
        .map(|(tokens, heads)| mmh3_core::worker::ShardSpan {
            tokens: [tokens.start as u32, tokens.end as u32],
            heads: [heads.start as u32, heads.end as u32],
        })
        .collect();
    // The ranks that answer from one process find each other by the run and trade through their
    // cards, so every rank is told the process of every other.
    let run = crate::worker::random_id();
    let processes: Vec<u64> = workers
        .iter()
        .map(|worker| worker.welcome.process)
        .collect();
    let open = |rank: usize| -> Option<OpenSession> {
        Some(OpenSession {
            checkpoint: checkpoint.clone(),
            ranks: ranks as u32,
            rank: rank as u32,
            video_shape: shape(&video.shape).try_into().ok()?,
            audio_shape: shape(&audio.shape).try_into().ok()?,
            context_shape: shape(&context.shape).try_into().ok()?,
            shift_video: settings.shift_video,
            shift_audio: settings.shift_audio,
            steps: settings.steps as u32,
            sparse: crate::worker::sparse_settings(sparse),
            conditions: session_conditions(keyframes, references),
            adapters: adapters.clone(),
            shard: spans.clone(),
            precision,
            run,
            processes: processes.clone(),
        })
    };
    let open: Option<Vec<OpenSession>> = (0..ranks).map(open).collect();
    let open = open?;
    println!(
        "{} takes every step, {tokens} tokens split {ranks} ways",
        workers
            .iter()
            .map(crate::worker::Worker::name)
            .collect::<Vec<_>>()
            .join(", ")
    );
    Some(ShardTarget {
        workers,
        open,
        payload: session_payload(context, context_modalities, keyframes, references),
    })
}

/// How a step is shared out. There is one way now: every step goes to the workers, and this
/// machine puts the parts back together.
enum Sharing<'a> {
    With(Box<crate::worker::Coordinator<'a>>),
}

/// How a session says this run attends, which only one backend offers a choice about. It comes
/// from the option rather than from a loaded DiT, since a leader that hands every step out has
/// none to ask.
fn session_precision(options: &HashMap<&str, &str>) -> u8 {
    use mmh3_core::worker::{ATTENTION_BF16, ATTENTION_DEFAULT, ATTENTION_INT8_FP8};
    match options.get("attention-precision").copied() {
        Some("int8-fp8") => ATTENTION_INT8_FP8,
        Some("bf16") => ATTENTION_BF16,
        _ => ATTENTION_DEFAULT,
    }
}

/// CUDA precision belongs to the remote steps. Local Metal encoders and decoders
/// keep their defaults. A local fallback still validates the original options.
#[cfg(any(feature = "metal", test))]
pub fn supporting_options<'a, 'v>(
    workers: &[Machine],
    options: &'a HashMap<&'v str, &'v str>,
) -> std::borrow::Cow<'a, HashMap<&'v str, &'v str>> {
    use mmh3_core::worker::{ATTENTION_DEFAULT, CAPABILITY_DIT_SHARD};
    let mut local = std::borrow::Cow::Borrowed(options);
    if session_precision(options) != ATTENTION_DEFAULT
        && workers.iter().any(|m| m.units & CAPABILITY_DIT_SHARD != 0)
    {
        local.to_mut().remove("attention-precision");
    }
    local
}

#[cfg(test)]
mod sampling_tests {
    use super::*;
    use mmh3_core::random::NormalSampler;

    #[test]
    fn cuda_precision_applies_only_to_delegated_steps() {
        use mmh3_core::worker::{
            ATTENTION_BF16, ATTENTION_DEFAULT, ATTENTION_INT8_FP8, CAPABILITY_DECODE_AUDIO,
            CAPABILITY_DIT_SHARD,
        };
        let machine = |units| Machine {
            address: "fixture".into(),
            units,
        };
        assert_eq!(session_precision(&HashMap::new()), ATTENTION_DEFAULT);
        for (name, tag) in [
            ("int8-fp8", ATTENTION_INT8_FP8),
            ("bf16", ATTENTION_BF16),
            ("int8-fp16", ATTENTION_DEFAULT),
            ("fp16", ATTENTION_DEFAULT),
            ("fp32", ATTENTION_DEFAULT),
        ] {
            let options = HashMap::from([("attention-precision", name), ("steps", "2")]);
            assert_eq!(session_precision(&options), tag);
            for ranks in [vec![], vec![machine(CAPABILITY_DECODE_AUDIO)]] {
                assert_eq!(*supporting_options(&ranks, &options), options);
            }
            let local = supporting_options(&[machine(CAPABILITY_DIT_SHARD)], &options);
            assert_eq!(local.get("steps"), Some(&"2"));
            assert_eq!(
                local.contains_key("attention-precision"),
                tag == ATTENTION_DEFAULT
            );
            assert_eq!(options["attention-precision"], name);
        }
    }

    #[test]
    fn only_open_steps_on_ranks_that_support_the_requested_precision() {
        use mmh3_core::dit::timestep::Modality;
        use mmh3_core::worker::{self, BACKEND_CUDA, BACKEND_METAL, CAPABILITY_DIT_SHARD, Kind};
        use std::net::TcpListener;

        let rank = |backend, capabilities| {
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let address = listener.local_addr().unwrap().to_string();
            let peer = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let (header, _) = worker::receive(&mut stream, 1 << 20).unwrap();
                assert_eq!(header.kind, Kind::Hello);
                let welcome = worker::Welcome {
                    protocol: worker::PROTOCOL,
                    backend,
                    device: "fixture".into(),
                    memory_bytes: 0,
                    capabilities,
                    transports: worker::TRANSPORT_TCP,
                    speed: None,
                    checkpoints: vec![],
                    rdma: None,
                    devices: 1,
                    card: 0,
                    process: 1,
                };
                worker::send(
                    &mut stream,
                    Kind::Welcome,
                    header.request,
                    &welcome.encode(),
                    &[],
                )
                .unwrap();
            });
            let worker = crate::worker::Worker::connect(&address, "").unwrap();
            peer.join().unwrap();
            worker
        };

        let checkpoint = tempfile::NamedTempFile::new().unwrap();
        mmh3_core::safetensors::write_f32(checkpoint.path(), &[("weight", &[1], &[1.0])], &[])
            .unwrap();
        let settings = Settings {
            shape: GenerationShape::new(32, 32, 5).unwrap(),
            keyframes: vec![],
            references: vec![],
            sounds: vec![],
            clips: vec![],
            schedule: Schedule::uniform(1, 1.0, 1.0),
            sampler: Sampler::Euler,
            draft_steps: 0,
            steps: 1,
            seed: 1,
            shift_video: 1.0,
            shift_audio: 1.0,
            workers: vec![Machine {
                address: "fixture".into(),
                units: CAPABILITY_DIT_SHARD,
            }],
            token: String::new(),
        };
        let both = worker::step_capabilities(BACKEND_CUDA, true);
        let bf16 = worker::step_capabilities(BACKEND_CUDA, false);
        let plan = |requested: Option<&str>, backend, caps| {
            let mut options = HashMap::from([("dit", checkpoint.path().to_str().unwrap())]);
            if let Some(name) = requested {
                options.insert("attention-precision", name);
            }
            shard_target(
                &settings,
                &options,
                &crate::models::DitFiles::open(&options, "dit", "").unwrap(),
                4,
                None,
                &Tensor::new(vec![1, 1], vec![1.0]),
                &[Modality::Text],
                &Tensor::new(vec![24, 2, 2, 2], vec![0.0; 192]),
                &Tensor::new(vec![32, 2, 8], vec![0.0; 512]),
                &[],
                &[],
                vec![rank(BACKEND_CUDA, both), rank(backend, caps)],
            )
            .map(|target| {
                target
                    .open
                    .into_iter()
                    .map(|request| request.precision)
                    .collect::<Vec<_>>()
            })
        };
        assert_eq!(
            plan(None, BACKEND_METAL, CAPABILITY_DIT_SHARD).unwrap(),
            [0, 0]
        );
        assert_eq!(plan(Some("bf16"), BACKEND_CUDA, bf16).unwrap(), [2, 2]);
        assert_eq!(plan(Some("int8-fp8"), BACKEND_CUDA, both).unwrap(), [1, 1]);
        assert!(plan(Some("int8-fp8"), BACKEND_CUDA, bf16).is_none());
        for mode in ["bf16", "int8-fp8"] {
            assert!(plan(Some(mode), BACKEND_CUDA, CAPABILITY_DIT_SHARD).is_none());
            assert!(plan(Some(mode), BACKEND_METAL, both).is_none());
        }
    }

    #[test]
    fn veda_does_not_offer_its_steps_to_the_prompt_and_decoder_workers() {
        use mmh3_core::worker::{
            CAPABILITY_DECODE_AUDIO, CAPABILITY_DECODE_VIDEO, CAPABILITY_DIT_SHARD,
            CAPABILITY_ENCODE_TEXT,
        };

        let address = String::from("fixture");
        let units = CAPABILITY_DIT_SHARD
            | CAPABILITY_ENCODE_TEXT
            | CAPABILITY_DECODE_VIDEO
            | CAPABILITY_DECODE_AUDIO;
        let settings = Settings {
            shape: GenerationShape::new(32, 32, 5).unwrap(),
            keyframes: vec![],
            references: vec![],
            sounds: vec![],
            clips: vec![],
            schedule: Schedule::uniform(1, 1.0, 1.0),
            sampler: Sampler::Euler,
            draft_steps: 0,
            steps: 1,
            seed: 1,
            shift_video: 1.0,
            shift_audio: 1.0,
            workers: vec![Machine {
                address: address.clone(),
                units,
            }],
            token: String::new(),
        };
        for (attention, active) in [
            ("veda", false),
            ("vsa", true),
            ("sol", true),
            ("dense", true),
        ] {
            let options = HashMap::from([("attention", attention)]);
            let sparse = sparse_attention(&options, false).unwrap();
            for draft in [true, false] {
                let phase = crate::models::phase_attention(&options, sparse, draft);
                assert_eq!(
                    settings.step_workers(phase.as_ref()).len(),
                    usize::from(active)
                );
            }
        }
        for unit in [
            CAPABILITY_DIT_SHARD,
            CAPABILITY_ENCODE_TEXT,
            CAPABILITY_DECODE_VIDEO,
            CAPABILITY_DECODE_AUDIO,
        ] {
            assert_eq!(settings.workers_for(unit), vec![address.as_str()]);
        }
    }

    #[test]
    fn the_prompt_stays_on_rank_zero_without_rebalancing_heads() {
        use mmh3_core::shard::Shard;

        let mut split = Shard::weighted(0, &[1.0, 4.0], &[3.0, 1.0], 622, 56, 1);
        assert_eq!(split.tokens[0], 0..124);
        keep_prompt_together(&mut split, 128).unwrap();
        assert_eq!(split.tokens, [0..128, 128..622]);
        assert_eq!(split.heads, [0..42, 42..56]);

        let mut equal = Shard::even(0, 3, 300, 56, 1);
        keep_prompt_together(&mut equal, 64).unwrap();
        assert_eq!(equal.tokens, [0..100, 100..200, 200..300]);
        keep_prompt_together(&mut equal, 280).unwrap();
        assert_eq!(equal.tokens, [0..280, 280..281, 281..300]);
        assert!(keep_prompt_together(&mut equal, 299).is_none());
    }

    #[test]
    fn the_draft_expands_before_audio_uses_the_next_random_values() {
        let mut noise = NormalSampler::new(17);
        let mut reference = NormalSampler::new(17);
        let mut video = Tensor::new(vec![1, 1, 2, 2], vec![1.0; 4]);
        let mut audio = Tensor::new(vec![1, 2, 1], vec![0.75; 2]);
        let options = HashMap::new();
        let first = SamplingStep {
            step: 0,
            draft_steps: 1,
            sampler: Sampler::Renoise,
            sigmas: &[1.0, 0.25, 0.0],
            draft: DraftGrid {
                spatial: true,
                temporal: None,
            },
        };
        first
            .video(&mut video, &[0.5; 4], &mut noise, &options)
            .unwrap();
        assert_eq!(video.shape, [1, 1, 4, 4]);
        for (value, expected) in video.data.iter().zip(reference.samples(16)) {
            assert_eq!(*value, 0.375 + 0.25 * expected);
        }
        first.advance(&mut audio, &[0.25; 2], &mut noise, &[1., 0.5, 0.]);
        for (value, expected) in audio.data.iter().zip(reference.samples(2)) {
            assert_eq!(*value, 0.25 + 0.5 * expected);
        }
        let last = SamplingStep { step: 1, ..first };
        let saved = video.clone();
        last.video(&mut video, &[], &mut noise, &options).unwrap();
        assert_eq!(video, saved);
        let before = audio.data.clone();
        last.advance(&mut audio, &[0.25; 2], &mut noise, &[1., 0.5, 0.]);
        for (value, previous) in audio.data.iter().zip(before) {
            assert_eq!(*value, previous - 0.125);
        }
        assert_eq!(noise.samples(2), reference.samples(2));
    }

    #[test]
    fn only_the_draft_overrides_the_default_sparse_threshold() {
        use crate::models::phase_attention;
        let options = HashMap::new();
        let routing = Some(mmh3_core::dit::sparse::SparseAttention::default());
        assert_eq!(phase_attention(&options, routing, false), routing);
        assert_eq!(
            phase_attention(&options, routing, true).unwrap().min_tokens,
            0
        );
        assert!(phase_attention(&options, None, true).is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_the_step_count_recomputes_the_draft_grid() {
        let options = HashMap::from([("draft-steps", "1"), ("width", "128"), ("height", "64")]);
        let mut settings = Settings::read_inputs(&options, &[], &[], String::new()).unwrap();
        assert!(settings.draft_grid(&options, false).unwrap().spatial);
        settings.draft_steps = 0;
        let grid = settings.draft_grid(&options, false).unwrap();
        assert_eq!(
            grid.video_shape(&settings.shape),
            settings.shape.video_latent_shape()
        );
        assert_eq!(settings.preview_shape(&options).unwrap().width, 128);
        settings.draft_steps = settings.steps;
        assert!(settings.draft_grid(&options, false).is_err());
    }

    #[test]
    fn drafts_only_reduce_the_selected_axes() {
        let shape = GenerationShape::new(640, 384, 73).unwrap();
        let options = HashMap::new();
        assert_eq!(
            DraftGrid::parse(&options, &shape, 0)
                .unwrap()
                .video_shape(&shape),
            [24, 22, 24, 40]
        );
        assert_eq!(
            DraftGrid::parse(&options, &shape, 1)
                .unwrap()
                .video_shape(&shape),
            [24, 22, 12, 20]
        );
        for (mode, expected) in [
            ("spatial", [24, 22, 12, 20]),
            ("temporal", [24, 12, 24, 40]),
            ("both", [24, 12, 12, 20]),
        ] {
            let options = HashMap::from([("draft-mode", mode)]);
            assert!(DraftGrid::parse(&options, &shape, 0).is_err());
            let draft = DraftGrid::parse(&options, &shape, 1).unwrap();
            assert_eq!(draft.video_shape(&shape), expected);
        }
    }

    #[test]
    fn temporal_drafts_refuse_step_workers_before_opening_a_session() {
        let options = HashMap::from([("draft-mode", "temporal"), ("draft-steps", "1")]);
        let arguments =
            ["--worker", "localhost:7834", "--worker-units", "steps"].map(str::to_owned);
        let (machines, _) = Settings::machines(&options, &arguments).unwrap();
        let error = Settings::read_inputs(&options, &arguments, &machines, String::new())
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("worker sessions carry no frame times")
        );
    }

    #[test]
    fn temporal_drafts_only_need_a_time_axis_to_reduce() {
        let shape = GenerationShape::new(672, 384, 73).unwrap();
        let mut options = HashMap::from([("draft-mode", "temporal")]);
        assert!(DraftGrid::parse(&options, &shape, 1).is_ok());
        let short = GenerationShape::new(672, 384, 5).unwrap();
        assert!(DraftGrid::parse(&options, &short, 1).is_err());
        options.insert("latent-upscaler", "cnn");
        assert!(DraftGrid::parse(&options, &shape, 1).is_err());
        options.insert("draft-mode", "both");
        assert!(DraftGrid::parse(&options, &shape, 1).is_err());
    }
}
