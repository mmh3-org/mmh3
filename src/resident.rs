//! Models kept in memory between the requests that use them.
//!
//! A machine with the memory for every model it is asked for keeps them all, and one without lets
//! go of the model it has used least until the next one fits. What identifies a kept model is not
//! the file alone but everything the load read from it, so a decoder built for one tile geometry
//! is not the one built for another.
//!
//! One table serves each device on both backends. A model belongs to the device that read it
//! rather than to the thread that asked for it, so the connection that reads a checkpoint is not
//! the only one that gets to use it. Two devices hold their models apart and take their turns
//! apart, which is what lets a machine compute on both at once.

use mmh3_core::dit::timestep::Modality;
use mmh3_core::safetensors::SafeTensors;
use mmh3_core::tensor::Tensor;
use mmh3_core::vision::VisionPrompt;
#[cfg(feature = "cuda")]
use mmh3_cuda::vision::VisionEmbeddings;
#[cfg(feature = "metal")]
use mmh3_metal::{text_encoder::PicturePrefix, vision::VisionEmbeddings};
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
pub type TextEncoder = mmh3_cuda::text_encoder::CudaTextEncoder;
#[cfg(feature = "metal")]
pub type TextEncoder = mmh3_metal::text_encoder::MetalTextEncoder;
#[cfg(feature = "cuda")]
pub type VideoDecoder = mmh3_cuda::vae::CudaVideoDecoder;
#[cfg(feature = "metal")]
pub type VideoDecoder = mmh3_metal::vae::MetalVideoDecoder;
#[cfg(feature = "cuda")]
pub type AudioDecoder = mmh3_cuda::audio_vae::CudaAudioDecoder;
#[cfg(feature = "metal")]
pub type AudioDecoder = mmh3_metal::audio_vae::MetalAudioDecoder;
#[cfg(feature = "cuda")]
pub type LatentUpscaler = mmh3_cuda::latent_upscaler::CudaLatentUpscaler;
#[cfg(feature = "metal")]
pub type LatentUpscaler = mmh3_metal::latent_upscaler::MetalLatentUpscaler;
/// The DiT a rank runs its share of a step on.
#[cfg(feature = "cuda")]
pub type Dit = mmh3_cuda::dit::CudaDit;
#[cfg(feature = "metal")]
pub type Dit = mmh3_metal::dit::MetalDit;

/// The most devices this process keeps models for, which is a table apiece. It matches what the
/// backend computes on at once, and a Mac has the one.
#[cfg(feature = "cuda")]
pub const DEVICES: usize = mmh3_cuda::MAX_DEVICES;
#[cfg(feature = "metal")]
pub const DEVICES: usize = 1;

/// The checkpoint a kept video decoder was built from, with the tile geometry it was built for.
/// A request may ask for another geometry, which is another decoder.
pub type VideoDecoderKey = (u64, usize, usize);

/// What a kept picture VAE is: its checkpoint and the tile geometry a picture decodes in.
pub(crate) fn picture_decoder_key(file: &SafeTensors) -> VideoDecoderKey {
    use mmh3_core::vae::{DEFAULT_TILE_SIZE, PICTURE_TILE_OVERLAP_MIN};

    (
        file.local_identity(),
        DEFAULT_TILE_SIZE,
        PICTURE_TILE_OVERLAP_MIN,
    )
}

/// One LoRA or patch a DiT has taken: the file, the strength as the bits of the number so that two
/// of these compare, and whether it was merged into the weights or kept beside them.
pub type AdapterKey = (u64, u32, u8);

/// What a kept DiT is: the checkpoint it was read from, the adapters applied to it in the order
/// they were applied, since they do not commute, and on Metal the Veda predictor it carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DitKey {
    pub checkpoint: u64,
    pub adapters: Vec<AdapterKey>,
    #[cfg(feature = "metal")]
    pub predictor: Option<u64>,
}

impl DitKey {
    /// Whether a DiT kept under `kept` becomes this one by taking the rest of its adapters:
    /// adapters only ever add, so it is the same checkpoint, the same predictor and its adapters
    /// begin these.
    pub fn builds_on(&self, kept: &DitKey) -> bool {
        #[cfg(feature = "metal")]
        if self.predictor != kept.predictor {
            return false;
        }
        self.checkpoint == kept.checkpoint && self.adapters.starts_with(&kept.adapters)
    }
}

/// The cache key and ordered adapters for the checkpoints selected for this run.
pub(crate) fn dit_key(
    files: &crate::models::DitFiles,
    options: &HashMap<&str, &str>,
) -> Result<(DitKey, Adapters), Box<dyn Error>> {
    let file = &files.base;
    let adapters = files.adapters(options, SafeTensors::local_identity)?;
    let key = DitKey {
        checkpoint: file.local_identity(),
        adapters: adapters
            .iter()
            .map(|(_, adapter)| (adapter.digest, adapter.strength.to_bits(), adapter.mode))
            .collect(),
        #[cfg(feature = "metal")]
        predictor: None,
    };
    Ok((key, adapters))
}

/// Adapters with the files they come from, in the order they apply.
type Adapters = Vec<(SafeTensors, mmh3_core::worker::Adapter)>;

#[cfg(feature = "cuda")]
use mmh3_cuda::video_encoder::{CudaVideoEncoder as VideoEncoder, Posterior, Temporal};
#[cfg(feature = "metal")]
use mmh3_metal::video_encoder::{MetalVideoEncoder as VideoEncoder, Posterior, Temporal};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContextPicture {
    Edit { encoded: u64, vision: u64 },
    Video(u64),
}

struct Pictures {
    encoder: u64,
    pixels: Vec<u64>,
    posteriors: Arc<[Posterior]>,
}

/// A local video can override the encoder's attention precision. Workers and images kept by
/// the server always encode at the device default, independently of the DiT's precision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextKey {
    pub encoder: u64,
    pub ids: Vec<u32>,
    pub references: Vec<ContextPicture>,
    #[cfg(feature = "metal")]
    pub attention: mmh3_metal::AttentionPrecision,
}

impl ContextKey {
    pub fn text(encoder: u64, ids: Vec<u32>) -> Self {
        Self {
            encoder,
            ids,
            references: Vec::new(),
            #[cfg(feature = "metal")]
            attention: crate::metal::default_attention_precision(),
        }
    }
}

type Prompt = (Tensor, Vec<Modality>);

fn prompt_limit(value: &str) -> usize {
    match value.as_bytes() {
        [digit @ b'1'..=b'8'] => usize::from(digit - b'0'),
        _ => 1,
    }
}

#[cfg(feature = "metal")]
fn single_use_encoder(
    file: &SafeTensors,
    attention: mmh3_metal::AttentionPrecision,
) -> Result<TextEncoder, Box<dyn Error>> {
    let mut encoder = TextEncoder::load_fitting(file)?;
    encoder.set_precision(crate::metal::default_linear_precision(), attention)?;
    encoder.read_once();
    Ok(encoder)
}

#[derive(Clone, Copy)]
pub(crate) enum PromptInput<'a> {
    Text(&'a [u32]),
    Vision(&'a VisionPrompt),
}

impl PromptInput<'_> {
    fn encode(
        self,
        encoder: &TextEncoder,
        embeddings: &[VisionEmbeddings],
    ) -> Result<Prompt, Box<dyn Error>> {
        Ok(match self {
            Self::Text(ids) => (encoder.encode(ids, &[])?.context, Vec::new()),
            Self::Vision(prompt) => (
                encoder.encode_prompt(prompt, embeddings, &[])?.context,
                prompt.modalities.clone(),
            ),
        })
    }
}

pub(crate) fn encode_prompt(
    file: &SafeTensors,
    key: Option<ContextKey>,
    #[allow(unused_variables)] options: &HashMap<&str, &str>,
    input: PromptInput<'_>,
    prepare: impl Fn() -> Result<Vec<VisionEmbeddings>, Box<dyn Error>>,
) -> Result<Prompt, Box<dyn Error>> {
    let Some(key) = key else {
        return with_room(|| {
            let inputs = prepare()?;
            #[cfg(feature = "cuda")]
            let encoder = TextEncoder::load_fitting(file)?;
            #[cfg(feature = "metal")]
            let encoder = single_use_encoder(file, crate::metal::attention_precision(options)?)?;
            input.encode(&encoder, &inputs)
        });
    };

    // Release the vision tower before loading a text encoder. Keep the
    // embeddings if another model has to give up its place on the device.
    let mut prepared = None;
    #[cfg(feature = "metal")]
    let mut try_prefix = true;
    Table::new(current_device()).with_room(|models| {
        models.encode_cached(&key, |models| {
            #[cfg(feature = "metal")]
            if let PromptInput::Vision(prompt) = input
                && !key.references.is_empty()
                && std::mem::take(&mut try_prefix)
            {
                let kept = models.prefix.take().filter(|(pictures, prefix)| {
                    *pictures == key.references
                        && prefix.matches(key.encoder, key.attention, prompt)
                });
                let attempt = if let Some((_, prefix)) = kept {
                    models.with_text_encoder(file.path(), &key, |encoder| {
                        let states = encoder.continue_prompt(prompt, &prefix)?;
                        if states.is_some() {
                            println!("reused {} picture prompt tokens", prefix.rows());
                        }
                        Ok((states, Some(prefix)))
                    })
                } else {
                    let inputs = prepared.insert(prepare()?);
                    models.with_text_encoder(file.path(), &key, |encoder| {
                        let (states, prefix) = encoder.encode_picture_prefix(prompt, inputs)?;
                        Ok((Some(states), prefix))
                    })
                };
                match attempt {
                    Ok((states, prefix)) => {
                        models.prefix = prefix.map(|prefix| (key.references.clone(), prefix));
                        if let Some(states) = states {
                            return Ok((states, prompt.modalities.clone()));
                        }
                    }
                    // If retaining the prefix cost us the working space, drop
                    // it and run the usual pass before evicting another model.
                    Err(error) if out_of_memory(&*error) => {}
                    Err(error) => return Err(error),
                }
            }
            let inputs = match &prepared {
                Some(inputs) => inputs,
                None => prepared.insert(prepare()?),
            };
            models.with_text_encoder(file.path(), &key, |encoder| input.encode(encoder, inputs))
        })
    })
}

/// The VAE produces a distribution. Only the caller knows which noise stream to sample it with.
pub(crate) fn picture_posteriors(
    file: &SafeTensors,
    pictures: &[&mmh3_core::picture::Picture],
) -> Result<Arc<[Posterior]>, Box<dyn Error>> {
    use mmh3_core::vae::{DEFAULT_TILE_SIZE, PICTURE_TILE_OVERLAP_MIN};

    let encode = || -> Result<Arc<[Posterior]>, Box<dyn Error>> {
        let encoder = VideoEncoder::load(
            file,
            Temporal::Frame,
            DEFAULT_TILE_SIZE,
            PICTURE_TILE_OVERLAP_MIN,
        )?;
        let posteriors = pictures
            .iter()
            .map(|picture| encoder.encode_picture(&picture.to_tensor()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(posteriors.into())
    };
    if !crate::generation::keeps_models() {
        return encode();
    }
    let encoder = file.local_identity();
    let pixels: Vec<_> = pictures
        .iter()
        .map(|picture| crate::pictures::digest(picture))
        .collect();
    Table::new(current_device()).with_room(|models| {
        models.touch();
        if let Some(kept) = &models.pictures
            && kept.encoder == encoder
            && kept.pixels == pixels
        {
            println!("reused {} picture posteriors", pixels.len());
            return Ok(Arc::clone(&kept.posteriors));
        }
        let posteriors = encode()?;
        models.pictures = Some(Pictures {
            encoder,
            pixels: pixels.clone(),
            posteriors: Arc::clone(&posteriors),
        });
        Ok(posteriors)
    })
}

/// One model, and when it was last used.
struct Slot<K, T> {
    kept: Option<(K, T)>,
    used: u64,
}

impl<K, T> Slot<K, T> {
    const fn new() -> Self {
        Self {
            kept: None,
            used: 0,
        }
    }

    /// When this slot was last used, or None when it holds nothing to let go of.
    fn releasable(&self) -> Option<u64> {
        self.kept.as_ref().map(|_| self.used)
    }
}

/// Which model to let go of.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    #[cfg(feature = "metal")]
    PicturePrefix,
    TextEncoder,
    VideoDecoder,
    PictureDecoder,
    AudioDecoder,
    #[cfg(feature = "metal")]
    DwdDecoder,
    LatentUpscaler,
    Dit,
    /// The blocks a DiT kept on the device, which it reads on the way until it keeps some again.
    DitBlocks,
}

impl Kind {
    /// What a line about letting go of one calls it.
    fn name(self) -> &'static str {
        match self {
            #[cfg(feature = "metal")]
            Kind::PicturePrefix => "the picture prefix",
            Kind::TextEncoder => "the text encoder",
            Kind::VideoDecoder => "the video VAE",
            Kind::PictureDecoder => "the picture VAE",
            Kind::AudioDecoder => "the audio VAE",
            #[cfg(feature = "metal")]
            Kind::DwdDecoder => "the DWD refiner",
            Kind::LatentUpscaler => "the latent upscaler",
            Kind::Dit => "the DiT",
            Kind::DitBlocks => "the DiT's blocks",
        }
    }

    /// What a program reading an answer calls it.
    fn key(self) -> &'static str {
        match self {
            #[cfg(feature = "metal")]
            Kind::PicturePrefix => "picture_prefix",
            Kind::TextEncoder => "text_encoder",
            Kind::VideoDecoder => "video_vae",
            Kind::PictureDecoder => "image_vae",
            Kind::AudioDecoder => "audio_vae",
            #[cfg(feature = "metal")]
            Kind::DwdDecoder => "dwd",
            Kind::LatentUpscaler => "latent_upscaler",
            Kind::Dit | Kind::DitBlocks => "dit",
        }
    }
}

#[cfg(feature = "metal")]
type DwdKey = (
    u64,
    mmh3_metal::LinearPrecision,
    mmh3_metal::AttentionPrecision,
);

/// The models one device is holding on to.
pub struct Models {
    /// Which device they were read onto, for the lines that say what became of them.
    device: usize,
    #[cfg(feature = "metal")]
    stream_text: bool,
    text_encoder: Slot<u64, TextEncoder>,
    video_decoder: Slot<VideoDecoderKey, VideoDecoder>,
    /// The picture VAE of MiniMax H3 Image, apart from the video VAE so that a picture after a
    /// video, or a video after a picture, finds its own still here.
    picture_decoder: Slot<VideoDecoderKey, VideoDecoder>,
    audio_decoder: Slot<u64, AudioDecoder>,
    #[cfg(feature = "metal")]
    dwd_decoder: Slot<DwdKey, mmh3_metal::vae::dwd::MetalDwdDecoder>,
    latent_upscaler: Slot<u64, LatentUpscaler>,
    dit: Slot<DitKey, Dit>,
    contexts: Vec<(ContextKey, Prompt)>,
    prompt_limit: usize,
    pictures: Option<Pictures>,
    #[cfg(feature = "metal")]
    prefix: Option<(Vec<ContextPicture>, PicturePrefix)>,
    /// Counts the uses, so that the least recent one is the smallest.
    tick: u64,
    /// When a model was last asked for, for letting go of them all after a quiet while.
    touched: Option<Instant>,
    /// The DiTs lent out of the table to runs that have not put them back yet.
    lent: usize,
}

impl Models {
    pub const fn new(device: usize) -> Self {
        Self {
            device,
            #[cfg(feature = "metal")]
            stream_text: false,
            text_encoder: Slot::new(),
            video_decoder: Slot::new(),
            picture_decoder: Slot::new(),
            audio_decoder: Slot::new(),
            #[cfg(feature = "metal")]
            dwd_decoder: Slot::new(),
            latent_upscaler: Slot::new(),
            dit: Slot::new(),
            contexts: Vec::new(),
            prompt_limit: 1,
            pictures: None,
            #[cfg(feature = "metal")]
            prefix: None,
            tick: 0,
            touched: None,
            lent: 0,
        }
    }

    /// The server and a local worker can use the same plain-text prompt.
    pub fn encode_text(&mut self, path: &Path, key: &ContextKey) -> Result<Tensor, Box<dyn Error>> {
        self.encode_cached(key, |models| {
            models.with_text_encoder(path, key, |encoder| {
                Ok((encoder.encode(&key.ids, &[])?.context, Vec::new()))
            })
        })
        .map(|(context, _)| context)
    }

    fn encode_cached(
        &mut self,
        key: &ContextKey,
        encode: impl FnOnce(&mut Self) -> Result<Prompt, Box<dyn Error>>,
    ) -> Result<Prompt, Box<dyn Error>> {
        if let Some(prompt) = self.context(key) {
            println!("reused {} encoded prompt tokens", prompt.0.shape[0]);
            return Ok(prompt);
        }
        let prompt = encode(self)?;
        self.keep_context(key.clone(), prompt.0.clone(), prompt.1.clone());
        Ok(prompt)
    }

    fn with_text_encoder<T>(
        &mut self,
        path: &Path,
        key: &ContextKey,
        encode: impl FnOnce(&TextEncoder) -> Result<T, Box<dyn Error>>,
    ) -> Result<T, Box<dyn Error>> {
        // Metal budgets each process separately. Several workers on one Mac may each
        // have room for the encoder and the DiT but exhaust shared memory together.
        #[cfg(feature = "metal")]
        if self.stream_text {
            let file = SafeTensors::open_version(path, key.encoder)?;
            let encoder = single_use_encoder(&file, key.attention)?;
            return encode(&encoder);
        }
        encode(self.text_encoder(path, key)?)
    }

    /// The same encoder may be used at different precisions by consecutive requests.
    pub fn text_encoder(
        &mut self,
        path: &Path,
        key: &ContextKey,
    ) -> Result<&TextEncoder, Box<dyn Error>> {
        if self.text_encoder.kept.as_ref().map(|(kept, _)| *kept) != Some(key.encoder) {
            self.text_encoder.kept = None;
            let file = SafeTensors::open_version(path, key.encoder)?;
            let encoder = self.read_fitting(
                || load(path, || TextEncoder::load(&file)),
                || load(path, || TextEncoder::load_fitting(&file)),
            )?;
            self.text_encoder.kept = Some((key.encoder, encoder));
        }
        self.text_encoder.used = self.touch();
        let encoder = &mut self.text_encoder.kept.as_mut().expect("just loaded").1;
        #[cfg(feature = "metal")]
        encoder.set_precision(crate::metal::default_linear_precision(), key.attention)?;
        Ok(encoder)
    }

    pub fn context(&mut self, key: &ContextKey) -> Option<Prompt> {
        let i = self.contexts.iter().position(|(kept, _)| kept == key)?;
        self.contexts[i..].rotate_left(1);
        self.touch();
        self.contexts.last().map(|(_, prompt)| prompt.clone())
    }

    pub fn keep_context(&mut self, key: ContextKey, context: Tensor, modalities: Vec<Modality>) {
        // A long prompt may still be the sole entry, as on a device without history.
        self.contexts.retain(|(kept, _)| kept != &key);
        self.contexts.push((key, (context, modalities)));
        while self.contexts.len() > 1
            && (self.contexts.len() > self.prompt_limit
                || self
                    .contexts
                    .iter()
                    .map(|(_, (states, _))| states.shape[0])
                    .sum::<usize>()
                    > 4096)
        {
            self.contexts.remove(0);
        }
        self.touch();
    }

    /// The video decoder of `path` for the tile geometry `key` names.
    pub fn video_decoder(
        &mut self,
        path: &Path,
        key: VideoDecoderKey,
    ) -> Result<&VideoDecoder, Box<dyn Error>> {
        if self.video_decoder.kept.as_ref().map(|(kept, _)| *kept) != Some(key) {
            self.video_decoder.kept = None;
            let file = SafeTensors::open_version(path, key.0)?;
            let decoder = self.read_video_decoder(&file, key)?;
            self.video_decoder.kept = Some((key, decoder));
        }
        self.video_decoder.used = self.touch();
        Ok(&self.video_decoder.kept.as_ref().expect("just loaded").1)
    }

    /// The picture VAE used by both the reference encoder and the decoder.
    pub fn picture_decoder(&mut self, file: &SafeTensors) -> Result<&VideoDecoder, Box<dyn Error>> {
        let key = picture_decoder_key(file);
        if !self.has_picture_decoder(key) {
            self.picture_decoder.kept = None;
            let decoder = self.read_video_decoder(file, key)?;
            self.picture_decoder.kept = Some((key, decoder));
        }
        self.picture_decoder.used = self.touch();
        Ok(&self.picture_decoder.kept.as_ref().expect("just loaded").1)
    }

    /// Whether the kept picture VAE is the one `key` names.
    pub fn has_picture_decoder(&self, key: VideoDecoderKey) -> bool {
        self.picture_decoder.kept.as_ref().map(|(kept, _)| *kept) == Some(key)
    }

    fn read_video_decoder(
        &mut self,
        file: &SafeTensors,
        (_, tile_size, tile_overlap): VideoDecoderKey,
    ) -> Result<VideoDecoder, Box<dyn Error>> {
        self.read(|| {
            load(file.path(), || {
                #[allow(unused_mut)]
                let mut decoder = VideoDecoder::load(file, "", tile_size, tile_overlap)?;
                #[cfg(feature = "metal")]
                decoder.set_precision(
                    crate::metal::default_linear_precision(),
                    crate::metal::default_attention_precision(),
                )?;
                Ok::<_, Box<dyn Error>>(decoder)
            })
        })
    }

    /// Lets go of models, the one used least first, until the device has room for `bytes` more
    /// beside what it holds, keeping a kept DiT that `dit` builds on and a picture VAE kept under
    /// `decoder`, and says how many went. A picture asks this once its prompt is encoded, with
    /// what it has yet to read and the room its steps work in, which is measured. A video's models
    /// kept from before go first, since they were used before the text encoder, and a DiT that
    /// `dit` does not build on goes before the encoder too, since the picture's own would push it
    /// out anyway.
    /// The encoder goes last: reading it again for the next prompt is cheaper than reading the DiT
    /// again for this picture's steps, and it is better let go of now than by a step that ran out
    /// of memory first and had to let go of what it found. The free memory is held to
    /// `--vram-budget`, so a machine answering for a smaller one lets go as that one would.
    pub fn make_room(&mut self, bytes: usize, dit: &DitKey, decoder: VideoDecoderKey) -> usize {
        let mut kept = Vec::new();
        if self.dit_key().is_some_and(|key| dit.builds_on(key)) {
            kept.extend([Kind::Dit, Kind::DitBlocks]);
        }
        if self.has_picture_decoder(decoder) {
            kept.push(Kind::PictureDecoder);
        }
        let mut released = 0;
        loop {
            let Some(free) = free_bytes(self.device) else {
                return released;
            };
            if free >= bytes {
                return released;
            }
            let Some(kind) = self.release_oldest_except(&kept) else {
                return released;
            };
            println!(
                "device {} has {:.1} GB left and the picture wants {:.1} GB, so let go of {}",
                self.device,
                free as f64 / (1u64 << 30) as f64,
                bytes as f64 / (1u64 << 30) as f64,
                kind.name()
            );
            released += 1;
        }
    }

    /// The audio decoder of `path`, loaded unless the kept one came from the same checkpoint.
    pub fn audio_decoder(
        &mut self,
        path: &Path,
        key: u64,
    ) -> Result<&AudioDecoder, Box<dyn Error>> {
        if self.audio_decoder.kept.as_ref().map(|(kept, _)| *kept) != Some(key) {
            self.audio_decoder.kept = None;
            let file = SafeTensors::open_version(path, key)?;
            let decoder = self.read(|| load(path, || AudioDecoder::load(&file, "")))?;
            self.audio_decoder.kept = Some((key, decoder));
        }
        self.audio_decoder.used = self.touch();
        Ok(&self.audio_decoder.kept.as_ref().expect("just loaded").1)
    }

    #[cfg(feature = "metal")]
    pub(crate) fn dwd_decoder(
        &mut self,
        file: &SafeTensors,
        key: DwdKey,
    ) -> Result<&mmh3_metal::vae::dwd::MetalDwdDecoder, Box<dyn Error>> {
        if self.dwd_decoder.kept.as_ref().map(|(kept, _)| *kept) != Some(key) {
            self.dwd_decoder.kept = None;
            let decoder =
                self.read(|| mmh3_metal::vae::dwd::MetalDwdDecoder::load(file, key.1, key.2))?;
            self.dwd_decoder.kept = Some((key, decoder));
        }
        self.dwd_decoder.used = self.touch();
        Ok(&self.dwd_decoder.kept.as_ref().expect("just loaded").1)
    }

    /// The latent upscaler of `path`, loaded unless the kept one came from the same checkpoint.
    pub fn latent_upscaler(
        &mut self,
        path: &Path,
        key: u64,
    ) -> Result<&LatentUpscaler, Box<dyn Error>> {
        if self.latent_upscaler.kept.as_ref().map(|(kept, _)| *kept) != Some(key) {
            self.latent_upscaler.kept = None;
            let file = SafeTensors::open_version(path, key)?;
            let upscaler = self.read(|| load(path, || LatentUpscaler::load(&file)))?;
            self.latent_upscaler.kept = Some((key, upscaler));
        }
        self.latent_upscaler.used = self.touch();
        Ok(&self.latent_upscaler.kept.as_ref().expect("just loaded").1)
    }

    /// Reads a model. When the device has no memory left, lets go of the model used least and
    /// tries again, until there is nothing left to let go of and the read fails as it would have
    /// on a machine that was holding nothing.
    ///
    /// A read sets nothing aside beforehand. What it and the work after it take cannot be known
    /// from the size of a checkpoint, and a machine that guessed would either let go of models it
    /// had the room for or keep models it did not. A picture, whose steps' room was measured,
    /// asks for it with `make_room` instead.
    pub fn read<T, E: Into<Box<dyn Error>>>(
        &mut self,
        read: impl FnMut() -> Result<T, E>,
    ) -> Result<T, Box<dyn Error>> {
        self.read_keeping(read, &[])
    }

    /// `read`, letting go of none of `kept`.
    fn read_keeping<T, E: Into<Box<dyn Error>>>(
        &mut self,
        mut read: impl FnMut() -> Result<T, E>,
        kept: &[Kind],
    ) -> Result<T, Box<dyn Error>> {
        loop {
            match read().map_err(Into::into) {
                Err(error) if out_of_memory(&*error) => match self.release_oldest_except(kept) {
                    Some(released) => println!(
                        "device {} had no memory left, so let go of {} and tried again",
                        self.device,
                        released.name()
                    ),
                    None => return Err(error),
                },
                result => return result,
            }
        }
    }

    /// `read`, and when there is nothing left to let go of and the whole model still does not fit,
    /// `fitting`, which reads a model that keeps what fits of its weights and reads the rest from
    /// the disk as it runs. The other models go first, since a model that reads on the way is a
    /// slower one, except for a DiT, which gives up its blocks but stays: reading it again and
    /// patching it costs more than a text encoder that reads a few layers on the way.
    pub fn read_fitting<T, E: Into<Box<dyn Error>>, F: Into<Box<dyn Error>>>(
        &mut self,
        whole: impl FnMut() -> Result<T, E>,
        fitting: impl FnOnce() -> Result<T, F>,
    ) -> Result<T, Box<dyn Error>> {
        match self.read_keeping(whole, &[Kind::Dit]) {
            Err(error) if out_of_memory(&*error) => fitting().map_err(Into::into),
            result => result,
        }
    }

    /// Counts one use, and says which one it is.
    fn touch(&mut self) -> u64 {
        self.tick += 1;
        self.touched = Some(Instant::now());
        self.tick
    }

    /// How long since a model was last asked for, or None while none has been.
    fn idle_for(&self) -> Option<Duration> {
        self.touched.map(|touched| touched.elapsed())
    }

    /// What this machine is holding on to, for an answer about what a request would find here.
    pub fn kept(&self) -> Vec<&'static str> {
        [
            (self.text_encoder.kept.is_some(), Kind::TextEncoder),
            (self.video_decoder.kept.is_some(), Kind::VideoDecoder),
            (self.picture_decoder.kept.is_some(), Kind::PictureDecoder),
            (self.audio_decoder.kept.is_some(), Kind::AudioDecoder),
            #[cfg(feature = "metal")]
            (self.dwd_decoder.kept.is_some(), Kind::DwdDecoder),
            (self.latent_upscaler.kept.is_some(), Kind::LatentUpscaler),
            (self.dit.kept.is_some(), Kind::Dit),
        ]
        .into_iter()
        .filter(|(kept, _)| *kept)
        .map(|(_, kind)| kind.key())
        .collect()
    }

    /// Lets go of every model, and says how many there were.
    pub fn release_all(&mut self) -> usize {
        #[cfg(feature = "metal")]
        {
            self.prefix = None;
        }
        let mut released = 0;
        while self.release_oldest().is_some() {
            released += 1;
        }
        self.contexts.clear();
        self.pictures = None;
        self.touched = None;
        released
    }

    fn release_if_idle(&mut self, idle: Duration) -> usize {
        if self.lent == 0 && self.idle_for().is_some_and(|quiet| quiet >= idle) {
            self.release_all()
        } else {
            0
        }
    }

    /// What the kept DiT is, for a caller deciding whether it has anything to read at all.
    pub fn dit_key(&self) -> Option<&DitKey> {
        self.dit.kept.as_ref().map(|(key, _)| key)
    }

    /// The kept DiT, taken out of the table so that the caller can build on it. It is in the table
    /// again once the caller puts it back, and gone when it does not: a DiT that took half of a
    /// session's adapters is not one anybody asked for.
    pub fn take_dit(&mut self) -> Option<(DitKey, Dit)> {
        self.dit.kept.take()
    }

    /// A copy onto this table's device of a DiT from `checkpoint` that another device of this
    /// process keeps and has not lent out, with the key it is kept under and that device. `None`
    /// when no device does, or when the copy failed, which leaves the caller to read it from the
    /// disk.
    ///
    /// NOTE: this holds its own table while it waits for another's, so a device that waits in here
    /// is one the others do not wait for in turn.
    #[cfg(feature = "cuda")]
    pub fn copy_dit(&mut self, checkpoint: u64) -> Option<(DitKey, Dit, usize)> {
        let own = self.device;
        lock_copying().push(own);
        let copied = (0..DEVICES)
            .filter(|&device| device != own && MODELS[device].get().is_some())
            .find_map(|device| {
                let other = wait_for_table(device)?;
                let (key, dit) = other
                    .dit
                    .kept
                    .as_ref()
                    .filter(|(key, _)| key.checkpoint == checkpoint)?;
                match self.read_fitting(|| dit.copy_here(false), || dit.copy_here(true)) {
                    Ok(copy) => Some((key.clone(), copy, device)),
                    Err(error) => {
                        eprintln!("warning: copying the DiT of device {device}: {error}");
                        None
                    }
                }
            });
        lock_copying().retain(|&device| device != own);
        copied
    }

    /// The kept DiT, lent out of the table for a run, which puts it back with `return_dit`.
    pub fn lend_dit(&mut self) -> Option<(DitKey, Dit)> {
        let lent = self.dit.kept.take();
        self.lent += usize::from(lent.is_some());
        lent
    }

    /// Finish a loan even when a failed session can no longer vouch for the model's readers.
    pub fn return_dit(
        &mut self,
        model: (DitKey, Dit),
        result: Result<(), Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        self.lent -= 1;
        if result.is_ok() {
            self.keep_dit(model.0, model.1);
        } else {
            drop(model);
        }
        RETURNED[self.device].notify_all();
        result
    }

    /// Keeps a DiT for the sessions that follow.
    pub fn keep_dit(&mut self, key: DitKey, dit: Dit) -> &mut Dit {
        self.dit.used = self.touch();
        &mut self.dit.kept.insert((key, dit)).1
    }

    /// Lets go of the model used least recently, and says which it was.
    fn release_oldest(&mut self) -> Option<Kind> {
        self.release_oldest_except(&[])
    }

    /// Lets go of the model used least recently that is none of `kept`, and says which it was.
    ///
    /// A DiT gives up its blocks before it goes as a whole, so that the next run finds it here and
    /// only reads on the way what the other model left no room for. A DiT in `kept` still gives up
    /// its blocks unless `kept` holds those too.
    fn release_oldest_except(&mut self, kept: &[Kind]) -> Option<Kind> {
        #[cfg(feature = "metal")]
        if !kept.contains(&Kind::PicturePrefix) && self.prefix.take().is_some() {
            return Some(Kind::PicturePrefix);
        }
        let mut models = [
            (self.text_encoder.releasable(), Kind::TextEncoder),
            (self.video_decoder.releasable(), Kind::VideoDecoder),
            (self.picture_decoder.releasable(), Kind::PictureDecoder),
            (self.audio_decoder.releasable(), Kind::AudioDecoder),
            #[cfg(feature = "metal")]
            (self.dwd_decoder.releasable(), Kind::DwdDecoder),
            (self.latent_upscaler.releasable(), Kind::LatentUpscaler),
            (self.dit.releasable(), Kind::Dit),
        ]
        .into_iter()
        .filter_map(|(used, kind)| Some((used?, kind)))
        .collect::<Vec<_>>();
        models.sort_by_key(|(used, _)| *used);
        let kind = models.into_iter().find_map(|(_, kind)| {
            #[cfg(feature = "cuda")]
            if kind == Kind::Dit
                && !kept.contains(&Kind::DitBlocks)
                && let Some((_, dit)) = &self.dit.kept
                && dit.give_up_blocks().unwrap_or(false)
            {
                return Some(Kind::DitBlocks);
            }
            (!kept.contains(&kind)).then_some(kind)
        })?;
        match kind {
            #[cfg(feature = "metal")]
            Kind::PicturePrefix => unreachable!(),
            Kind::DitBlocks => {}
            Kind::TextEncoder => self.text_encoder.kept = None,
            Kind::VideoDecoder => self.video_decoder.kept = None,
            Kind::PictureDecoder => self.picture_decoder.kept = None,
            Kind::AudioDecoder => self.audio_decoder.kept = None,
            #[cfg(feature = "metal")]
            Kind::DwdDecoder => self.dwd_decoder.kept = None,
            Kind::LatentUpscaler => self.latent_upscaler.kept = None,
            Kind::Dit => self.dit.kept = None,
        }
        Some(kind)
    }
}

/// `1 model` or `3 models`, for a line that says how many were let go of.
fn counted(models: usize) -> String {
    match models {
        1 => "1 model".to_owned(),
        models => format!("{models} models"),
    }
}

/// Loads a model, saying what it read and how long it took.
fn load<T, E: Into<Box<dyn Error>>>(
    path: &Path,
    read: impl FnOnce() -> Result<T, E>,
) -> Result<T, Box<dyn Error>> {
    let started = Instant::now();
    let model = read().map_err(Into::into)?;
    println!(
        "loaded {} in {:.1} s",
        path.display(),
        started.elapsed().as_secs_f64()
    );
    Ok(model)
}

/// Takes `--vram-budget GB`, which holds this process to that much of the device and fails an
/// allocation past it as a device that small would. It is how a machine with memory to spare
/// answers for one without.
pub fn take_budget(options: &HashMap<&str, &str>) -> Result<(), Box<dyn Error>> {
    let gigabytes = crate::cli::option_float(options, "vram-budget", 0.0)?;
    if gigabytes < 0.0 {
        return Err("--vram-budget must not be negative".into());
    }
    let budget = (f64::from(gigabytes) * (1u64 << 30) as f64) as usize;
    #[cfg(feature = "cuda")]
    mmh3_cuda::set_allocation_limit(budget);
    #[cfg(feature = "metal")]
    mmh3_metal::set_allocation_limit(budget);
    Ok(())
}

/// What `device` has left for this process, held to `--vram-budget`, or None when it cannot say.
/// On a Mac it is what the device recommends one process fill less what this one holds, so what
/// other programs hold is not counted against it.
fn free_bytes(device: usize) -> Option<usize> {
    #[cfg(feature = "cuda")]
    return mmh3_cuda::free_bytes_on(device).ok();
    #[cfg(feature = "metal")]
    {
        let _ = device;
        mmh3_metal::free_bytes().ok()
    }
}

/// Whether an error is the device saying it has no memory left, which a caller holding models it
/// could let go of can do something about.
#[cfg(feature = "cuda")]
pub fn out_of_memory(error: &(dyn Error + 'static)) -> bool {
    error
        .downcast_ref::<mmh3_cuda::CudaError>()
        .is_some_and(mmh3_cuda::CudaError::is_out_of_memory)
        || error
            .downcast_ref::<mmh3_cuda::model::Error>()
            .is_some_and(mmh3_cuda::model::Error::is_out_of_memory)
}

#[cfg(feature = "metal")]
pub fn out_of_memory(error: &(dyn Error + 'static)) -> bool {
    error
        .downcast_ref::<mmh3_metal::Error>()
        .is_some_and(mmh3_metal::Error::is_out_of_memory)
}

/// Where one connection takes its models from, which is the table this process shares between
/// every connection computing on the same device.
pub struct Table {
    device: usize,
}

impl Table {
    /// A table on `device`. A connection that computes on one device takes its models from one
    /// table, and two connections on two devices wait for nothing of each other's.
    pub const fn new(device: usize) -> Self {
        Self { device }
    }

    /// The device its models were read onto.
    pub const fn device(&self) -> usize {
        self.device
    }

    /// Lets go of everything when the device ran out of memory, so that a request that failed for
    /// want of it does not leave the next one to fail the same way. A read finds its own room by
    /// letting go and trying again, but the work after a read has no such moment: it is handed a
    /// model and runs, and this is where a machine that has filled itself up gets a clear device
    /// back.
    pub fn let_go_if_out_of_memory<T>(&mut self, result: &Result<T, Box<dyn Error>>) {
        let Err(error) = result else {
            return;
        };
        if !out_of_memory(&**error) {
            return;
        }
        let device = self.device;
        match self.borrow().release_all() {
            0 => {}
            released => println!(
                "device {device} ran out of memory, so let go of {}",
                counted(released)
            ),
        }
    }

    /// Lets go of the model used least on this device, and says whether there was one, for work
    /// that ran out of memory and can run again but cannot wait for a DiT to come back: a step,
    /// whose own DiT is the one lent out.
    pub fn let_go_of_one(&mut self) -> bool {
        let mut models = self.borrow();
        let Some(kind) = models.release_oldest() else {
            return false;
        };
        println!(
            "device {} had no memory left for a step, so let go of {} and tried again",
            models.device,
            kind.name()
        );
        true
    }

    /// Runs a request that may be run again, letting go of the model used least and trying again
    /// each time the device runs out of memory, as a read does. A decode reads its decoder and then
    /// needs room to work in besides, which a DiT kept from the steps before it may be holding.
    pub fn with_room<T>(
        &mut self,
        mut work: impl FnMut(&mut Models) -> Result<T, Box<dyn Error>>,
    ) -> Result<T, Box<dyn Error>> {
        let mut released = Vec::new();
        loop {
            let mut models = locked(self.device);
            match work(&mut models) {
                Err(error) if out_of_memory(&*error) => {
                    if !make_room(models, &mut released) {
                        return Err(error);
                    }
                }
                result => return result,
            }
        }
    }

    pub(crate) fn local_dit(
        &mut self,
        options: &HashMap<&str, &str>,
        files: &crate::models::DitFiles,
    ) -> Result<(Dit, DitKey), Box<dyn Error>> {
        #[cfg(feature = "metal")]
        let (linear, attention) = crate::metal::step_precision(options)?;
        #[cfg(feature = "metal")]
        let veda = crate::metal::open_veda(options)?;
        #[cfg(feature = "cuda")]
        let attention = crate::models::cuda_attention_precision(options)?;
        let file = &files.base;
        let path = file.path().display();
        let (key, adapters) = dit_key(files, options)?;
        #[cfg(feature = "metal")]
        let key = DitKey {
            predictor: veda.as_ref().map(SafeTensors::local_identity),
            ..key
        };
        let mut models = self.borrow();
        // Adapters only ever add, so a kept DiT whose adapters begin this run's takes the rest.
        let (mut dit, applied) = match models.take_dit() {
            Some((kept, dit)) if key.builds_on(&kept) => (dit, kept.adapters.len()),
            other => {
                drop(other);
                let started = Instant::now();
                #[cfg(feature = "cuda")]
                let dit =
                    models.read_fitting(|| Dit::load(file, ""), || Dit::load_fitting(file, ""))?;
                #[cfg(feature = "metal")]
                let dit = {
                    let mut dit = models.read(|| Dit::load_fitting(file, ""))?;
                    if let Some(predictor) = &veda {
                        models.read(|| crate::metal::install_veda(&mut dit, predictor))?;
                    }
                    dit
                };
                println!("loaded {path} in {:.1} s", started.elapsed().as_secs_f64());
                (dit, 0)
            }
        };
        for (file, adapter) in &adapters[applied..] {
            let started = Instant::now();
            let adapter_path = file.path().display();
            let layers = crate::worker::add_adapter(&mut dit, file, adapter)?;
            println!(
                "added {adapter_path} to {layers} layers at strength {} in {:.1} s",
                adapter.strength,
                started.elapsed().as_secs_f64()
            );
        }
        #[cfg(feature = "metal")]
        {
            dit.set_linear_precision(linear)?;
            dit.set_attention_precision(attention)?;
        }
        #[cfg(feature = "cuda")]
        dit.set_attention_precision(attention);
        Ok((dit, key))
    }

    /// The models, for as long as the returned borrow lives, which is one request at a time on
    /// this device. That is also all the device can do at once, and it is why the tables are apart:
    /// one lock across the process would make a second device wait for the first.
    ///
    /// A session that panicked while holding the models left them loaded, and the next request may
    /// still use them: what that session was in the middle of is its own business and not theirs.
    pub fn borrow(&mut self) -> impl std::ops::DerefMut<Target = Models> + '_ {
        locked(self.device)
    }
}

/// The devices whose connection waits in `Models::copy_dit` for another device's table.
#[cfg(feature = "cuda")]
static COPYING: Mutex<Vec<usize>> = Mutex::new(Vec::new());

#[cfg(feature = "cuda")]
fn lock_copying() -> std::sync::MutexGuard<'static, Vec<usize>> {
    COPYING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// How long a device waits for another's table, which covers that device still reading the DiT
/// this one would copy.
#[cfg(feature = "cuda")]
const COPY_WAIT: Duration = Duration::from_secs(120);

/// The table of `device` once nobody holds it, or `None` when it is the table of a device that
/// waits for another in turn, or it stays held too long.
#[cfg(feature = "cuda")]
fn wait_for_table(device: usize) -> Option<std::sync::MutexGuard<'static, Models>> {
    let deadline = Instant::now() + COPY_WAIT;
    loop {
        match shared(device).try_lock() {
            Ok(models) => return Some(models),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => return Some(poisoned.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
        if lock_copying().contains(&device) || Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Told whenever a run puts back the DiT it was lent, one per device beside its table.
static RETURNED: [Condvar; DEVICES] = [const { Condvar::new() }; DEVICES];

/// How long a request that ran out of memory waits for a lent DiT. A run that panicked never puts
/// its DiT back, and one still computing may not for a long while, so the request fails instead.
const RETURN_TIMEOUT: Duration = Duration::from_secs(60);

/// The models of each device, made on the first ask. A device nothing has asked anything of has
/// no table at all, which is how the answers below tell the devices in use from the rest.
static MODELS: [OnceLock<Mutex<Models>>; DEVICES] = [const { OnceLock::new() }; DEVICES];

fn shared(device: usize) -> &'static Mutex<Models> {
    MODELS[device].get_or_init(|| {
        let models = Models {
            prompt_limit: prompt_limit(
                &std::env::var("MMH3_PROMPT_CACHE_ENTRIES").unwrap_or_default(),
            ),
            #[cfg(feature = "metal")]
            stream_text: std::env::var_os("MMH3_STREAM_TEXT_ENCODER").is_some_and(|v| v == "1"),
            ..Models::new(device)
        };
        Mutex::new(models)
    })
}

fn locked(device: usize) -> std::sync::MutexGuard<'static, Models> {
    shared(device)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Makes room for work that ran out of memory to try again in, and says whether it did. It lets go
/// of the model used least, but none of the `released` ones again: the work read that one back
/// itself, so letting go of it once more would only make the next attempt read it again. With
/// nothing left to let go of, it waits for a DiT a run still has.
///
/// NOTE: a run puts its DiT back only after the leader has closed its session, which it does
/// without waiting for the worker, so the next request of the same leader may find the DiT still
/// out. The wait lets go of the table, which the run needs to put it back.
fn make_room(mut models: std::sync::MutexGuard<'static, Models>, released: &mut Vec<Kind>) -> bool {
    if let Some(kind) = models.release_oldest_except(released) {
        println!(
            "device {} had no memory left, so let go of {} and tried again",
            models.device,
            kind.name()
        );
        released.push(kind);
        return true;
    }
    if models.lent == 0 {
        return false;
    }
    let device = models.device;
    println!("device {device} had no memory left, so waited for a run to put its DiT back");
    let lent = models.lent;
    let (_models, waited) = RETURNED[device]
        .wait_timeout_while(models, RETURN_TIMEOUT, |models| models.lent >= lent)
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    !waited.timed_out()
}

/// Runs work of this process's own on the device this thread computes on, letting go of the model
/// used least there and trying again each time the device runs out of memory. A leader that lends
/// its card to a worker in the same process shares it with the models that worker keeps, and this
/// is how what the leader does after the steps finds room beside them.
///
/// NOTE: the table is locked only to let go, never while the work runs. The work may wait on that
/// same worker, which takes the table for everything it does.
pub fn with_room<T>(
    mut work: impl FnMut() -> Result<T, Box<dyn Error>>,
) -> Result<T, Box<dyn Error>> {
    let device = current_device();
    let mut released = Vec::new();
    loop {
        match work() {
            Err(error) if out_of_memory(&*error) => {
                if !make_room(locked(device), &mut released) {
                    return Err(error);
                }
            }
            result => return result,
        }
    }
}

/// The device this thread computes on, which is the table a connection takes its models from.
pub fn current_device() -> usize {
    #[cfg(feature = "cuda")]
    return mmh3_cuda::current_device().unwrap_or(0);
    #[cfg(feature = "metal")]
    return 0;
}

/// The cards this machine has that this process can compute on, which a Mac has one of.
pub fn device_count() -> usize {
    #[cfg(feature = "cuda")]
    return mmh3_cuda::device_count().unwrap_or(1).clamp(1, DEVICES);
    #[cfg(feature = "metal")]
    return 1;
}

/// The cards a process computes on, from `--devices`: every card when it is not given, and the
/// cards it names otherwise, where a card named twice holds two ranks. That is no faster than one
/// rank, and it is how the ranks of one process are checked on a machine with a single card.
pub fn cards(options: &HashMap<&str, &str>) -> Result<Vec<usize>, Box<dyn Error>> {
    let count = device_count();
    let Some(text) = options.get("devices") else {
        return Ok((0..count).collect());
    };
    text.split(',')
        .map(|card| {
            let card: usize = card
                .trim()
                .parse()
                .map_err(|_| format!("--devices takes a card or a list of cards, not {text}"))?;
            if card >= count {
                return Err(format!("--devices names card {card} of the {count} there are").into());
            }
            Ok(card)
        })
        .collect()
}

/// Computes on `device` from this thread on, so everything it allocates, launches and reads goes
/// there, and the models it reads go into that device's table.
///
/// NOTE: the current device belongs to the host thread, so this binds the thread that calls it and
/// nothing else. A worker binds the thread of each connection rather than the process.
pub fn bind_device(device: usize) -> Result<(), Box<dyn Error>> {
    #[cfg(feature = "cuda")]
    {
        mmh3_cuda::set_device(device)?;
        Ok(())
    }
    #[cfg(feature = "metal")]
    {
        match device {
            0 => Ok(()),
            device => Err(format!("this backend has one device, not device {device}").into()),
        }
    }
}

/// What this machine is holding on to, for a caller that only means to say so and must not wait.
/// None means a request has the models, which is itself an answer: the machine is busy.
///
/// NOTE: a machine computing on more than one device answers for all of them at once, since what a
/// request would find here is what any of them is holding. One busy device makes the machine busy,
/// which is the answer a caller can do something with.
pub fn kept() -> Option<Vec<&'static str>> {
    let mut names: Vec<&'static str> = Vec::new();
    for models in MODELS.iter().filter_map(OnceLock::get) {
        for name in models.try_lock().ok()?.kept() {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    Some(names)
}

pub(crate) fn release_idle(idle: Duration) {
    for table in MODELS.iter().filter_map(OnceLock::get) {
        let mut models = table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match models.release_if_idle(idle) {
            0 => {}
            released => println!(
                "device {} let go of {} after {} s with nothing to do",
                models.device,
                counted(released),
                idle.as_secs()
            ),
        }
    }
}

/// Lets go of every model after `idle` without a request, so that a machine nothing is asking
/// anything of is a machine with its memory back.
pub fn release_when_idle(idle: Duration) {
    // Looking oftener than this would wake a machine that is doing nothing, and seldomer would
    // hold the memory well past the quiet that was asked for.
    let interval = (idle / 4).clamp(Duration::from_secs(1), Duration::from_secs(60));
    let watch = move || {
        loop {
            std::thread::sleep(interval);
            release_idle(idle);
        }
    };
    if let Err(error) = std::thread::Builder::new()
        .name("idle".to_owned())
        .spawn(watch)
    {
        eprintln!("warning: nothing will watch for idle memory: {error}");
    }
}

#[cfg(all(test, feature = "metal"))]
mod prefix_tests;

#[cfg(test)]
mod tests {
    #[cfg(feature = "metal")]
    #[test]
    fn a_failed_reader_does_not_keep_a_stale_model_or_erase_a_newer_one() {
        use super::{Dit, DitKey, Models, SafeTensors};
        use std::path::Path;

        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model.safetensors");
        let next = root.path().join("next.safetensors");
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dit_tiny.safetensors");
        std::fs::copy(&source, &path).unwrap();
        let file = SafeTensors::open(&path).unwrap();
        let key = DitKey {
            checkpoint: crate::worker::digest(&file),
            adapters: Vec::new(),
            predictor: None,
        };
        let mut models = Models::new(0);
        models.keep_dit(key.clone(), Dit::load_resident(&file, "weight.").unwrap());
        let loan = models.lend_dit().unwrap();
        std::fs::copy(&source, &next).unwrap();
        std::fs::rename(next, &path).unwrap();
        let fresh = SafeTensors::open(&path).unwrap();
        assert_eq!(crate::worker::digest(&fresh), key.checkpoint);
        assert_ne!(fresh.local_identity(), file.local_identity());
        let result = loan.1.prepare_worker(32, &mut || false);
        assert!(models.return_dit(loan, result.map_err(Into::into)).is_err());
        assert!(models.dit_key().is_none());
        assert_eq!(models.lent, 0);

        models.keep_dit(key.clone(), Dit::load_resident(&fresh, "weight.").unwrap());
        let another = models.lend_dit().unwrap();
        models.keep_dit(key.clone(), Dit::load_resident(&fresh, "weight.").unwrap());
        let ready = models.lend_dit().unwrap();
        ready.1.prepare_worker(32, &mut || false).unwrap();
        models.return_dit(ready, Ok(())).unwrap();
        assert!(
            models
                .return_dit(another, Err("session closed".into()))
                .is_err()
        );
        assert_eq!(models.dit_key(), Some(&key));
        assert_eq!(models.lent, 0);
    }

    #[test]
    fn local_adapters_track_replacements_and_scalar_changes() {
        use mmh3_core::safetensors::{SafeTensors, write_f32};
        use std::collections::HashMap;

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("test.safetensors");
        let other = temp.path().join("other.safetensors");
        let write = |file: &std::path::Path, value| {
            write_f32(file, &[("block.alpha", &[1], &[value])], &[]).unwrap();
        };
        let options = HashMap::from([
            ("dit", path.to_str().unwrap()),
            ("lora", path.to_str().unwrap()),
        ]);
        let open = || crate::models::DitFiles::open(&options, "dit", "").unwrap();
        let key = |files: &crate::models::DitFiles| {
            let (key, _) = super::dit_key(files, &options).unwrap();
            (crate::worker::digest(&files.base), key.adapters[0])
        };
        write(&path, 1.0);
        let selected = open();
        let first = key(&selected);
        let vae = SafeTensors::open(&path).unwrap();
        let planned = super::picture_decoder_key(&vae);
        assert_eq!(first, key(&open()));
        write(&other, 2.0);
        std::fs::rename(&other, &path).unwrap();
        assert_eq!(first, key(&selected));
        assert_eq!(planned, super::picture_decoder_key(&vae));
        assert_ne!(
            planned,
            super::picture_decoder_key(&SafeTensors::open(&path).unwrap())
        );
        let second = key(&open());
        assert_eq!(first.0, second.0);
        assert_ne!(first.1, second.1);
        let previous = std::fs::metadata(&path).unwrap().modified().unwrap();
        write(&path, 3.0);
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(previous + std::time::Duration::from_secs(1))
            .unwrap();
        assert_ne!(second.1, key(&open()).1);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn a_kept_predictor_must_still_name_the_same_file_version() {
        use super::DitKey;
        use mmh3_core::safetensors::write_f32;

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("predictor.safetensors");
        write_f32(&path, &[("x", &[1], &[1.0])], &[]).unwrap();
        let options = HashMap::from([
            ("attention", "veda"),
            ("veda-predictor", path.to_str().unwrap()),
        ]);
        let key = |args: &HashMap<&str, &str>| DitKey {
            checkpoint: 1,
            adapters: vec![(2, 1.0_f32.to_bits(), 0)],
            predictor: crate::metal::open_veda(args)
                .unwrap()
                .map(|p| p.local_identity()),
        };
        let kept = key(&options);
        let plain = key(&HashMap::new());
        assert!(key(&options).builds_on(&kept));
        assert!(!kept.builds_on(&plain));
        assert!(!plain.builds_on(&kept));
        let mut extended = kept.clone();
        extended.adapters.push((42, 1.0_f32.to_bits(), 0));
        assert!(extended.builds_on(&kept));
        assert!(!kept.builds_on(&extended));
        let next = temp.path().join("next.safetensors");
        write_f32(&next, &[("x", &[1], &[2.0])], &[]).unwrap();
        std::fs::rename(next, &path).unwrap();
        assert!(!extended.builds_on(&key(&options)));
        assert!(!key(&options).builds_on(&kept));
        std::fs::remove_file(&path).unwrap();
        assert!(crate::metal::open_veda(&options).is_err());
    }

    use super::{DEVICES, Table, cards, device_count, kept, shared};
    use std::collections::HashMap;

    #[test]
    fn extra_prompts_require_an_explicit_limit() {
        for value in ["", "0", "9", "01", " 2", "+4", "34", "-1", "true"] {
            assert_eq!(super::prompt_limit(value), 1);
        }
        for limit in 1..=8 {
            assert_eq!(super::prompt_limit(&limit.to_string()), limit);
        }
    }

    #[test]
    fn a_hit_keeps_the_prompt_and_its_modalities_ahead_of_the_next_eviction() {
        use super::{ContextKey, Modality, Models, Tensor};

        let mut models = Models::new(0);
        let first = ContextKey::text(1, vec![3]);
        let second = ContextKey::text(1, vec![2]);
        let third = ContextKey::text(2, vec![3]);
        let context = Tensor::new(vec![1, 1], vec![0.25]);
        models.keep_context(first.clone(), context.clone(), Vec::new());
        models.keep_context(second.clone(), context.clone(), Vec::new());
        assert!(models.context(&first).is_none());

        models.prompt_limit = 2;
        let picture = vec![Modality::Video];
        models.keep_context(first.clone(), context.clone(), picture.clone());
        assert!(models.context(&second).is_some());
        assert_eq!(models.context(&first), Some((context.clone(), picture)));
        models.keep_context(third.clone(), context.clone(), Vec::new());
        assert!(models.context(&second).is_none());
        models.keep_context(first.clone(), context.clone(), vec![Modality::Text]);
        assert!(models.context(&third).is_some());
        assert_eq!(
            models.context(&first),
            Some((context, vec![Modality::Text]))
        );
        models.release_if_idle(std::time::Duration::ZERO);
        assert!(models.context(&first).is_none());
        assert!(models.context(&third).is_none());
    }

    #[test]
    fn the_token_budget_counts_all_recent_prompts() {
        use super::{ContextKey, Models, Tensor};

        let mut models = Models {
            prompt_limit: 8,
            ..Models::new(0)
        };
        let key = |n| ContextKey::text(1, vec![1; n]);
        for n in [1, 2, 4093, 3] {
            models.keep_context(key(n), Tensor::new(vec![n, 1], vec![0.25; n]), Vec::new());
            if n == 4093 {
                assert_eq!(models.contexts.len(), 3);
            }
        }
        assert!(models.context(&key(1)).is_none());
        assert!(models.context(&key(2)).is_none());
        assert!(models.context(&key(4093)).is_some());
        assert!(models.context(&key(3)).is_some());
        let long = Tensor::new(vec![4097, 1], vec![0.25; 4097]);
        models.keep_context(key(4097), long.clone(), Vec::new());
        assert_eq!(models.contexts.len(), 1);
        assert_eq!(models.context(&key(4097)), Some((long, Vec::new())));
        models.keep_context(key(1), Tensor::new(vec![1, 1], vec![0.25]), Vec::new());
        assert!(models.context(&key(4097)).is_none());
    }

    #[test]
    fn a_picture_hit_needs_the_same_input_order_shape_pixels_and_presentation() {
        use super::{ContextKey, ContextPicture, Modality, Models, Tensor};
        use crate::pictures::digest;
        use mmh3_core::picture::Picture;

        let first = Picture {
            width: 1,
            height: 2,
            pixels: vec![8, 4, 2, 5, 3, 1],
        };
        let mut other = first.clone();
        other.pixels[3] += 1;
        let mut wide = first.clone();
        (wide.width, wide.height) = (2, 1);
        let (a, b, c) = (digest(&first), digest(&other), digest(&wide));
        let key = ContextKey {
            references: vec![ContextPicture::Video(a), ContextPicture::Video(b)],
            ..ContextKey::text(17, vec![1, 2])
        };
        let mut models = Models::new(0);
        let context = Tensor::new(vec![2, 1], vec![0.5, 0.25]);
        let modalities = vec![Modality::Video, Modality::Text];
        models.keep_context(key.clone(), context.clone(), modalities.clone());
        for references in [
            vec![ContextPicture::Video(b), ContextPicture::Video(a)],
            vec![ContextPicture::Video(c), ContextPicture::Video(b)],
            vec![ContextPicture::Video(b), ContextPicture::Video(b)],
            vec![
                ContextPicture::Edit {
                    encoded: a,
                    vision: a,
                },
                ContextPicture::Video(b),
            ],
        ] {
            let other = ContextKey {
                references,
                ..key.clone()
            };
            assert!(models.context(&other).is_none());
        }
        assert_eq!(models.context(&key), Some((context, modalities)));
    }

    #[test]
    fn idle_release_waits_for_the_last_loan_and_clears_both_caches() {
        use std::time::Duration;
        let mut models = super::Models::new(0);
        let key = super::ContextKey::text(17, vec![4]);
        models.keep_context(
            key.clone(),
            super::Tensor::new(vec![1, 1], vec![0.25]),
            Vec::new(),
        );
        models.pictures = Some(super::Pictures {
            encoder: 17,
            pixels: vec![4],
            posteriors: Vec::new().into(),
        });
        models.lent = 1;
        models.release_if_idle(Duration::ZERO);
        assert!(models.context(&key).is_some());
        assert!(models.pictures.is_some());
        models.lent = 0;
        models.release_if_idle(Duration::MAX);
        assert!(models.context(&key).is_some());
        models.release_if_idle(Duration::ZERO);
        assert!(models.context(&key).is_none());
        assert!(models.pictures.is_none());
        assert!(models.idle_for().is_none());
    }

    #[cfg(feature = "metal")]
    #[test]
    fn a_prompt_miss_rejects_a_replaced_encoder_before_loading() {
        use super::{ContextKey, Models, SafeTensors};
        use mmh3_core::safetensors::write_f32;

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("encoder.safetensors");
        let next = temp.path().join("next.safetensors");
        write_f32(&path, &[("alpha", &[1], &[1.0])], &[]).unwrap();
        let id = SafeTensors::open(&path).unwrap().local_identity();
        let key = ContextKey::text(id, vec![4, 2, 7, 1]);
        write_f32(&next, &[("alpha", &[1], &[2.0])], &[]).unwrap();
        std::fs::rename(next, &path).unwrap();
        for stream_text in [false, true] {
            let mut models = Models {
                stream_text,
                ..Models::new(0)
            };
            let error = models.encode_text(&path, &key).unwrap_err();
            assert!(error.to_string().contains("checkpoint changed"), "{error}");
            assert!(models.context(&key).is_none());
            assert!(models.kept().is_empty());
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "reads the text encoder twice, run with --ignored when the checkpoint is installed"]
    fn streaming_keeps_the_same_prompt_but_releases_the_encoder() {
        use super::{ContextKey, Models};
        use std::path::Path;

        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
        let path = models.join(crate::models::TEXT_ENCODER_FILE);
        if !path.exists() {
            eprintln!("no checkpoint at {}, skipping", path.display());
            return;
        }
        let id = super::SafeTensors::open(&path).unwrap().local_identity();
        let key = ContextKey::text(id, vec![4, 2, 7, 1]);
        let expected = Models::new(0).encode_text(&path, &key).unwrap();
        let mut streamed = Models {
            stream_text: true,
            ..Models::new(0)
        };
        let actual = streamed.encode_text(&path, &key).unwrap();
        assert!(actual == expected);
        assert!(streamed.kept().is_empty());

        let missing = Path::new("");
        assert!(streamed.encode_text(missing, &key).unwrap() == expected);
        let mut other = key.clone();
        other.ids.reverse();
        assert!(streamed.encode_text(missing, &other).is_err());
        assert!(streamed.encode_text(missing, &key).unwrap() == expected);
        streamed.release_if_idle(std::time::Duration::ZERO);
        assert!(streamed.encode_text(missing, &key).is_err());
    }

    #[test]
    fn an_encoded_prompt_expires_even_when_no_model_is_kept() {
        let mut models = super::Models::new(0);
        let key = super::ContextKey::text(17, vec![4, 2]);
        let context = super::Tensor::new(vec![2, 1], vec![0.5, 0.25]);
        models.keep_context(key.clone(), context.clone(), Vec::new());
        assert!(models.idle_for().is_some());
        assert_eq!(models.context(&key).unwrap().0, context);
        let mut different = key.clone();
        different.references.push(super::ContextPicture::Video(0));
        assert!(models.context(&different).is_none());
        #[cfg(feature = "metal")]
        {
            use mmh3_metal::AttentionPrecision::{Fp16, Fp32};
            let mut other = key.clone();
            other.attention = if key.attention == Fp16 { Fp32 } else { Fp16 };
            assert!(models.context(&other).is_none());
        }
        assert_eq!(models.release_all(), 0);
        assert!(models.context(&key).is_none());
        assert!(models.idle_for().is_none());
    }

    /// Two devices take their turns apart, which is the whole point of a table apiece: one holding
    /// its models while it computes leaves the other free to compute too. The machine is busy
    /// while any of them is, since that is the answer a caller can act on.
    #[test]
    fn a_device_holding_its_models_leaves_another_free() {
        // A build with one device, such as Metal's, has no other to leave free.
        if DEVICES < 2 {
            return;
        }
        let mut first = Table::new(0);
        let held = first.borrow();
        assert!(shared(1).try_lock().is_ok());
        assert!(kept().is_none());
        drop(held);
        assert_eq!(kept(), Some(Vec::new()));
    }

    /// A number names a card rather than a count, so the last card can compute alone.
    #[test]
    fn devices_names_cards() {
        let count = device_count();
        let last = (count - 1).to_string();
        let named = |text: &str| cards(&HashMap::from([("devices", text)]));
        assert_eq!(
            cards(&HashMap::new()).unwrap(),
            (0..count).collect::<Vec<_>>()
        );
        assert_eq!(named(&last).unwrap(), vec![count - 1]);
        assert_eq!(named("0,0").unwrap(), vec![0, 0]);
        assert!(named(&count.to_string()).is_err());
        assert!(named("").is_err());
    }
}
