use mmh3_core::dit::{inputs::DitInputs, latent::patchify_video, sampler::Schedule};
use mmh3_core::{
    generation::{GenerationShape, VIDEO_LATENT_CHANNELS},
    tensor::Tensor,
};
use mmh3_core::{random::NormalSampler, safetensors::SafeTensors};
use mmh3_metal::{AttentionPrecision, Device, LinearPrecision, dit::MetalDit, ops::Array};
use std::path::Path;
use std::{cell::RefCell, hint::black_box, time::Instant};

unsafe extern "C" {
    fn h3_pack(
        input: *const f32,
        n: usize,
        dest: *mut f32,
        m: usize,
        frames: u64,
        h: u64,
        w: u64,
        lanes: u64,
    ) -> u32;
    fn h3_pool_width() -> u64;
    fn h3_submit(n: u64) -> u32;
    fn blood_last_trap_code() -> i32;
}

fn blood_result(result: u32) {
    // A trap can return zero. Read the trap record on the calling thread before any other call.
    assert_eq!(unsafe { blood_last_trap_code() }, 0);
    assert_eq!(result, 0);
}

fn rust_pack(input: &Tensor, output: &mut [f32], lanes: usize, pooled: bool) {
    let [channels, frames, height, width] = <[usize; 4]>::try_from(input.shape.as_slice()).unwrap();
    let features = 4 * channels;
    let patches = output.len() / features;
    let run = |start: usize, rows: &mut [f32]| {
        for (idx, row) in rows.chunks_exact_mut(features).enumerate() {
            let patch = start + idx;
            let column = patch % (width / 2);
            let y = patch / (width / 2);
            let base = ((y / (height / 2)) * height + 2 * (y % (height / 2))) * width + 2 * column;
            for (c, dst) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let i = base + c * frames * height * width;
                dst[..2].copy_from_slice(&input.data[i..i + 2]);
                dst[2..].copy_from_slice(&input.data[i + width..i + width + 2]);
            }
        }
    };
    if lanes == 1 {
        run(0, output);
    } else {
        let size = patches.div_ceil(lanes);
        if pooled {
            use rayon::prelude::*;
            output
                .par_chunks_mut(size * features)
                .enumerate()
                .for_each(|(i, rows)| run(i * size, rows));
            return;
        }
        std::thread::scope(|scope| {
            for (i, chunk) in output.chunks_mut(size * features).enumerate() {
                let run = &run;
                scope.spawn(move || run(i * size, chunk));
            }
        });
    }
}

fn packing(label: &str, shape: Vec<usize>) {
    let data = (0..shape.iter().product::<usize>())
        .map(|i| i as f32 * 0.25)
        .collect();
    let input = Tensor::new(shape, data);
    let reference = patchify_video(&input);
    let mut output = vec![f32::NAN; reference.len()];
    for sample in 0..=32 {
        let mut lanes = [1, 2, 4, 8, 12, 16, 18, 32];
        lanes.rotate_left(sample % 8);
        let start = Instant::now();
        let check = black_box(patchify_video(&input));
        let dt = start.elapsed();
        assert_eq!(reference, check);
        println!("{label},core,1,{sample},{}", dt.as_nanos());
        for lanes in lanes {
            let mut hosts = ["blood-pool", "rust-pool", "rust-scope"];
            hosts.rotate_left(sample % 3);
            for name in hosts {
                output.fill(f32::NAN);
                let start = Instant::now();
                if name == "blood-pool" {
                    let s = &input.shape;
                    // The two fully initialised slices are disjoint and live through the joined call.
                    blood_result(unsafe {
                        h3_pack(
                            input.data.as_ptr(),
                            input.data.len(),
                            output.as_mut_ptr(),
                            output.len(),
                            s[1] as u64,
                            s[2] as u64,
                            s[3] as u64,
                            lanes as u64,
                        )
                    });
                } else {
                    rust_pack(&input, &mut output, lanes, name == "rust-pool");
                }
                let dt = start.elapsed();
                assert_eq!(reference, output);
                println!("{label},{name},{lanes},{sample},{}", dt.as_nanos());
            }
        }
    }
}

struct Attention {
    q: Array,
    k: Array,
    v: Array,
    heads: usize,
    output: Option<Array>,
}

struct Step {
    model: MetalDit,
    input: DitInputs,
    output: Option<mmh3_metal::dit::DitOutput>,
}

enum Job {
    Attention(Attention),
    Step(Box<Step>),
}

impl Job {
    fn submit(&mut self) -> mmh3_metal::Result<()> {
        match self {
            Self::Attention(job) => {
                job.output = Some(job.q.attention_at(
                    &job.k,
                    &job.v,
                    job.heads,
                    job.heads,
                    false,
                    AttentionPrecision::Fp16,
                )?);
            }
            Self::Step(job) => {
                job.output = Some(job.model.forward(&job.input, &[], None)?);
            }
        }
        Ok(())
    }

    fn values(&mut self) -> Vec<f32> {
        match self {
            Self::Attention(job) => job.output.take().unwrap().to_f32().unwrap(),
            Self::Step(job) => {
                let output = job.output.take().unwrap();
                let mut values = output.video;
                values.extend(output.audio);
                values
            }
        }
    }
}

thread_local! {
    static JOB: RefCell<Option<Job>> = const { RefCell::new(None) };
}

#[unsafe(no_mangle)]
extern "C" fn h3_metal_step() -> u32 {
    JOB.with_borrow_mut(|job| {
        let Some(job) = job else { return 1 };
        match job.submit() {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e}");
                2
            }
        }
    })
}

fn attention(device: &Device, rows: usize) {
    let heads = 56;
    let width = heads * 128;
    let fill = |salt| {
        let input: Vec<_> = (0..rows * width)
            .map(|i| (((i * 37 + salt) % 257) as f32 - 128.) / 128.)
            .collect();
        Array::from_f32(device, rows, width, &input).unwrap()
    };
    let job = Job::Attention(Attention {
        q: fill(3),
        k: fill(7),
        v: fill(13),
        heads,
        output: None,
    });
    compare(
        device,
        job,
        &format!("attention-{rows}"),
        rows * width,
        7,
        8,
    );
}

fn step(model_path: &Path, context_path: &Path, dwd: Option<&Path>) {
    let weights = SafeTensors::open(model_path).unwrap();
    let file = SafeTensors::open(context_path).unwrap();
    let context = Tensor::load(&file, file.get("context").unwrap()).unwrap();
    let mut model = MetalDit::load_fitting(&weights, "").unwrap();
    model
        .set_attention_precision(AttentionPrecision::Fp16)
        .unwrap();
    model.set_linear_precision(LinearPrecision::Int8).unwrap();
    let (label, video, audio, sigmas, shift_video, shift_audio) = if let Some(patch) = dwd {
        assert!(model.config().has_audio());
        model
            .add_lora(&SafeTensors::open(patch).unwrap(), 1.0)
            .unwrap();
        let shape = GenerationShape::new(640, 384, 73).unwrap();
        let schedule = Schedule::pi_h3(2, 12.0, 3.0).unwrap();
        (
            "video-step",
            shape.video_latent_shape(),
            shape.audio_latent_shape(),
            schedule.video,
            12.0,
            3.0,
        )
    } else {
        assert!(!model.config().has_audio() && !model.config().step_sigmas.is_empty());
        let sigmas = model
            .config()
            .step_sigmas
            .iter()
            .map(|&v| 1.0 - (1.0 - v))
            .chain([0.0])
            .collect();
        (
            "image-step",
            vec![model.config().video_channels, 1, 128, 128],
            vec![0, 2, 0],
            sigmas,
            1.0,
            1.0,
        )
    };
    model.set_sample_sigmas(&sigmas);
    let mut noise = NormalSampler::new(1);
    let mut input = |shape: Vec<usize>| {
        let values = noise.samples(shape.iter().product());
        Tensor::new(shape, values)
    };
    let input = DitInputs {
        video: input(video),
        audio: input(audio),
        context,
        context_modalities: Vec::new(),
        keyframes: Vec::new(),
        references: Vec::new(),
        sigma: sigmas[0],
        shift_video,
        shift_audio,
    };
    let device = model.device().clone();
    let size = input.video.data.len() + input.audio.data.len();
    let job = Job::Step(Box::new(Step {
        model,
        input,
        output: None,
    }));
    compare(&device, job, label, size, 1, 6);
}

fn compare(device: &Device, job: Job, label: &str, size: usize, calls: u64, samples: usize) {
    JOB.set(Some(job));
    let mut reference = None;
    for sample in 0..=samples {
        for blood in [sample % 2 == 0, sample % 2 != 0] {
            device.synchronize().unwrap();
            let start = Instant::now();
            let name = if blood {
                // The callback only reaches this thread's initialised JOB.
                blood_result(unsafe { h3_submit(calls) });
                "blood"
            } else {
                for _ in 0..calls {
                    assert_eq!(h3_metal_step(), 0);
                }
                "rust"
            };
            device.synchronize().unwrap();
            let ns = start.elapsed().as_nanos() / u128::from(calls);
            let out = JOB.with_borrow_mut(|j| j.as_mut().unwrap().values());
            assert_eq!(out.len(), size);
            if let Some(expected) = &reference {
                assert!(expected == &out, "{label} results differ");
            } else {
                assert!(out.iter().all(|x| x.is_finite()));
                reference = Some(out);
            }
            println!("{label},{name},1,{sample},{ns}");
        }
    }
    JOB.set(None);
}

fn main() {
    println!("workload,host,lanes,sample,ns");
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".to_owned());
    if matches!(mode.as_str(), "image-step" | "video-step") {
        let mut paths = std::env::args_os().skip(2);
        let weights = paths.next().expect("provide the DiT path");
        let context = paths.next().expect("provide a saved prompt context");
        let dwd =
            (mode == "video-step").then(|| paths.next().expect("video-step needs the DWD path"));
        assert!(paths.next().is_none(), "unexpected arguments");
        step(
            Path::new(&weights),
            Path::new(&context),
            dwd.as_deref().map(Path::new),
        );
        return;
    }
    assert!(matches!(mode.as_str(), "all" | "cpu" | "gpu"));
    if mode != "gpu" {
        let threads = unsafe { h3_pool_width() };
        blood_result(0);
        assert!(threads > 0);
        eprintln!("Pool width {threads} threads");
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads as usize)
            .build_global()
            .unwrap();
        packing("image", vec![VIDEO_LATENT_CHANNELS, 1, 128, 128]);
        packing(
            "video",
            GenerationShape::new(640, 384, 73)
                .unwrap()
                .video_latent_shape(),
        );
    }
    if mode != "cpu" {
        let device = Device::shared().unwrap();
        assert!(device.supports_tensor_ops());
        let layout = mmh3_core::dit::layout::PackedLayout::text_to_video;
        let shape = GenerationShape::new(640, 384, 73).unwrap();
        let dims = shape.video_latent_shape();
        let video_rows = layout(47, dims[1], dims[2], dims[3], shape.audio_frames).len();
        let image_rows = layout(66, 1, 128, 128, 0).len();
        for rows in [image_rows, video_rows] {
            attention(&device, rows);
        }
    }
}
