use mmh3_core::{
    dit::{
        layout::{KeyframeShape, PackedLayout, ReferenceShape},
        sparse::SparseSinks,
        timestep::{Modality, StepTimesteps},
        vsa::VsaPlan,
    },
    generation, tensor,
};

fn digest(values: impl IntoIterator<Item = u64>) -> u64 {
    values.into_iter().fold(0xcbf29ce484222325, |h, v| {
        (h ^ v).wrapping_mul(1099511628211)
    })
}

fn ints(v: &[usize]) -> u64 {
    digest(v.iter().map(|&n| n as u64))
}

fn floats(v: &[f32]) -> u64 {
    digest(v.iter().map(|x| x.to_bits() as u64))
}

fn fixture(layout: PackedLayout, sigma: f32, shift_video: f32, shift_audio: f32) {
    let steps = StepTimesteps::for_layout(&layout, sigma, shift_video, shift_audio);
    let time_ids: Vec<_> = layout
        .segments
        .iter()
        .flat_map(|segment| std::iter::repeat_n(steps.index_of(segment.kind), segment.len()))
        .collect();
    let angles = layout.rope_angles(&[1., 0.731, 0.01, 0.000123]);
    let plan = VsaPlan::for_layout(&layout);
    let mut cube = angles.clone();
    cube[plan.video_start * 12..]
        .copy_from_slice(&plan.reorder_video(&angles[plan.video_start * 12..], 12));
    let sinks = SparseSinks::for_layout(&layout);
    let table = tensor::Tensor {
        shape: vec![4, 2],
        data: vec![-1.0, 2., 0.35, 1.1, 9., -0.3, 4., -3.],
    };
    let parts = [
        digest(layout.positions.iter().flatten().map(|x| x.to_bits())),
        floats(&angles),
        floats(&cube),
        floats(&steps.values),
        floats(&steps.time_embedding(&table)),
        ints(&time_ids),
        ints(&layout.modulation_rows(&steps)),
        ints(&plan.tile_starts),
        ints(&plan.tile_lengths),
        ints(&plan.video_order),
        ints(&plan.sequence_order(layout.len())),
        ints(&[
            layout.len(),
            plan.video_start,
            plan.prefix_tiles,
            plan.kept_video_tiles(0.9),
            sinks.key_blocks.0,
            sinks.key_blocks.1,
            sinks.query_blocks.0,
            sinks.query_blocks.1,
            steps.video,
            steps.audio,
        ]),
    ];
    println!(
        "{} {:?} {:?} {:?} {:?}",
        layout.len(),
        sinks,
        steps,
        plan.tiles(),
        plan.kept_video_tiles(0.9)
    );
    for chunk in parts.chunks(3) {
        for n in chunk {
            print!("0x{n:016x}, ")
        }
        println!()
    }
}

fn main() {
    let shape = generation::GenerationShape::new(640, 384, 73).unwrap();
    println!("{shape:?}");
    fixture(
        PackedLayout::text_to_video(
            47,
            shape.latent_frames,
            shape.height / 16,
            shape.width / 16,
            shape.audio_frames,
        ),
        0.7,
        12.,
        3.,
    );
    fixture(PackedLayout::text_to_video(66, 1, 128, 128, 0), 1., 1., 1.);
    let mut layout = PackedLayout::new(
        3,
        5,
        10,
        14,
        33,
        &[
            KeyframeShape {
                frame_index: 0,
                latent_frames: 1,
                audio_frames: 2,
            },
            KeyframeShape {
                frame_index: 72,
                latent_frames: 1,
                audio_frames: 0,
            },
            KeyframeShape {
                frame_index: 7,
                latent_frames: 0,
                audio_frames: 3,
            },
        ],
        &[
            ReferenceShape::Picture {
                latent_height: 4,
                latent_width: 6,
            },
            ReferenceShape::Video {
                latent_frames: 6,
                latent_height: 6,
                latent_width: 4,
                audio_frames: 5,
            },
            ReferenceShape::Audio { audio_frames: 7 },
            ReferenceShape::Video {
                latent_frames: 1,
                latent_height: 2,
                latent_width: 4,
                audio_frames: 10,
            },
        ],
    );
    layout.text_modalities = vec![Modality::Text, Modality::Video, Modality::Text];
    println!("{:?}", layout.segments);
    fixture(layout, 0.7, 3., 12.);
    fixture(PackedLayout::text_to_video(64, 1, 2, 2, 0), 0., 12., 3.);
    fixture(
        PackedLayout::new(
            0,
            1,
            2,
            4,
            0,
            &[],
            &[ReferenceShape::Audio { audio_frames: 1 }],
        ),
        0.0005,
        12.,
        3.,
    );
}
