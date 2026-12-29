use mmh3_core::{
    dit::{config::DitConfig, inputs::DitInputs, sparse::SparseAttention},
    shard::{Shard, VelocityRows, assemble_velocity, regions},
    tensor::Tensor,
};

fn digest(values: &[f32]) -> u64 {
    values.iter().fold(0xcbf29ce484222325, |h, x| {
        (h ^ u64::from(x.to_bits())).wrapping_mul(1099511628211)
    })
}

fn main() {
    for s in [
        Shard::even(1, 3, 401, 56, 64),
        Shard::weighted(1, &[4., 4., 1.], &[1., 5., 3.], 401, 56, 64),
        Shard::weighted(1, &[0., 0., -1.], &[9., 0., 0.], 401, 56, 64),
    ] {
        println!("{s:?} {:?}", regions(&s, 401, 5376, true));
    }
    let config = DitConfig {
        hidden: 5376, heads: 56, head_dim: 128, ffn: 14336, layers: 50,
        refiner_layers: 0, text_dim: 1, video_channels: 2, audio_channels: 3,
        step_sigmas: vec![], adaln_rank: 1, adaln_grid: 1, rope_frequencies: 1, norm_eps: 1e-6,
    };
    let tensor = |shape| Tensor { shape, data: vec![] };
    let inputs = DitInputs {
        video: tensor(vec![2, 3, 6, 10]),
        audio: tensor(vec![3, 2, 3]),
        context: tensor(vec![2, 1]),
        context_modalities: vec![], keyframes: vec![], references: vec![],
        sigma: 1., shift_video: 1., shift_audio: 1.,
    };
    let values = |a, b| (a..b).map(|i| i as f32 - 7.).collect();
    let parts = [
        VelocityRows { rows: 11..53, video: values(24, 360), audio: vec![] },
        VelocityRows { rows: 0..4, video: vec![], audio: values(0, 6) },
        VelocityRows { rows: 4..11, video: values(0, 24), audio: values(6, 18) },
    ];
    for sparse in [None, Some(SparseAttention::vsa(0.9))] {
        let result = assemble_velocity(&config, &inputs, sparse.as_ref(), &parts).unwrap();
        println!("{} {}", digest(&result.video), digest(&result.audio));
    }
}
