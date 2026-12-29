use image::{imageops, RgbImage};
use mmh3_core::{picture::Picture, tensor::Tensor, tokenizer::Tokenizer, vision::*};
fn hash(v: impl IntoIterator<Item = u64>) -> u64 {
    v.into_iter()
        .fold(0u64, |s, i| s.wrapping_mul(0x100000001b3) ^ i)
}
fn floats(v: &[f32]) -> u64 {
    hash(v.iter().map(|x| x.to_bits() as u64))
}
fn picture(w: usize, h: usize) -> Picture {
    Picture {
        width: w,
        height: h,
        pixels: (0..w * h * 3)
            .map(|i| ((i * 73 + i / 7 + i / 539) % 256) as u8)
            .collect(),
    }
}
fn prompt(p: VisionPrompt) {
    println!(
        "prompt {:x} {:?}",
        hash((0..p.ids.len()).flat_map(|i| {
            let [t, y, x] = p.positions[i];
            [
                p.ids[i] as u64,
                p.modalities[i] as u64,
                t as u64,
                y as u64,
                x as u64,
            ]
        })),
        p.picture_starts
    );
}
fn main() {
    for (w, h, a, b) in [
        (1500, 1100, 1408, 1024),
        (7, 5, 19, 3),
        (800, 600, 1376, 1024),
        (1344, 768, 640, 384),
        (32, 13, 32, 35),
    ] {
        let p = picture(w, h);
        let png = imageops::resize(
            &RgbImage::from_raw(w as u32, h as u32, p.pixels.clone()).unwrap(),
            a as u32,
            b as u32,
            imageops::FilterType::Lanczos3,
        );
        println!(
            "{w} {:x} {:x} {:x}",
            floats(&p.resize(a, b).to_tensor().data),
            floats(&p.fit(a, b, false).to_tensor().data),
            hash(png.as_raw().iter().copied().map(u64::from))
        );
    }
    let p = picture(1344, 768).to_tensor();
    let (g, v) = patchify_picture(&p);
    let hidden = 72;
    let table = Tensor::new(
        vec![2304, hidden],
        (0..2304 * hidden)
            .map(|i| ((i * 13 % 997) as f32 - 491.) / 123.)
            .collect(),
    );
    println!(
        "patch {:x} pos {:x} angles {:x}",
        floats(&v),
        floats(&position_embeddings(&table, g)),
        floats(&rotary_angles(g))
    );
    let p = picture(64, 32).to_tensor();
    let mut q = p.clone();
    q.data.reverse();
    println!("frames {:x}", floats(&patchify_frames(&[&p, &q]).1));
    let t = Tokenizer::h3();
    let small = VisionGrid::for_picture(32, 64);
    use PromptReference as R;
    prompt(vision_prompt(
        &t,
        "Rain.",
        &[
            R::Picture(g),
            R::Sound,
            R::Clip {
                grid: small,
                timestamps: vec![0.25, 1.25, 2.0, 3.75],
            },
            R::Sound,
            R::Picture(small),
        ],
    ));
    prompt(picture_prompt(&t, "Rain.", &[g, small], 3));
}
