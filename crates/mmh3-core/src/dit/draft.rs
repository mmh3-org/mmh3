//! A draft keeps every other video latent and the last one. Audio stays on its full grid.

use super::layout::{PackedLayout, SegmentKind, frame_duration};
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemporalDraft {
    full_frames: usize,
}

impl TemporalDraft {
    pub fn new(full_frames: usize) -> Option<Self> {
        (full_frames > 2).then_some(Self { full_frames })
    }

    pub fn frames(self) -> usize {
        self.full_frames / 2 + 1
    }

    /// Keep the rotary coordinates of the retained frames, including the end of an even grid.
    pub fn position(self, layout: &mut PackedLayout) -> Result<(), String> {
        if layout.latent_frames != self.frames() {
            return Err("the video does not match the temporal draft".into());
        }
        let segment = layout.segment(SegmentKind::Video);
        let mut time = layout.positions[segment.start][0];
        let mut previous = 0;
        for (i, plane) in layout.positions[segment.start..segment.end]
            .chunks_exact_mut(segment.len() / self.frames())
            .enumerate()
        {
            let frame = (2 * i).min(self.full_frames - 1);
            for index in previous..frame {
                time += frame_duration(index);
            }
            for position in plane {
                position[0] = time;
            }
            previous = frame;
        }
        Ok(())
    }

    /// Interpolate the missing clean latents in time before adding fresh noise.
    pub fn expand(self, video: &Tensor) -> Result<Tensor, String> {
        let [channels, frames, height, width] = video.shape[..] else {
            return Err("expected a video latent".into());
        };
        if frames != self.frames() || height == 0 || width == 0 {
            return Err("the video does not match the temporal draft".into());
        }
        let plane = height * width;
        let mut data = Vec::with_capacity(channels * self.full_frames * plane);
        for channel in video.data.chunks_exact(frames * plane) {
            for frame in 0..self.full_frames {
                let start = (frame / 2) * plane;
                if frame.is_multiple_of(2) {
                    data.extend_from_slice(&channel[start..start + plane]);
                } else if frame + 1 == self.full_frames {
                    data.extend_from_slice(&channel[start + plane..]);
                } else {
                    // The first latent in each group spans one pixel frame, the others four.
                    let left = frame_duration(frame - 1);
                    let weight = (left / (left + frame_duration(frame))) as f32;
                    let a = &channel[start..start + plane];
                    let b = &channel[start + plane..start + 2 * plane];
                    data.extend(a.iter().zip(b).map(|(&a, &b)| a + (b - a) * weight));
                }
            }
        }
        Ok(Tensor::new(
            vec![channels, self.full_frames, height, width],
            data,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retains_the_full_timeline_and_both_endpoints() {
        assert!(TemporalDraft::new(2).is_none());
        for frames in [7, 12, 22, 37] {
            let draft = TemporalDraft::new(frames).unwrap();
            let layout = |n| PackedLayout::text_to_video(3, n, 4, 6, 20);
            let full = layout(frames);
            let mut coarse = layout(draft.frames());
            draft.position(&mut coarse).unwrap();
            let start = full.segment(SegmentKind::Video).start;
            assert_eq!(full.positions[..start], coarse.positions[..start]);
            let mut retained = Vec::new();
            for frame in 0..frames {
                if frame % 2 == 0 || frame + 1 == frames {
                    let index = start + 6 * frame;
                    retained.extend_from_slice(&full.positions[index..index + 6]);
                }
            }
            assert_eq!(coarse.positions[start..], retained);
            let data = retained
                .as_chunks::<6>()
                .0
                .iter()
                .map(|p| p[0][0] as f32)
                .collect();
            let expanded = draft
                .expand(&Tensor::new(vec![1, draft.frames(), 1, 1], data))
                .unwrap();
            for (value, plane) in expanded
                .data
                .iter()
                .zip(full.positions[start..].as_chunks::<6>().0.iter())
            {
                assert!((*value - plane[0][0] as f32).abs() < 2e-5);
            }
            assert_eq!(expanded.shape, [1, frames, 1, 1]);
        }
    }

    #[test]
    fn interpolates_each_channel_and_pixel_separately() {
        let draft = TemporalDraft::new(4).unwrap();
        let video = Tensor::new(
            vec![2, 3, 1, 2],
            vec![0., 5., 5., 0., 8., 3., 10., 0., 15., 5., 8., 1.],
        );
        assert_eq!(
            draft.expand(&video).unwrap().data,
            [
                0., 5., 1., 4., 5., 0., 8., 3., 10., 0., 11., 1., 15., 5., 8., 1.
            ]
        );
        assert!(TemporalDraft::new(7).unwrap().expand(&video).is_err());
    }
}
