//! Pure control-plane policy for zero-copy memory-mapped Metal weight buffers.
//!
//! All eligibility, alignment, and budget checks live here without touching Metal or FFI so they
//! can be exhaustively verified with deterministic unit tests.

use mmh3_core::safetensors::DType;
use mmh3_core::streaming::{Arrangement, Piece};
use std::collections::HashSet;
use std::ops::Range;

/// Minimum checkpoint size to wrap zero-copy in production. Below this threshold `pread` into a
/// `Region` takes under a millisecond and avoids pinning extra non-weight bytes in small fixtures.
pub(crate) const MIN_MAPPED_FILE_BYTES: usize = 16 << 20;

/// Largest span passed to one `F_RDADVISE`, whose Darwin count is a 32-bit `int`.
const MAX_ADVISE_BYTES: usize = 128 << 20;

/// Whether zero-copy memory-mapped Metal weight buffers are enabled.
///
/// Enabled by default; set `MMH3_METAL_MMAP=0` (or `false`) to force the `Region` + `UnitReader`
/// path for diagnostics or benchmarking.
pub(crate) fn mmap_enabled() -> bool {
    match std::env::var_os("MMH3_METAL_MMAP") {
        Some(value) => value != "0" && !value.eq_ignore_ascii_case("false"),
        None => true,
    }
}

/// Minimum byte alignment required on Apple Silicon Metal `setBuffer(offset:)` and `MPSMatrix`
/// bindings for a tensor of `dtype`.
///
/// Verified against `ops.metal`, `matmul.metal`, and `runtime.swift`:
/// - `I8` / 1-byte types are read via `int8_t` / `char` pointers and work at any byte offset.
/// - `BF16` / 2-byte integer types are read via `ushort` pointers and never enter `MPSMatrix`.
/// - `F16` may be passed directly to `MPSMatrix(buffer:offset:)`, so we require 4-byte alignment
///   alongside `F32` / 4-byte types (`convert_float` reads `float *`, which fails at `% 4 != 0`).
/// - 8-byte types require 8-byte alignment.
pub(crate) const fn required_alignment(dtype: DType) -> usize {
    match dtype {
        DType::Bool | DType::U8 | DType::I8 | DType::F8E4M3 | DType::F8E5M2 => 1,
        DType::U16 | DType::I16 | DType::BF16 => 2,
        DType::F16 | DType::U32 | DType::I32 | DType::F32 => 4,
        DType::U64 | DType::I64 | DType::F64 => 8,
    }
}

/// Whole-page byte length required by Metal `makeBuffer(bytesNoCopy:)` for a file of `file_len`
/// bytes. Returns `None` on empty files, invalid page sizes, or overflow.
pub(crate) const fn aligned_file_bytes(file_len: usize, page_size: usize) -> Option<usize> {
    if file_len == 0 || page_size == 0 {
        return None;
    }
    file_len.checked_next_multiple_of(page_size)
}

/// Metal wires a buffer's pages on first use. Stop at tensor boundaries so the first block
/// need not wait for the rest of a large checkpoint. The file supplies tensors in offset order.
pub(crate) fn buffer_ranges(
    tensors: impl Iterator<Item = Range<usize>>,
    aligned: usize,
    page: usize,
    target: usize,
    room: usize,
) -> (Vec<Range<usize>>, usize) {
    debug_assert!(target >= page);
    let mut ranges = Vec::new();
    let mut reserved = aligned;
    let mut start = 0;
    let mut through = 0;
    for tensor in tensors {
        if tensor.is_empty() {
            continue;
        }
        if through != 0 && tensor.start >= through && tensor.start - start >= target {
            let next = tensor.start / page * page;
            let end = tensor.start.next_multiple_of(page);
            // Two read-only views may share a boundary page. Charge it to both, or keep
            // the rest in a single buffer when the extra page would displace other weights.
            if end == aligned || end - next > room.saturating_sub(reserved) {
                break;
            }
            ranges.push(start..end);
            reserved += end - next;
            start = next;
        }
        through = through.max(tensor.end);
    }
    ranges.push(start..aligned);
    (ranges, reserved)
}

/// Returns `Some((file_offset, bytes))` when a unit tensor can be served directly as a zero-copy
/// slice of mapped file `file_index` (whose total length is `file_len`).
pub(crate) fn tensor_can_map(
    dtype: DType,
    arrangement: Arrangement,
    pieces: &[Piece],
    file_index: usize,
    file_len: usize,
) -> Option<(usize, usize)> {
    if arrangement != Arrangement::Contiguous {
        return None;
    }
    let [piece] = pieces else {
        return None;
    };
    if piece.file != file_index || piece.bytes == 0 {
        return None;
    }
    let offset = usize::try_from(piece.offset).ok()?;
    let end = offset.checked_add(piece.bytes)?;
    if end > file_len {
        return None;
    }
    let align = required_alignment(dtype);
    if !offset.is_multiple_of(align) {
        return None;
    }
    Some((offset, piece.bytes))
}

/// Index and range of the part covering `offset..offset + bytes`, if both lie within `file_len`
/// and in the same part.
pub(crate) fn containing_part<T>(
    parts: &[(Range<usize>, T)],
    file_len: usize,
    offset: usize,
    bytes: usize,
) -> Option<(usize, &Range<usize>)> {
    let end = offset.checked_add(bytes)?;
    if bytes == 0 || end > file_len {
        return None;
    }
    let index = parts.partition_point(|(range, _)| range.end < end);
    let (range, _) = parts.get(index)?;
    (offset >= range.start).then_some((index, range))
}

/// Clips a page-aligned mapped part to a `file_len`-byte file and records it in `advised` by
/// `(file index, part start)`, returning the range to advise on its first use in a pass.
pub(crate) fn claim_advice(
    advised: &mut HashSet<(usize, usize)>,
    file: usize,
    part: &Range<usize>,
    file_len: usize,
) -> Option<Range<usize>> {
    let end = part.end.min(file_len);
    if part.start >= end || !advised.insert((file, part.start)) {
        return None;
    }
    Some(part.start..end)
}

/// Splits an advice range into spans small enough for one `F_RDADVISE`.
pub(crate) fn advice_spans(range: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    let end = range.end;
    range
        .step_by(MAX_ADVISE_BYTES)
        .map(move |start| start..end.min(start.saturating_add(MAX_ADVISE_BYTES)))
}

/// Inputs to the pure whole-file zero-copy mapping policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MappingDecisionInput {
    pub enabled: bool,
    pub file_len: usize,
    pub min_file_bytes: usize,
    /// Eligible not-yet-loaded tensor bytes in this file that will be sliced zero-copy.
    pub mapped_tensor_bytes: usize,
    /// Bytes already held in or still required for `Region` allocations alongside this mapping.
    pub non_mapped_bytes: usize,
    pub max_buffer_length: usize,
    pub available_room: usize,
    pub page_size: usize,
}

/// Decides whether a checkpoint file should be wrapped via `makeBuffer(bytesNoCopy:)` and
/// sliced per tensor, rather than copied through `UnitReader` into `Region` buffers.
///
/// Enforces the combined memory rule:
/// `aligned_file_bytes + non_mapped_bytes <= available_room`
/// alongside `aligned_file_bytes <= max_buffer_length`, `file_len >= min_file_bytes`, and at
/// least 50% coverage by eligible not-yet-loaded tensors.
pub(crate) const fn should_map_file(input: MappingDecisionInput) -> bool {
    if !input.enabled || input.mapped_tensor_bytes == 0 || input.file_len < input.min_file_bytes {
        return false;
    }
    let Some(aligned) = aligned_file_bytes(input.file_len, input.page_size) else {
        return false;
    };
    if aligned > input.max_buffer_length {
        return false;
    }
    let Some(combined) = aligned.checked_add(input.non_mapped_bytes) else {
        return false;
    };
    if combined > input.available_room {
        return false;
    }
    input.mapped_tensor_bytes.saturating_mul(2) >= input.file_len
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: usize = 16 << 10;

    #[test]
    fn mapped_blocks_keep_overlapping_tensors_whole_and_charge_shared_pages() {
        let tensors = [12..49, 32..50, 48..48, 48..57, 57..70, 96..127];
        let plan = |room| buffer_ranges(tensors.iter().cloned(), 128, 16, 32, room);
        let (parts, reserved) = plan(144);
        assert_eq!(parts, [0..64, 48..96, 96..128]);
        assert_eq!(reserved, 144);
        let (tight, bytes) = plan(143);
        assert_eq!(bytes, 128);
        assert_eq!(tight.len(), 1);
        assert_eq!(tight[0], 0..128);
        for target in [16, 32, 48, 128, usize::MAX] {
            for room in [128, 143, 144, 160, usize::MAX] {
                let (parts, bytes) = buffer_ranges(tensors.iter().cloned(), 128, 16, target, room);
                assert_eq!(bytes, parts.iter().map(Range::len).sum::<usize>());
                assert!(bytes <= room);
                for part in &parts {
                    assert!(!part.is_empty() && part.end <= 128);
                    assert!(part.start.is_multiple_of(16) && part.end.is_multiple_of(16));
                }
                for t in &tensors {
                    assert!(parts.iter().any(|p| p.start <= t.start && t.end <= p.end));
                }
            }
        }
    }

    #[test]
    fn aligned_boundaries_cost_no_extra_pages() {
        let (parts, bytes) = buffer_ranges([1..32, 32..80, 80..96].into_iter(), 96, 16, 32, 96);
        assert_eq!(parts, [0..32, 32..80, 80..96]);
        assert_eq!(bytes, 96);
    }

    #[test]
    fn alignment_rules_match_metal_and_mps_requirements() {
        for dtype in [
            DType::Bool,
            DType::U8,
            DType::I8,
            DType::F8E4M3,
            DType::F8E5M2,
        ] {
            assert_eq!(required_alignment(dtype), 1, "{dtype}");
        }
        for dtype in [DType::U16, DType::I16, DType::BF16] {
            assert_eq!(required_alignment(dtype), 2, "{dtype}");
        }
        for dtype in [DType::F16, DType::U32, DType::I32, DType::F32] {
            assert_eq!(required_alignment(dtype), 4, "{dtype}");
        }
        for dtype in [DType::U64, DType::I64, DType::F64] {
            assert_eq!(required_alignment(dtype), 8, "{dtype}");
        }
    }

    #[test]
    fn tensor_can_map_checks_alignment_bounds_arrangement_and_single_piece() {
        let piece = |file, offset, bytes| Piece {
            file,
            offset,
            bytes,
        };

        for offset in 0..8 {
            assert_eq!(
                tensor_can_map(
                    DType::I8,
                    Arrangement::Contiguous,
                    &[piece(0, offset, 32)],
                    0,
                    128
                ),
                Some((offset as usize, 32))
            );
        }

        assert_eq!(
            tensor_can_map(
                DType::BF16,
                Arrangement::Contiguous,
                &[piece(0, 2, 16)],
                0,
                64
            ),
            Some((2, 16))
        );
        assert_eq!(
            tensor_can_map(
                DType::BF16,
                Arrangement::Contiguous,
                &[piece(0, 3, 16)],
                0,
                64
            ),
            None
        );

        for dtype in [DType::F16, DType::F32] {
            assert_eq!(
                tensor_can_map(dtype, Arrangement::Contiguous, &[piece(0, 0, 16)], 0, 64),
                Some((0, 16))
            );
            assert_eq!(
                tensor_can_map(dtype, Arrangement::Contiguous, &[piece(0, 4, 16)], 0, 64),
                Some((4, 16))
            );
            for bad in [1, 2, 3, 5, 6, 7] {
                assert_eq!(
                    tensor_can_map(dtype, Arrangement::Contiguous, &[piece(0, bad, 16)], 0, 64),
                    None,
                    "{dtype} at {bad}"
                );
            }
        }

        assert_eq!(
            tensor_can_map(
                DType::F64,
                Arrangement::Contiguous,
                &[piece(0, 4, 16)],
                0,
                64
            ),
            None
        );
        assert_eq!(
            tensor_can_map(
                DType::F64,
                Arrangement::Contiguous,
                &[piece(0, 8, 16)],
                0,
                64
            ),
            Some((8, 16))
        );

        assert_eq!(
            tensor_can_map(
                DType::I8,
                Arrangement::InterleavedHalves {
                    row_bytes: 16,
                    group: 1
                },
                &[piece(0, 0, 32)],
                0,
                64
            ),
            None
        );
        assert_eq!(
            tensor_can_map(
                DType::I8,
                Arrangement::Contiguous,
                &[piece(0, 0, 16), piece(0, 16, 16)],
                0,
                64
            ),
            None
        );
        assert_eq!(
            tensor_can_map(DType::I8, Arrangement::Contiguous, &[], 0, 64),
            None
        );
        assert_eq!(
            tensor_can_map(DType::I8, Arrangement::Contiguous, &[piece(0, 0, 0)], 0, 64),
            None
        );
        assert_eq!(
            tensor_can_map(
                DType::I8,
                Arrangement::Contiguous,
                &[piece(1, 0, 16)],
                0,
                64
            ),
            None
        );
        assert_eq!(
            tensor_can_map(
                DType::I8,
                Arrangement::Contiguous,
                &[piece(0, 49, 16)],
                0,
                64
            ),
            None
        );
        assert_eq!(
            tensor_can_map(
                DType::I8,
                Arrangement::Contiguous,
                &[piece(0, u64::MAX, 16)],
                0,
                64
            ),
            None
        );
    }

    #[test]
    fn should_map_file_enforces_enable_min_size_combined_budget_and_coverage() {
        let base = MappingDecisionInput {
            enabled: true,
            file_len: 100 << 20,
            min_file_bytes: MIN_MAPPED_FILE_BYTES,
            mapped_tensor_bytes: 99 << 20,
            non_mapped_bytes: 0,
            max_buffer_length: 80 << 30,
            available_room: 64 << 30,
            page_size: PAGE,
        };
        assert!(should_map_file(base));

        assert!(!should_map_file(MappingDecisionInput {
            enabled: false,
            ..base
        }));
        assert!(!should_map_file(MappingDecisionInput {
            file_len: 0,
            min_file_bytes: 0,
            ..base
        }));
        assert!(!should_map_file(MappingDecisionInput {
            file_len: MIN_MAPPED_FILE_BYTES - 1,
            mapped_tensor_bytes: MIN_MAPPED_FILE_BYTES - 1,
            ..base
        }));
        assert!(!should_map_file(MappingDecisionInput {
            page_size: 0,
            ..base
        }));
        assert!(!should_map_file(MappingDecisionInput {
            file_len: usize::MAX,
            ..base
        }));
        assert!(!should_map_file(MappingDecisionInput {
            mapped_tensor_bytes: 0,
            ..base
        }));
        assert!(!should_map_file(MappingDecisionInput {
            mapped_tensor_bytes: (50 << 20) - 1,
            ..base
        }));
        assert!(should_map_file(MappingDecisionInput {
            mapped_tensor_bytes: 50 << 20,
            ..base
        }));

        // Combined budget rule: aligned_file_bytes + non_mapped_bytes <= available_room.
        let unaligned_len = PAGE + 1;
        let aligned_len = 2 * PAGE;
        let fallback = PAGE;
        let tight = MappingDecisionInput {
            enabled: true,
            file_len: unaligned_len,
            min_file_bytes: 0,
            mapped_tensor_bytes: unaligned_len,
            non_mapped_bytes: fallback,
            max_buffer_length: aligned_len,
            available_room: aligned_len + fallback,
            page_size: PAGE,
        };
        assert!(should_map_file(tight));
        assert!(!should_map_file(MappingDecisionInput {
            available_room: aligned_len + fallback - 1,
            ..tight
        }));
        assert!(!should_map_file(MappingDecisionInput {
            non_mapped_bytes: usize::MAX,
            ..tight
        }));
        assert!(!should_map_file(MappingDecisionInput {
            max_buffer_length: aligned_len - 1,
            ..tight
        }));
    }

    #[test]
    fn slices_must_fit_in_one_backing_buffer() {
        let parts = [(0..64, ()), (64..128, ()), (128..160, ())];
        let find = |offset, bytes| {
            containing_part(&parts, 160, offset, bytes).map(|(index, range)| (index, range.clone()))
        };
        assert_eq!(find(64, 32), Some((1, 64..128)));
        assert_eq!(find(0, 16), Some((0, 0..64)));
        assert_eq!(find(48, 16), Some((0, 0..64)));
        assert_eq!(find(60, 8), None);
        assert_eq!(find(128, 32), Some((2, 128..160)));
        assert_eq!(find(160, 1), None);
        assert_eq!(find(0, 0), None);
        assert_eq!(find(1, usize::MAX), None);
    }

    #[test]
    fn advice_claims_each_part_once_and_clips_it_to_the_file() {
        let mut advised = HashSet::new();
        let part = 32..96;
        assert_eq!(claim_advice(&mut advised, 0, &part, 128), Some(32..96));
        assert_eq!(claim_advice(&mut advised, 0, &part, 128), None);
        assert_eq!(claim_advice(&mut advised, 0, &(32..64), 128), None);
        assert_eq!(claim_advice(&mut advised, 1, &part, 128), Some(32..96));
        assert_eq!(
            claim_advice(&mut advised, 0, &(96..160), 100),
            Some(96..100)
        );
        assert_eq!(claim_advice(&mut advised, 0, &(128..160), 100), None);
        assert!(!advised.contains(&(0, 128)));
    }

    #[test]
    fn advice_spans_split_at_the_request_limit() {
        assert!(advice_spans(0..0).next().is_none());
        let exact = MAX_ADVISE_BYTES * 2;
        assert_eq!(
            advice_spans(0..exact).collect::<Vec<_>>(),
            vec![0..MAX_ADVISE_BYTES, MAX_ADVISE_BYTES..exact]
        );
        let start = PAGE;
        let end = start + MAX_ADVISE_BYTES * 2 + 7;
        let spans = advice_spans(start..end).collect::<Vec<_>>();
        assert_eq!(
            spans,
            vec![
                start..start + MAX_ADVISE_BYTES,
                start + MAX_ADVISE_BYTES..start + MAX_ADVISE_BYTES * 2,
                start + MAX_ADVISE_BYTES * 2..end,
            ]
        );
        assert!(
            spans
                .iter()
                .all(|span| span.start.is_multiple_of(PAGE) && span.len() <= MAX_ADVISE_BYTES)
        );
    }
}
