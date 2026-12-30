//! Validation and compilation of the merge file, shared by build.rs, tests and direct rustc builds.

use super::merges::{
    BUCKETS, DIRECTORY_BYTES, ID_BITS, ID_MASK, RECORD_BYTES, bucket, byte_characters_by_id,
};
use std::collections::HashMap;

fn pack_merge(left: u32, right: u32, merged: u32) -> u64 {
    (u64::from(left) << (2 * ID_BITS)) | (u64::from(right) << ID_BITS) | u64::from(merged)
}

/// Validates merges one pair per line in rank order and returns the bucket directory followed
/// by the records grouped and sorted by pair key within each bucket.
pub fn compile_merges(text: &str) -> Result<Vec<u8>, String> {
    let mut vocabulary: HashMap<String, u32> = byte_characters_by_id()
        .into_iter()
        .enumerate()
        .map(|(id, character)| (character.to_string(), id as u32))
        .collect();
    let mut records = Vec::new();
    for (rank, line) in text.lines().enumerate() {
        let (left, right) = line
            .split_once(' ')
            .ok_or_else(|| format!("merge {rank} is not a pair"))?;
        let id = |token: &str| {
            vocabulary
                .get(token)
                .copied()
                .ok_or_else(|| format!("merge {rank} joins {token:?}, which is not a token yet"))
        };
        let (left_id, right_id) = (id(left)?, id(right)?);
        let token = format!("{left}{right}");
        if vocabulary.contains_key(&token) {
            return Err(format!("merge {rank} makes {token:?} again"));
        }
        let merged = u32::try_from(vocabulary.len())
            .ok()
            .filter(|&id| u64::from(id) <= ID_MASK)
            .ok_or_else(|| format!("merge {rank} exceeds {ID_MASK}"))?;
        vocabulary.insert(token, merged);
        records.push(pack_merge(left_id, right_id, merged));
    }
    records.sort_unstable_by_key(|&record| {
        let key = record >> ID_BITS;
        (bucket(key), key)
    });
    let mut offsets = vec![0u32; BUCKETS + 1];
    for &record in &records {
        offsets[bucket(record >> ID_BITS) + 1] += 1;
    }
    let mut total = 0u32;
    for offset in &mut offsets {
        total += *offset;
        *offset = total;
    }
    let mut table = Vec::with_capacity(DIRECTORY_BYTES + records.len() * RECORD_BYTES);
    for offset in offsets {
        table.extend_from_slice(&offset.to_le_bytes());
    }
    for record in records {
        table.extend_from_slice(&record.to_le_bytes());
    }
    Ok(table)
}
