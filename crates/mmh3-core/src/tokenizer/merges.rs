//! The byte stand-ins and merge table layout shared by the tokenizer and its build script.

/// The number of byte tokens.
pub const BYTE_TOKENS: usize = 256;
/// Bits reserved for each token id in a merge record.
pub const ID_BITS: u32 = 21;
/// The mask of one token id in a merge record.
pub const ID_MASK: u64 = (1 << ID_BITS) - 1;
/// The size of one little-endian `(left, right, merged)` record.
pub const RECORD_BYTES: usize = 8;
const BUCKET_BITS: u32 = 16;
/// The number of buckets in the merge directory.
pub const BUCKETS: usize = 1 << BUCKET_BITS;
/// The size of the little-endian `u32` bucket prefix offsets.
pub const DIRECTORY_BYTES: usize = (BUCKETS + 1) * 4;

/// GPT-2's printable stand-ins for the 256 byte values.
pub fn byte_characters() -> [char; BYTE_TOKENS] {
    let mut characters = ['\0'; BYTE_TOKENS];
    let mut next = 256;
    for byte in 0..BYTE_TOKENS as u32 {
        characters[byte as usize] = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
            char::from_u32(byte).unwrap()
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        };
    }
    characters
}

/// The printable stand-ins ordered by their byte-token id.
pub fn byte_characters_by_id() -> [char; BYTE_TOKENS] {
    let mut characters = byte_characters();
    characters.sort_unstable();
    characters
}

/// The bucket of a `(left, right)` merge key.
pub fn bucket(key: u64) -> usize {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - BUCKET_BITS)) as usize
}
