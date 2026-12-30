//! File reads that bypass the page cache, for streaming large checkpoints once.
//!
//! A checkpoint read through the page cache stays in memory next to its copy on the GPU, which on
//! unified-memory systems such as GB10 or a Mac holds the weights twice in the same RAM. Direct
//! reads leave nothing behind.

use std::fs::{File, OpenOptions};
use std::io;
use std::mem::MaybeUninit;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::os::fd::AsRawFd;
use std::path::Path;

/// Offsets, lengths and buffer addresses of direct reads are multiples of this.
pub const DIRECT_ALIGNMENT: usize = 4096;

/// The pages of Apple silicon, which a buffer over host memory starts on and spans whole.
pub const PAGE: usize = 16 << 10;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT: i32 = 0o200000;
#[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
const O_DIRECT: i32 = 0o40000;
#[cfg(target_os = "linux")]
const POSIX_FADV_DONTNEED: i32 = 4;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn posix_fadvise(descriptor: i32, offset: i64, length: i64, advice: i32) -> i32;
}

#[cfg(target_os = "macos")]
const F_NOCACHE: i32 = 48;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn fcntl(descriptor: i32, command: i32, ...) -> i32;
}

pub struct DirectFile {
    file: File,
    direct: bool,
}

impl DirectFile {
    /// Opens `path` for direct reads, or, where the file system refuses them, for buffered reads
    /// that drop what they read from the page cache on Linux. On macOS the reads bypass the cache
    /// through `F_NOCACHE`, which asks no alignment of them. Other Unix platforms use ordinary
    /// buffered reads.
    pub fn open(path: &Path) -> io::Result<Self> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            if let Ok(file) = OpenOptions::new()
                .read(true)
                .custom_flags(O_DIRECT)
                .open(path)
            {
                return Ok(DirectFile { file, direct: true });
            }
        }
        Self::open_buffered(path)
    }

    /// Checks the descriptor used for the reads, since an atomic replacement can
    /// change which checkpoint a path names after the layout was planned.
    pub fn open_version(path: &Path, identity: u64) -> io::Result<Self> {
        let reader = Self::open(path)?;
        if crate::mapped_file::identity_of(&reader.file.metadata()?) != identity {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint changed after selection",
            ));
        }
        Ok(reader)
    }

    /// Opens `path` for buffered reads at any offset, which still leave the page cache as
    /// [`DirectFile::open`]'s do where the platform lets them.
    pub fn open_buffered(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).open(path)?;
        // SAFETY: plain advice on an open descriptor. A file system that refuses it is read
        // through the cache.
        #[cfg(target_os = "macos")]
        {
            if page_aligned_reads().is_some() {
                unsafe {
                    fcntl(file.as_raw_fd(), F_NOCACHE, 1);
                }
            }
        }
        Ok(DirectFile {
            file,
            direct: false,
        })
    }

    pub fn is_direct(&self) -> bool {
        self.direct
    }

    /// Fills `buffer` from `offset` and returns the bytes read, fewer only at the end of the file.
    /// For direct reads `offset`, the buffer address and its length must be multiples of
    /// [`DIRECT_ALIGNMENT`].
    pub fn read_at(&self, offset: u64, buffer: &mut [u8]) -> io::Result<usize> {
        // SAFETY: every byte of `buffer` is initialised, and the read only overwrites it with
        // initialised bytes. On error the original slice is still fully initialised.
        let uninit = unsafe { uninit_view(buffer) };
        self.read_uninit_at(offset, uninit).map(|read| read.len())
    }

    /// Fills as much of `buffer` from `offset` as the file holds and returns the initialised
    /// prefix, which is shorter only at the end of the file. For direct reads `offset`, the buffer
    /// address and its length must be multiples of [`DIRECT_ALIGNMENT`].
    pub fn read_uninit_at<'a>(
        &self,
        offset: u64,
        buffer: &'a mut [MaybeUninit<u8>],
    ) -> io::Result<&'a mut [u8]> {
        let read = crate::mapped_file::pread_into(&self.file, offset, buffer)?;
        #[cfg(target_os = "linux")]
        if !self.direct {
            // SAFETY: plain advice on an open descriptor.
            unsafe {
                posix_fadvise(
                    self.file.as_raw_fd(),
                    offset as i64,
                    read.len() as i64,
                    POSIX_FADV_DONTNEED,
                );
            }
        }
        Ok(read)
    }
}

/// # Safety
/// The caller must never leave a byte uninitialised, even on error or unwind.
pub(crate) unsafe fn uninit_view(buffer: &mut [u8]) -> &mut [MaybeUninit<u8>] {
    // SAFETY: identical layout, and all bytes remain initialised by the caller's contract.
    unsafe { std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast(), buffer.len()) }
}

/// Page size for page-aligned reads that bypass the page cache on macOS, or `None` where reads use
/// the page cache or the host has no page-aligned reader.
pub fn page_aligned_reads() -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        let use_cache =
            std::env::var_os("MMH3_USE_PAGE_CACHE").is_some_and(|v| !v.is_empty() && v != "0");
        (!use_cache).then_some(PAGE)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_aligned_blocks_to_the_end_of_the_file() {
        let path = std::env::temp_dir().join(format!("mmh3-direct-{}", std::process::id()));
        let contents: Vec<u8> = (0..3 * DIRECT_ALIGNMENT + 100)
            .map(|index| (index % 251) as u8)
            .collect();
        std::fs::write(&path, &contents).unwrap();
        let file = DirectFile::open(&path).unwrap();
        // An aligned buffer: over-allocate and start at the first aligned address.
        let mut storage = vec![0u8; 5 * DIRECT_ALIGNMENT];
        let start = storage.as_ptr().align_offset(DIRECT_ALIGNMENT);
        let buffer = &mut storage[start..start + 4 * DIRECT_ALIGNMENT];
        let read = file.read_at(DIRECT_ALIGNMENT as u64, buffer).unwrap();
        assert_eq!(read, 2 * DIRECT_ALIGNMENT + 100);
        assert_eq!(&buffer[..read], &contents[DIRECT_ALIGNMENT..]);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn read_uninit_at_returns_only_the_initialised_prefix() {
        let path = std::env::temp_dir().join(format!("mmh3-direct-uninit-{}", std::process::id()));
        let contents: Vec<u8> = (0..3 * DIRECT_ALIGNMENT + 100)
            .map(|index| (index % 251) as u8)
            .collect();
        std::fs::write(&path, &contents).unwrap();
        let file = DirectFile::open(&path).unwrap();
        // A fresh uninitialised aligned buffer, longer than what the file still holds.
        let mut storage = vec![MaybeUninit::<u8>::uninit(); 5 * DIRECT_ALIGNMENT];
        let start = storage.as_ptr().align_offset(DIRECT_ALIGNMENT);
        let buffer = &mut storage[start..start + 4 * DIRECT_ALIGNMENT];
        let read = file
            .read_uninit_at(DIRECT_ALIGNMENT as u64, buffer)
            .unwrap();
        assert_eq!(read.len(), 2 * DIRECT_ALIGNMENT + 100);
        assert_eq!(&read[..], &contents[DIRECT_ALIGNMENT..]);

        let empty = file
            .read_uninit_at(
                (5 * DIRECT_ALIGNMENT) as u64,
                &mut storage[start..start + DIRECT_ALIGNMENT],
            )
            .unwrap();
        assert!(empty.is_empty());
        std::fs::remove_file(&path).unwrap();
    }
}
