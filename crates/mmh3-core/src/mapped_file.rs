use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::mem::MaybeUninit;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr;

const PROT_READ: i32 = 1;
#[cfg(target_os = "macos")]
const MMAP_FLAGS: i32 = 1; // MAP_SHARED: lets macOS/Metal wire unified pages without COW shadow objects.
#[cfg(not(target_os = "macos"))]
const MMAP_FLAGS: i32 = 2; // MAP_PRIVATE

unsafe extern "C" {
    fn mmap(
        address: *mut c_void,
        length: usize,
        protection: i32,
        flags: i32,
        descriptor: i32,
        offset: i64,
    ) -> *mut c_void;
    fn pread(descriptor: i32, target: *mut c_void, length: usize, offset: i64) -> isize;
    fn munmap(address: *mut c_void, length: usize) -> i32;
}

/// A read-only memory mapping of a whole file.
pub struct MappedFile {
    file: File,
    address: *mut c_void,
    length: usize,
    identity: u64,
    content_identity: u64,
}

// SAFETY: the mapping is read-only and is never mutated after creation.
unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

pub(crate) fn identity_of(info: &std::fs::Metadata) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::os::unix::fs::MetadataExt;
    let mut version = DefaultHasher::new();
    (
        info.dev(),
        info.ino(),
        info.len(),
        info.ctime(),
        info.ctime_nsec(),
        info.mtime(),
        info.mtime_nsec(),
    )
        .hash(&mut version);
    version.finish()
}

/// Content identity of an open inode, omitting `ctime` so atomic rename replacement (which unlinks
/// the old path and updates `ctime` without altering data) stays valid for live mappings.
fn content_identity_of(info: &std::fs::Metadata) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::os::unix::fs::MetadataExt;
    let mut version = DefaultHasher::new();
    (
        info.dev(),
        info.ino(),
        info.len(),
        info.mtime(),
        info.mtime_nsec(),
    )
        .hash(&mut version);
    version.finish()
}

/// Exposes only the prefix written by the OS, which may be short at EOF.
pub(crate) fn pread_into<'a>(
    file: &File,
    offset: u64,
    target: &'a mut [MaybeUninit<u8>],
) -> io::Result<&'a mut [u8]> {
    let mut filled = 0;
    while filled < target.len() {
        let position = offset
            .checked_add(filled as u64)
            .and_then(|at| i64::try_from(at).ok())
            .ok_or(io::ErrorKind::InvalidInput)?;
        let rest = &mut target[filled..];
        // SAFETY: pread only writes to the destination, which is valid for `rest.len()` bytes.
        let n = unsafe {
            pread(
                file.as_raw_fd(),
                rest.as_mut_ptr().cast(),
                // Keep large reads below Darwin's limit without breaking O_DIRECT alignment.
                rest.len().min(1 << 30),
                position,
            )
        };
        if n < 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error);
        }
        if n == 0 {
            break;
        }
        filled += n as usize;
    }
    // SAFETY: pread wrote the first `filled` bytes. The rest may still be uninitialised.
    Ok(unsafe { std::slice::from_raw_parts_mut(target.as_mut_ptr().cast(), filled) })
}

impl MappedFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let info = file.metadata()?;
        let identity = identity_of(&info);
        let content_identity = content_identity_of(&info);
        let length = usize::try_from(info.len())
            .map_err(|_| io::Error::other("file is too large to map"))?;
        if length == 0 {
            return Ok(Self {
                file,
                address: ptr::null_mut(),
                length: 0,
                identity,
                content_identity,
            });
        }
        // SAFETY: the arguments describe a read-only mapping of an open descriptor. On macOS,
        // `MAP_SHARED` avoids XNU COW shadow objects when Metal wires the mapping; on other Unix
        // platforms `MAP_PRIVATE` preserves compatibility with FUSE `direct_io` mounts. Inode
        // stability across atomic renames comes from holding the open file descriptor.
        let address = unsafe {
            mmap(
                ptr::null_mut(),
                length,
                PROT_READ,
                MMAP_FLAGS,
                file.as_raw_fd(),
                0,
            )
        };
        if address as usize == usize::MAX {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            file,
            address,
            length,
            identity,
            content_identity,
        })
    }

    pub(crate) fn reader(&self) -> &File {
        &self.file
    }

    pub(crate) fn len(&self) -> usize {
        self.length
    }

    pub(crate) fn read_into<'a>(
        &self,
        offset: usize,
        target: &'a mut [MaybeUninit<u8>],
    ) -> io::Result<&'a mut [u8]> {
        let length = target.len();
        let read = pread_into(&self.file, offset as u64, target)?;
        if read.len() != length {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(read)
    }

    pub(crate) fn identity(&self) -> u64 {
        self.identity
    }

    /// Checks whether the underlying open inode still matches the content metadata (`dev`, `ino`,
    /// `len`, `mtime`) captured at open time, catching in-place modifications or truncations while
    /// allowing atomic rename replacement of the path (which updates `ctime` only).
    pub(crate) fn check_open_version(&self) -> io::Result<bool> {
        let info = self.file.metadata()?;
        Ok(content_identity_of(&info) == self.content_identity)
    }

    pub fn as_bytes(&self) -> &[u8] {
        if self.length == 0 {
            return &[];
        }
        // SAFETY: the mapping stays valid and unmodified for the lifetime of self.
        unsafe { std::slice::from_raw_parts(self.address as *const u8, self.length) }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        if self.length != 0 {
            // SAFETY: address and length come from a successful mmap call.
            unsafe {
                munmap(self.address, self.length);
            }
        }
    }
}
