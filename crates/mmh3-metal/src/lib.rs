//! Apple GPU inference with MPS dense products and MPP packed low-precision products.
//! One device serves the whole process, one thread at a time, and a buffer belongs to it rather
//! than to a thread. Bounded batches complete at host reads or explicit waits.
#![cfg(target_os = "macos")]

pub mod audio_encoder;
pub mod audio_vae;
pub mod bench;
mod convolution;
pub mod dit;
pub mod latent_upscaler;
mod mapped;
mod model;
pub mod ops;
pub mod shard;
pub mod sparse;
mod streaming;
pub mod text_encoder;
pub mod vae;
pub mod veda;
pub mod video_encoder;
pub mod vision;

pub(crate) use mmh3_core::direct_file::PAGE;
use mmh3_core::safetensors::{SafeTensors, TensorInfo};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    fmt,
    ops::Range,
    ptr::NonNull,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Something a call here could not do, and what it says for itself.
#[derive(Debug)]
pub struct Error {
    pub message: String,
    out_of_memory: bool,
}

impl Error {
    /// A failure whose only answer is to report it.
    pub fn new(message: String) -> Self {
        Self {
            message,
            out_of_memory: false,
        }
    }

    /// The device having no room for something, which a caller holding memory it could let go of
    /// can do something about.
    pub fn out_of_memory(message: String) -> Self {
        Self {
            message,
            out_of_memory: true,
        }
    }

    /// Whether this is the device saying it has no memory left, which a caller holding memory it
    /// could let go of can do something about, unlike every other way a call here fails.
    pub fn is_out_of_memory(&self) -> bool {
        self.out_of_memory
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Self::new(value.to_string())
    }
}

/// Precision of INT8-checkpoint linear layers. Residuals stay FP32, and attention takes a
/// precision of its own.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LinearPrecision {
    #[default]
    Fp32,

    /// MPP FP16 activations × INT8 weights, with FP32 accumulation and output.
    Fp16,

    /// MPP dynamically quantized INT8 activations × INT8 weights, with INT32 accumulation.
    Int8,

    /// FP16 inputs through MPS, for comparison with the direct MPP path.
    MpsFp16,
}

/// Precision of dense attention over heads of 64 or 128, which the DiT, the text encoder and the
/// video VAE use. Other head widths use FP32 either way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AttentionPrecision {
    #[default]
    Fp32,

    /// FP16 products on the matrix units, with FP32 softmax and accumulation. Needs macOS 26.
    Fp16,

    /// Fp16, with the DiT's scores taking INT8 queries and keys, one scale a token and head.
    /// The text encoder and the video VAE attend in FP16.
    Int8,
}

impl AttentionPrecision {
    /// Whether the products run on the matrix units, which need macOS 26.
    pub fn on_matrix_units(self) -> bool {
        self != AttentionPrecision::Fp32
    }
}

pub type Result<T> = std::result::Result<T, Error>;

unsafe extern "C" {
    fn getpagesize() -> std::ffi::c_int;
    fn mmap(
        address: *mut c_void,
        length: usize,
        protection: i32,
        flags: i32,
        descriptor: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> i32;
    fn mmh3_metal_error() -> *const c_char;
    fn mmh3_metal_out_of_memory() -> bool;
    fn mmh3_metal_create(source: *const c_char, tensor_source: *const c_char) -> *mut c_void;
    fn mmh3_metal_supports_tensor_ops(context: *mut c_void) -> bool;
    fn mmh3_metal_supports_picture_qkv(context: *mut c_void, source: *const c_char) -> bool;
    fn mmh3_metal_destroy(context: *mut c_void);
    fn mmh3_metal_name(context: *mut c_void) -> *const c_char;
    fn mmh3_metal_submit(context: *mut c_void) -> i32;
    fn mmh3_metal_synchronize(context: *mut c_void) -> i32;
    fn mmh3_metal_alloc(
        context: *mut c_void,
        bytes: usize,
        data: *const c_void,
        limit: u64,
    ) -> *mut c_void;
    fn mmh3_metal_scratch(
        context: *mut c_void,
        bytes: usize,
        capacity: *mut usize,
        limit: u64,
    ) -> *mut c_void;
    fn mmh3_metal_storage(
        buffer: *mut c_void,
        bytes: usize,
        weight: bool,
    ) -> *mut std::mem::MaybeUninit<u8>;
    fn mmh3_metal_wrap(
        context: *mut c_void,
        pointer: *mut c_void,
        bytes: usize,
        release: extern "C" fn(*const c_void),
        owner: *const c_void,
        limit: u64,
    ) -> *mut c_void;
    fn mmh3_metal_free(context: *mut c_void, buffer: *mut c_void);
    fn mmh3_metal_max_buffer_length(context: *mut c_void) -> u64;
    fn mmh3_metal_slice(buffer: *mut c_void, offset: usize, bytes: usize) -> *mut c_void;
    fn mmh3_metal_stats(context: *mut c_void, output: *mut u64);
    fn mmh3_metal_memory_info(output: *mut u64) -> i32;
    fn mmh3_metal_read(buffer: *mut c_void, output: *mut c_void, bytes: usize);
    fn mmh3_metal_dispatch(
        context: *mut c_void,
        name: *const c_char,
        buffers: *const *mut c_void,
        count: usize,
        parameters: *const c_void,
        bytes: usize,
        threads: usize,
        group_size: usize,
        groups: bool,
    ) -> i32;
    fn mmh3_metal_matmul(
        context: *mut c_void,
        a: *mut c_void,
        b: *mut c_void,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        stride: usize,
        offset: usize,
        half_inputs: bool,
    ) -> i32;
}

fn native_error() -> Error {
    // SAFETY: the native runtime returns a thread-local, NUL-terminated error string and the
    // reason beside it, both of the failure this thread has just had.
    Error {
        message: unsafe { CStr::from_ptr(mmh3_metal_error()) }
            .to_string_lossy()
            .into_owned(),
        out_of_memory: unsafe { mmh3_metal_out_of_memory() },
    }
}

/// Bytes in live allocations and reservations for allocations in progress in this process.
///
/// NOTE: a buffer this process has let go of is not always a buffer the device has back. The
/// runtime keeps a small pool of them to hand out again, and what that pool holds is counted here
/// as free, since a buffer of the same size is served from it without asking the device at all.
static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
/// The most this process will hold, or zero for as much as the device will give.
static LIMIT: AtomicUsize = AtomicUsize::new(0);

/// What a Metal device leaves this process and what it recommends one process fill, in bytes.
///
/// NOTE: the recommendation is not the memory the machine has. It is what one process may hold
/// before the system starts taking memory back from it, which on a Mac is most of the memory but
/// not all of it. What it leaves is that less what this process has already taken, so what other
/// programs on the same Mac hold is not counted against it.
pub fn memory_info() -> Result<(usize, usize)> {
    let mut values = [0; 2];
    // SAFETY: the native function writes exactly two counters and retains no pointer.
    check(unsafe { mmh3_metal_memory_info(values.as_mut_ptr()) })?;
    let [working_set, allocated] = values.map(|value| value as usize);
    Ok((working_set.saturating_sub(allocated), working_set))
}

/// Bytes this process may still fill: what the device leaves it, held to what the limit leaves.
pub fn free_bytes() -> Result<usize> {
    Ok(memory_budget()?.0)
}

fn memory_budget() -> Result<(usize, usize)> {
    let (free, total) = memory_info()?;
    let limit = LIMIT.load(Ordering::Relaxed);
    if limit == 0 {
        return Ok((free, total));
    }
    let left = limit.saturating_sub(ALLOCATED.load(Ordering::Relaxed));
    Ok((free.min(left), total.min(limit)))
}

fn os_page_size() -> usize {
    // SAFETY: POSIX `getpagesize` takes no arguments and returns a positive page size.
    let size = unsafe { getpagesize() };
    usize::try_from(size).unwrap_or(0)
}

/// Bytes in live allocations and reservations for allocations in progress in this process.
pub fn allocated_bytes() -> usize {
    ALLOCATED.load(Ordering::Relaxed)
}

/// Holds this process to `bytes`, beyond which an allocation fails as it would on a device that
/// small. Zero lifts the limit.
pub fn set_allocation_limit(bytes: usize) {
    LIMIT.store(bytes, Ordering::Relaxed);
}

/// Counts `bytes` more in this process's allocations, unless they would take it past its limit.
fn reserve(bytes: usize) -> Result<()> {
    ALLOCATED
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |allocated| {
            let limit = LIMIT.load(Ordering::Relaxed);
            allocated
                .checked_add(bytes)
                .filter(|&total| limit == 0 || total <= limit)
        })
        .map(|_| ())
        .map_err(|_| {
            Error::out_of_memory(format!(
                "{bytes} bytes would take this process past its limit"
            ))
        })
}

/// Host memory the GPU reads where it lies, through the buffers `Device::wrap` makes over it.
/// It is whole pages, and it counts against the device only while a buffer is over it.
pub(crate) struct Region {
    base: *mut c_void,
    mapped_bytes: usize,
    bytes: usize,
}

impl Region {
    pub(crate) fn new(bytes: usize) -> Result<Arc<Self>> {
        let layout = std::alloc::Layout::from_size_align(bytes.max(1), PAGE)
            .map_err(|error| Error::out_of_memory(error.to_string()))?
            .pad_to_align();
        let bytes = layout.size();
        // A freed layer can stay in the heap through the next model. Give these whole pages
        // back when the last Metal view releases them, including between generation stages.
        // On a Mac with smaller system pages, the first aligned Metal page can start partway in.
        let mapped_bytes = bytes + PAGE.saturating_sub(os_page_size());
        const PROT_READ_WRITE: i32 = 3;
        const MAP_PRIVATE_ANON: i32 = 0x1002;
        // SAFETY: the private mapping has no file or fixed address.
        let base = unsafe {
            mmap(
                std::ptr::null_mut(),
                mapped_bytes,
                PROT_READ_WRITE,
                MAP_PRIVATE_ANON,
                -1,
                0,
            )
        };
        if base.addr() == usize::MAX {
            return Err(Error::out_of_memory(
                std::io::Error::last_os_error().to_string(),
            ));
        }
        let region = Self {
            base,
            mapped_bytes,
            bytes,
        };
        if base.is_null() || base.cast::<u8>().align_offset(PAGE) > mapped_bytes - bytes {
            return Err(Error::out_of_memory("could not align a host region".into()));
        }
        Ok(Arc::new(region))
    }

    fn pointer(&self) -> *mut u8 {
        let start = self.base.cast::<u8>();
        start.wrapping_add(start.align_offset(PAGE))
    }

    /// Whether nothing else holds the region, so that it may be written.
    pub(crate) fn unused(region: &Arc<Self>) -> bool {
        Arc::strong_count(region) == 1
    }

    /// The region's bytes, possibly uninitialised, to write while nothing else holds it.
    pub(crate) fn spare_mut(region: &mut Arc<Self>) -> Option<&mut [std::mem::MaybeUninit<u8>]> {
        let region = Arc::get_mut(region)?;
        // SAFETY: the allocation holds `bytes` bytes, and no buffer or other reference is over it.
        Some(unsafe {
            std::slice::from_raw_parts_mut(
                region.pointer().cast::<std::mem::MaybeUninit<u8>>(),
                region.bytes,
            )
        })
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: the original mapping outlives all Metal views, including the last in-flight use.
        unsafe { munmap(self.base, self.mapped_bytes) };
    }
}

// SAFETY: a region is plain memory. It is written only through `spare_mut`, which asks that nothing
// else holds it, and otherwise read only by the GPU.
unsafe impl Send for Region {}
unsafe impl Sync for Region {}

fn check(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(native_error())
    }
}

struct Context(NonNull<c_void>);

// SAFETY: the native context takes its own lock for the whole of every call that touches it, so
// two threads calling here make two calls one after the other rather than one call twice. Nothing
// it holds — the queue, the compiled pipelines, the batch being encoded — is reached except
// through those calls, and the pointer means the same on whichever thread holds it.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this is the last owner of the context returned by create.
        unsafe { mmh3_metal_destroy(self.0.as_ptr()) }
    }
}

#[derive(Clone)]
pub struct Device(Arc<Context>);
#[derive(Debug, Clone, Copy)]
pub struct DeviceStats {
    pub command_buffers: u64,
    pub buffer_allocations: u64,
    pub buffer_reuses: u64,

    /// Device allocation high-water mark observed when this context allocates buffers.
    pub peak_allocated_bytes: u64,
}

impl Device {
    pub fn supports_tensor_ops(&self) -> bool {
        // SAFETY: this device owns the live native context.
        unsafe { mmh3_metal_supports_tensor_ops(self.0.0.as_ptr()) }
    }

    pub(crate) fn supports_picture_qkv(&self) -> bool {
        let source = concat!(include_str!("../kernels/picture_qkv.metal"), "\0");
        // SAFETY: the context is live and the source is a static, NUL-terminated string.
        unsafe { mmh3_metal_supports_picture_qkv(self.0.0.as_ptr(), source.as_ptr().cast()) }
    }

    pub(crate) fn max_buffer_length(&self) -> usize {
        // SAFETY: this device owns the live native context.
        let max = unsafe { mmh3_metal_max_buffer_length(self.0.0.as_ptr()) };
        usize::try_from(max).unwrap_or(usize::MAX)
    }

    pub fn stats(&self) -> DeviceStats {
        let mut values = [0; 4];
        // SAFETY: the native function writes exactly four counters and retains no pointer.
        unsafe { mmh3_metal_stats(self.0.0.as_ptr(), values.as_mut_ptr()) };
        DeviceStats {
            command_buffers: values[0],
            buffer_allocations: values[1],
            buffer_reuses: values[2],
            peak_allocated_bytes: values[3],
        }
    }

    fn submit(&self) -> Result<()> {
        // SAFETY: the device keeps the native context alive for the call.
        check(unsafe { mmh3_metal_submit(self.0.0.as_ptr()) })
    }

    /// Complete pending GPU work and report asynchronous execution errors.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: this thread owns the live context and all work is submitted to its queue.
        check(unsafe { mmh3_metal_synchronize(self.0.0.as_ptr()) })
    }

    /// The device this process computes on, made on the first ask and kept.
    ///
    /// A buffer belongs to the context that made it and no other context may read it, so memory a
    /// block computes in and memory an exchange hands round have to come from one device. Making
    /// a second one also pays to compile the kernels again, which is not free. One device for the
    /// process is also what lets a model outlive the thread that read it, so a machine asked for
    /// the same checkpoint twice reads it once.
    pub fn shared() -> Result<Self> {
        static SHARED: Mutex<Option<Device>> = Mutex::new(None);

        let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
        match shared.as_ref() {
            Some(device) => Ok(device.clone()),
            None => Ok(shared.insert(Self::new()?).clone()),
        }
    }

    pub fn new() -> Result<Self> {
        let source = CString::new(concat!(
            include_str!("../kernels/ops.metal"),
            "\n",
            include_str!("../kernels/rotate_pack.metal"),
            "\n",
            include_str!("../kernels/specializations.metal"),
            "\n",
            include_str!("../kernels/int4.metal"),
            "\n",
            include_str!("../kernels/yuv420.metal"),
            "\n",
            include_str!("../kernels/pack_fp16.metal")
        ))
        .unwrap();
        let tensor_source = CString::new(include_str!("../kernels/matmul.metal")).unwrap();
        // SAFETY: source is a valid string and is copied by the native runtime.
        let pointer =
            NonNull::new(unsafe { mmh3_metal_create(source.as_ptr(), tensor_source.as_ptr()) })
                .ok_or_else(native_error)?;
        Ok(Self(Arc::new(Context(pointer))))
    }

    pub fn name(&self) -> String {
        // SAFETY: the device remains alive while the returned string is copied.
        unsafe { CStr::from_ptr(mmh3_metal_name(self.0.0.as_ptr())) }
            .to_string_lossy()
            .into_owned()
    }

    pub(crate) fn alloc(&self, bytes: usize, data: Option<&[u8]>) -> Result<Buffer> {
        self.allocate(bytes, Storage::Host(data))
    }

    /// GPU output. The queue may still be reading the previous contents, so host writes
    /// such as a checkpoint read must use alloc instead.
    pub(crate) fn scratch(&self, bytes: usize) -> Result<Buffer> {
        self.allocate(bytes, Storage::Scratch)
    }

    fn allocate(&self, bytes: usize, storage: Storage<'_>) -> Result<Buffer> {
        if bytes == 0 || matches!(storage, Storage::Host(Some(data)) if data.len() != bytes) {
            return Err(Error::new(
                "Metal buffers must have a nonzero, matching size".into(),
            ));
        }

        // Reserve before entering the native runtime: its lock does not cover this counter,
        // and another thread must count this allocation even while it is waiting for that lock.
        reserve(bytes)?;
        let mut capacity = bytes;
        let limit = LIMIT.load(Ordering::Relaxed) as u64;
        let context = self.0.0.as_ptr();
        // SAFETY: the context owns the queue. The native call copies any initial data and
        // writes the optional capacity before returning. It retains neither address.
        let pointer = NonNull::new(unsafe {
            match storage {
                Storage::Host(data) => mmh3_metal_alloc(
                    context,
                    bytes,
                    data.map_or(std::ptr::null(), |data| data.as_ptr().cast()),
                    limit,
                ),
                Storage::Scratch => {
                    // A larger buffer could crowd out later allocations under a fixed budget.
                    let actual = if limit == 0 {
                        &raw mut capacity
                    } else {
                        std::ptr::null_mut()
                    };
                    mmh3_metal_scratch(context, bytes, actual, limit)
                }
            }
        })
        .ok_or_else(|| {
            ALLOCATED.fetch_sub(bytes, Ordering::Relaxed);
            native_error()
        })?;
        let mut allocation = Allocation {
            pointer,
            bytes,
            reserved: bytes,
            read_only: false,
            mapped: None,
            device: self.clone(),
        };
        // Keep the logical length for reads and copies. Charge the whole buffer while live,
        // including when a limit was set concurrently with this allocation.
        if capacity > bytes {
            reserve(capacity - bytes)?;
            allocation.reserved = capacity;
        }
        Ok(Buffer(Arc::new(allocation)))
    }

    fn read_weight(&self, file: &SafeTensors, info: &TensorInfo) -> Result<Buffer> {
        let size = info.byte_count();
        let buffer = self.alloc(size, None)?;
        // SAFETY: this allocation has no other owner or pending GPU work, even on a pool hit.
        let storage = unsafe { mmh3_metal_storage(buffer.0.pointer.as_ptr(), size, true) };
        if storage.is_null() {
            return Err(Error::new("Metal weight storage is unavailable".into()));
        }
        // SAFETY: the bridge checked the exact size and shared storage mode. The
        // allocation stays private to this read until every byte has been filled.
        file.read_into(info, unsafe {
            std::slice::from_raw_parts_mut(storage, size)
        })?;
        Ok(buffer)
    }

    /// A buffer over `bytes` of `region`, `offset` bytes in, which the GPU reads where they lie.
    /// The buffer holds the region, so the region is `Region::unused` again only once Metal has
    /// let go of every buffer over it, which is after the last command that reads one completes.
    pub(crate) fn wrap(&self, region: &Arc<Region>, offset: usize, bytes: usize) -> Result<Buffer> {
        // Metal takes whole pages, so a buffer's length runs to the end of its last page.
        if bytes == 0 || !offset.is_multiple_of(PAGE) || bytes > region.bytes.saturating_sub(offset)
        {
            return Err(Error::new(format!(
                "{bytes} bytes at {offset} are not whole pages of a {}-byte region",
                region.bytes
            )));
        }
        let length = bytes.next_multiple_of(PAGE);
        reserve(bytes)?;

        extern "C" fn release(owner: *const c_void) {
            // SAFETY: the owner is the reference `wrap` gave Metal, which lets go of it once.
            drop(unsafe { Arc::from_raw(owner.cast::<Region>()) });
        }

        let owner = Arc::into_raw(region.clone()).cast::<c_void>();
        // SAFETY: the pages lie within the region, which the owner keeps alive until Metal calls
        // release, and the native call calls it itself when it cannot make the buffer.
        let pointer = NonNull::new(unsafe {
            mmh3_metal_wrap(
                self.0.0.as_ptr(),
                region.pointer().add(offset).cast(),
                length,
                release,
                owner,
                LIMIT.load(Ordering::Relaxed) as u64,
            )
        })
        .ok_or_else(|| {
            ALLOCATED.fetch_sub(bytes, Ordering::Relaxed);
            native_error()
        })?;
        Ok(Buffer(Arc::new(Allocation {
            pointer,
            bytes,
            reserved: bytes,
            read_only: false,
            mapped: None,
            device: self.clone(),
        })))
    }

    /// The device takes aligned allocations. Expose only the tensor after any padding
    /// used to align the reads, while accounting for the entire allocation.
    pub(crate) fn wrap_view(
        &self,
        region: &Arc<Region>,
        base: usize,
        bias: usize,
        bytes: usize,
        dtype: mmh3_core::safetensors::DType,
    ) -> Result<Buffer> {
        if bias == 0 {
            return self.wrap(region, base, bytes);
        }
        if bias >= PAGE
            || !bias.is_multiple_of(crate::mapped::required_alignment(dtype))
            || bytes == 0
            || bytes > region.bytes.saturating_sub(bias)
        {
            return Err(Error::new(format!(
                "invalid view of {bytes} bytes after {bias} bytes of padding"
            )));
        }
        let mut buffer = self.wrap(region, base, bias + bytes)?;
        let allocation = Arc::get_mut(&mut buffer.0).expect("a newly wrapped buffer has one owner");
        // SAFETY: `allocation` owns a live native buffer over whole pages of `region` spanning
        // `bias + bytes`, so the slice is inside it. The native call returns a retained SubBuffer
        // that retains its parent MTLBuffer, or null with the error set.
        let view =
            NonNull::new(unsafe { mmh3_metal_slice(allocation.pointer.as_ptr(), bias, bytes) })
                .ok_or_else(native_error)?;
        let parent = std::mem::replace(&mut allocation.pointer, view);
        // SAFETY: `mmh3_metal_wrap` retained the parent once, and `parent` is no longer owned by
        // `allocation`; the view keeps the MTLBuffer alive.
        unsafe { mmh3_metal_free(self.0.0.as_ptr(), parent.as_ptr()) };
        allocation.bytes = bytes;
        allocation.read_only = true;
        Ok(buffer)
    }

    /// Wraps an entire read-only memory-mapped `SafeTensors` checkpoint, reserving the
    /// page-aligned Metal buffers against `ALLOCATED` / `LIMIT`.
    ///
    /// Individual tensor slices created via [`Device::slice`] retain the `MappedFileBuffer` so the
    /// full mapping and its `ALLOCATED` reservation stay alive until the last slice drops, while
    /// each slice records its logical tensor byte count in `Allocation.reserved` for
    /// `Weights::fixed_bytes()`.
    ///
    /// Callers must never pass a `MappedFileBuffer` or its slices to `mmh3_metal_storage` or
    /// writing kernels (`Allocation.read_only` enforces this on `Buffer::copy_range`, and
    /// `mmh3_metal_storage` rejects `SubBuffer`). External in-place truncation of the backing file
    /// can still raise `SIGBUS` or fault a GPU command; checkpoints must be replaced by rename.
    pub(crate) fn wrap_mapped(&self, file: &SafeTensors) -> Result<Arc<MappedFileBuffer>> {
        self.wrap_mapped_chunks(file, usize::MAX, usize::MAX)
    }

    fn wrap_mapped_chunks(
        &self,
        file: &SafeTensors,
        target: usize,
        room: usize,
    ) -> Result<Arc<MappedFileBuffer>> {
        let raw = file.mapped_bytes();
        let bytes = raw.len();
        let Some(length) = mapped::aligned_file_bytes(bytes, PAGE) else {
            return Err(Error::new(
                "cannot map an empty or oversized checkpoint".into(),
            ));
        };
        let os_page = os_page_size();
        let Some(os_mapped_len) = mapped::aligned_file_bytes(bytes, os_page) else {
            return Err(Error::new(
                "invalid OS page size for mapped checkpoint".into(),
            ));
        };
        if !(raw.as_ptr() as usize).is_multiple_of(PAGE)
            || length > os_mapped_len
            || length > self.max_buffer_length()
        {
            return Err(Error::new(format!(
                "checkpoint of {bytes} bytes cannot be wrapped as a Metal buffer"
            )));
        }

        let tensors = file.tensors().iter().map(|info| {
            let start = file.file_offset(info) as usize;
            start..start + info.byte_count()
        });
        let (ranges, reserved) = mapped::buffer_ranges(tensors, length, PAGE, target, room);
        if reserved > room {
            return Err(Error::new(
                "mapped checkpoint exceeds available memory".into(),
            ));
        }
        reserve(reserved)?;
        let mut mapped = MappedFileBuffer {
            parts: Vec::with_capacity(ranges.len()),
            file: file.clone(),
            bytes,
            aligned_bytes: reserved,
            extra_reserved: AtomicUsize::new(reserved),
            device: self.clone(),
        };

        extern "C" fn release_checkpoint(owner: *const c_void) {
            // SAFETY: `owner` came from `Box::into_raw` below and Metal calls the deallocator once
            // (or `mmh3_metal_wrap` calls it immediately on failure).
            drop(unsafe { Box::from_raw(owner.cast::<SafeTensors>().cast_mut()) });
        }

        for range in ranges {
            let owner = Box::into_raw(Box::new(file.clone())).cast::<c_void>();
            // SAFETY: each range starts inside the read-only mapping and spans whole pages
            // up to its OS-rounded length. Each owner keeps the mapping alive until Metal
            // releases that buffer after all commands using its read-only slices complete.
            let pointer = NonNull::new(unsafe {
                mmh3_metal_wrap(
                    self.0.0.as_ptr(),
                    raw.as_ptr().add(range.start).cast_mut().cast(),
                    range.len(),
                    release_checkpoint,
                    owner,
                    LIMIT.load(Ordering::Relaxed) as u64,
                )
            })
            .ok_or_else(native_error)?;
            mapped.parts.push((range, pointer));
        }
        Ok(Arc::new(mapped))
    }

    /// Creates a zero-copy read-only [`Buffer`] slice over `offset..offset + bytes` inside
    /// `mapped`, transferring `bytes` from `mapped`'s reservation so `ALLOCATED` stays exact.
    pub(crate) fn slice(
        &self,
        mapped: &Arc<MappedFileBuffer>,
        offset: usize,
        bytes: usize,
    ) -> Result<Buffer> {
        if !Arc::ptr_eq(&self.0, &mapped.device.0) {
            return Err(Error::new(
                "Metal buffers belong to different devices".into(),
            ));
        }
        if bytes == 0
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > mapped.bytes)
        {
            return Err(Error::new(format!(
                "{bytes} bytes at {offset} lie outside a {}-byte mapped checkpoint",
                mapped.bytes
            )));
        }
        let Some((index, range)) = mapped.part_containing(offset, bytes) else {
            return Err(Error::new("tensor crosses mapped Metal buffers".into()));
        };
        let (_, parent) = &mapped.parts[index];
        let local = offset - range.start;
        let claimed = mapped.claim_reservation(bytes);
        let deficit = bytes - claimed;
        if deficit > 0
            && let Err(error) = reserve(deficit)
        {
            mapped.return_reservation(claimed);
            return Err(error);
        }
        // SAFETY: `mapped` retains the parent covering the whole slice on this device.
        let pointer = NonNull::new(unsafe { mmh3_metal_slice(parent.as_ptr(), local, bytes) })
            .ok_or_else(|| {
                if deficit > 0 {
                    ALLOCATED.fetch_sub(deficit, Ordering::Relaxed);
                }
                mapped.return_reservation(claimed);
                native_error()
            })?;
        Ok(Buffer(Arc::new(Allocation {
            pointer,
            bytes,
            reserved: bytes,
            read_only: true,
            mapped: Some(Arc::clone(mapped)),
            device: self.clone(),
        })))
    }

    pub(crate) fn run(
        &self,
        name: &str,
        buffers: &[&Buffer],
        params: &[u32],
        threads: usize,
        groups: bool,
    ) -> Result<()> {
        if threads == 0 {
            return Ok(());
        }

        if buffers.iter().any(|b| !Arc::ptr_eq(&self.0, &b.0.device.0)) {
            return Err(Error::new(
                "Metal buffers belong to different devices".into(),
            ));
        }

        // The tensor kernels run on the number of SIMD groups their products share.
        let group_size = match name {
            "mpp_int8_narrow" => 32,
            "mpp_video_convolution_split" => 64,
            "mpp_lora"
            | "mpp_attention_64"
            | "mpp_attention_unmasked_64"
            | "mpp_attention_96"
            | "mpp_attention_128"
            | "mpp_attention_unmasked_128"
            | "mpp_attention_int8_128"
            | "mpp_sparse_attention_128"
            | "mpp_sparse_attention_int8_128" => 128,
            "video_encoder_norm_partials_512" | "pack_linear_input_wide" => 512,
            "video_encoder_norm_partials_1024" => 1024,
            _ => 256,
        };
        let name = CString::new(name).unwrap();
        let pointers: Vec<_> = buffers.iter().map(|b| b.0.pointer.as_ptr()).collect();
        // SAFETY: internal callers validate the kernel's shapes and buffer extents. The call is
        // encoder copies parameters and the command buffer retains all bound buffers.
        check(unsafe {
            mmh3_metal_dispatch(
                self.0.0.as_ptr(),
                name.as_ptr(),
                pointers.as_ptr(),
                pointers.len(),
                params.as_ptr().cast(),
                std::mem::size_of_val(params),
                threads,
                group_size,
                groups,
            )
        })
    }
}

enum Storage<'a> {
    Host(Option<&'a [u8]>),
    Scratch,
}

/// Read-only Metal buffers over one memory-mapped `SafeTensors` checkpoint, in file order.
pub(crate) struct MappedFileBuffer {
    parts: Vec<(Range<usize>, NonNull<c_void>)>,
    file: SafeTensors,
    bytes: usize,
    aligned_bytes: usize,
    /// Portion of this mapping's `ALLOCATED` reservation not currently held by live slices.
    extra_reserved: AtomicUsize,
    device: Device,
}

impl MappedFileBuffer {
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn aligned_bytes(&self) -> usize {
        self.aligned_bytes
    }

    /// Index and range of the mapped part covering `offset..offset + bytes`, if it lies in one.
    pub(crate) fn part_containing(
        &self,
        offset: usize,
        bytes: usize,
    ) -> Option<(usize, &Range<usize>)> {
        mapped::containing_part(&self.parts, self.bytes, offset, bytes)
    }

    pub(crate) fn check_open_version(&self) -> Result<()> {
        self.file
            .check_open_version()
            .map_err(|error| Error::new(error.to_string()))
    }

    fn claim_reservation(&self, bytes: usize) -> usize {
        let mut claimed = 0;
        let _ = self
            .extra_reserved
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |extra| {
                let take = extra.min(bytes);
                claimed = take;
                Some(extra - take)
            });
        claimed
    }

    fn return_reservation(&self, bytes: usize) {
        self.extra_reserved.fetch_add(bytes, Ordering::Relaxed);
    }
}

// SAFETY: the pointers refer to immutable Metal buffers on `device`. All calls using or
// releasing them go through the thread-safe native context.
unsafe impl Send for MappedFileBuffer {}
unsafe impl Sync for MappedFileBuffer {}

impl Drop for MappedFileBuffer {
    fn drop(&mut self) {
        let remaining = self.extra_reserved.swap(0, Ordering::Relaxed);
        ALLOCATED.fetch_sub(remaining, Ordering::Relaxed);
        for (_, pointer) in &self.parts {
            // SAFETY: each pointer was retained once by `mmh3_metal_wrap`. In-flight commands
            // retain their own reference, including when a later part could not be wrapped.
            unsafe { mmh3_metal_free(self.device.0.0.as_ptr(), pointer.as_ptr()) }
        }
    }
}

struct Allocation {
    pointer: NonNull<c_void>,
    bytes: usize,
    reserved: usize,
    read_only: bool,
    mapped: Option<Arc<MappedFileBuffer>>,
    device: Device,
}

// SAFETY: a Metal buffer belongs to the context that made it rather than to a thread, and every
// call that encodes work over one, or frees it, goes through that context. So a buffer means the
// same on whichever thread reads it, and a model built from buffers can be kept in one place and
// used from the thread that asks for it. Two threads using one model at the same time would still
// be two runs over one set of scratch buffers, which is what the table that hands models out
// prevents by handing one out at a time.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Some(mapped) = &self.mapped {
            mapped.return_reservation(self.reserved);
        } else {
            ALLOCATED.fetch_sub(self.reserved, Ordering::Relaxed);
        }
        // SAFETY: this is the final Rust buffer owner. Pending commands retain the Metal buffer.
        unsafe { mmh3_metal_free(self.device.0.0.as_ptr(), self.pointer.as_ptr()) }
    }
}

#[derive(Clone)]
pub(crate) struct Buffer(Arc<Allocation>);
impl Buffer {
    /// Copies `bytes` of `source`, `from` bytes in, to `into` bytes into this one.
    pub(crate) fn copy_range(
        &self,
        source: &Buffer,
        from: usize,
        into: usize,
        bytes: usize,
    ) -> Result<()> {
        if self.0.read_only {
            return Err(Error::new(
                "cannot write into a read-only mapped Metal buffer".into(),
            ));
        }
        if from + bytes > source.0.bytes || into + bytes > self.0.bytes {
            return Err(Error::new("a copy outside a buffer".into()));
        }
        self.0.device.run(
            "copy_bytes",
            &[source, self],
            &[bytes as u32, from as u32, into as u32],
            bytes,
            false,
        )
    }

    /// The bytes this buffer holds, which is how a region reaches the host memory a peer reads.
    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>> {
        self.0.device.synchronize()?;
        let mut data = vec![0u8; self.0.bytes];
        // SAFETY: the destination covers the logical buffer. Commands have completed.
        unsafe {
            mmh3_metal_read(
                self.0.pointer.as_ptr(),
                data.as_mut_ptr().cast(),
                self.0.bytes,
            )
        }
        Ok(data)
    }

    pub(crate) fn to_f32(&self) -> Result<Vec<f32>> {
        self.0.device.synchronize()?;
        let mut data = vec![0.0; self.0.bytes / 4];
        // SAFETY: the destination covers the logical buffer. Commands have completed.
        unsafe {
            mmh3_metal_read(
                self.0.pointer.as_ptr(),
                data.as_mut_ptr().cast(),
                self.0.bytes,
            )
        }

        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::{Device, PAGE, Region};

    fn write_region(region: &mut std::sync::Arc<Region>, write: impl Fn(usize) -> u8) {
        let bytes = Region::spare_mut(region).unwrap();
        for (index, byte) in bytes.iter_mut().enumerate() {
            byte.write(write(index));
        }
    }

    #[test]
    fn only_gpu_outputs_can_reuse_storage_still_queued_for_reading() {
        let device = Device::new().unwrap();
        let input = super::ops::Array::from_f32(&device, 1, 64, &[2.0; 64]).unwrap();
        let first = input.add(&input).unwrap();
        let second = first.mul(&input).unwrap();
        drop(first);
        let before = device.stats();
        let upload = super::ops::Array::from_f32(&device, 1, 64, &[9.0; 64]).unwrap();
        let host = device.alloc(256, None).unwrap();
        assert_eq!(device.stats().buffer_reuses, before.buffer_reuses);

        let third = second.add(&upload).unwrap();
        let after = device.stats();
        assert_eq!(after.command_buffers, before.command_buffers);
        assert_eq!(after.buffer_reuses, before.buffer_reuses + 1);
        drop(host);
        assert_eq!(third.to_f32().unwrap(), vec![17.0; 64]);
    }

    /// Memory no device has is the one failure a caller can answer by letting go of something.
    #[test]
    fn an_impossible_allocation_says_it_ran_out_of_memory() {
        let device = Device::new().unwrap();
        let Err(error) = device.alloc(1 << 48, None) else {
            panic!("a device found 256 TB");
        };
        assert!(error.is_out_of_memory(), "{error}");
    }

    /// A region is free to write again once Metal lets go of the buffers over it, and not before.
    #[test]
    fn a_region_is_unused_once_its_buffers_are_gone() {
        let device = Device::new().unwrap();
        let mut region = Region::new(2 * PAGE).unwrap();
        write_region(&mut region, |_| 7);
        let buffer = device.wrap(&region, PAGE, 100).unwrap();
        assert!(
            device.wrap(&region, 100, 100).is_err(),
            "a buffer off a page"
        );
        assert!(
            device.wrap(&region, PAGE, PAGE + 1).is_err(),
            "a buffer past the region"
        );
        assert!(device.wrap(&region, PAGE, usize::MAX).is_err());
        assert!(device.wrap(&region, usize::MAX - PAGE + 1, PAGE).is_err());
        assert!(!Region::unused(&region));
        assert!(Region::spare_mut(&mut region).is_none());
        assert_eq!(buffer.to_bytes().unwrap(), vec![7; 100]);

        drop(buffer);
        device.synchronize().unwrap();
        let start = std::time::Instant::now();
        while !Region::unused(&region) {
            assert!(start.elapsed().as_secs() < 10, "Metal kept the buffer");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(Region::spare_mut(&mut region).is_some());
    }

    #[test]
    fn queued_copies_keep_both_ends_of_a_region_alive() {
        let device = Device::new().unwrap();
        let bytes = PAGE + 37;
        let mut region = Region::new(bytes).unwrap();
        let pattern = |index: usize| (index % 251) as u8;
        write_region(&mut region, pattern);
        let first = device.wrap(&region, 0, PAGE).unwrap();
        let last = device.wrap(&region, PAGE, bytes - PAGE).unwrap();
        drop(region);

        let copy = device.alloc(bytes, None).unwrap();
        copy.copy_range(&first, 0, 0, PAGE).unwrap();
        drop(first);
        copy.copy_range(&last, 0, PAGE, bytes - PAGE).unwrap();
        drop(last);
        let expected: Vec<u8> = (0..bytes).map(pattern).collect();
        assert_eq!(copy.to_bytes().unwrap(), expected);
    }

    /// Zero-length and overflowing layouts are sized or refused without panicking, and a region
    /// is page-aligned before anything writes or reads it.
    #[test]
    fn zero_and_overflowing_regions_are_valid_and_aligned() {
        let mut zero = Region::new(0).unwrap();
        assert_eq!(zero.bytes, PAGE);
        let spare = Region::spare_mut(&mut zero).unwrap();
        assert_eq!(spare.len(), PAGE);
        assert_eq!(spare.as_ptr() as usize % PAGE, 0);

        let mut odd = Region::new(PAGE + 1).unwrap();
        assert_eq!(odd.bytes, 2 * PAGE);
        let spare = Region::spare_mut(&mut odd).unwrap();
        assert_eq!(spare.len(), 2 * PAGE);
        assert_eq!(spare.as_ptr() as usize % PAGE, 0);

        for bytes in [usize::MAX, isize::MAX as usize, usize::MAX - PAGE + 1] {
            let Err(error) = Region::new(bytes) else {
                panic!("a {bytes}-byte region fit in memory");
            };
            assert!(error.is_out_of_memory(), "{error}");
        }
    }

    #[test]
    fn slices_on_either_side_of_a_shared_page_keep_their_buffers_alive() {
        use mmh3_core::safetensors::{SafeTensors, write_f32};

        let path = std::env::temp_dir().join(format!(
            "mmh3-metal-mapped-parts-{}.safetensors",
            std::process::id()
        ));
        let a = vec![1.25; PAGE / 2];
        let b = vec![-34.5; PAGE / 2];
        write_f32(&path, &[("a", &[a.len()], &a), ("b", &[b.len()], &b)], &[]).unwrap();
        let file = SafeTensors::open(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let device = Device::new().unwrap();
        let target = 2 * PAGE;
        let whole = 5 * PAGE;
        assert!(device.wrap_mapped_chunks(&file, target, whole - 1).is_err());
        let tight = device.wrap_mapped_chunks(&file, target, whole).unwrap();
        assert_eq!(tight.parts.len(), 1);
        drop(tight);

        let mapped = device
            .wrap_mapped_chunks(&file, target, whole + PAGE)
            .unwrap();
        assert_eq!(mapped.parts.len(), 2);
        assert_eq!(mapped.aligned_bytes(), whole + PAGE);
        assert!(device.slice(&mapped, 0, file.file_size()).is_err());
        let slice = |name| {
            let t = file.get(name).unwrap();
            device
                .slice(&mapped, file.file_offset(t) as usize, t.byte_count())
                .unwrap()
        };
        let (left, right) = (slice("a"), slice("b"));
        drop(mapped);
        drop(file);
        let as_array = |buffer| {
            super::ops::convert(
                &device,
                buffer,
                1,
                a.len(),
                mmh3_core::safetensors::DType::F32,
            )
            .unwrap()
        };
        let sum = as_array(&left).add(&as_array(&right)).unwrap();
        assert_eq!(sum.to_f32().unwrap(), vec![a[0] + b[0]; a.len()]);
    }

    #[test]
    fn mapped_slices_read_compute_and_validate_bounds() {
        use mmh3_core::safetensors::{SafeTensors, write_f32};

        let path = std::env::temp_dir().join(format!(
            "mmh3-metal-mapped-slice-{}.safetensors",
            std::process::id()
        ));
        struct TempFile(std::path::PathBuf);
        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _guard = TempFile(path.clone());
        let a: Vec<f32> = (0..64).map(|i| i as f32 * 0.5 - 8.0).collect();
        let b: Vec<f32> = (0..64).map(|i| (i % 7) as f32 - 3.0).collect();
        write_f32(&path, &[("a", &[8, 8], &a), ("b", &[8, 8], &b)], &[]).unwrap();
        let file = SafeTensors::open(&path).unwrap();

        let device = Device::new().unwrap();
        let mapped = device.wrap_mapped(&file).unwrap();
        assert!(mapped.bytes() > 0 && mapped.aligned_bytes().is_multiple_of(PAGE));

        let info_a = file.get("a").unwrap();
        let info_b = file.get("b").unwrap();
        let off_a = file.file_offset(info_a) as usize;
        let off_b = file.file_offset(info_b) as usize;
        assert!(off_a.is_multiple_of(4) && off_b.is_multiple_of(4));

        // Reject invalid ranges and cross-device slices.
        assert!(device.slice(&mapped, off_a, 0).is_err());
        assert!(device.slice(&mapped, mapped.bytes(), 4).is_err());
        assert!(device.slice(&mapped, usize::MAX - 3, 4).is_err());
        let other = Device::new().unwrap();
        assert!(other.slice(&mapped, off_a, info_a.byte_count()).is_err());

        let slice_a = device.slice(&mapped, off_a, info_a.byte_count()).unwrap();
        let slice_b = device.slice(&mapped, off_b, info_b.byte_count()).unwrap();
        // Read-only slices must refuse GPU writes through `copy_range`.
        assert!(slice_a.copy_range(&slice_b, 0, 0, 4).is_err());
        // Whole mapped file stays reserved in `ALLOCATED` even after the parent handle drops.
        let aligned = mapped.aligned_bytes();
        assert!(super::allocated_bytes() >= aligned);
        // Drop parent handle early; slices must keep the underlying mapping and reservation alive.
        drop(mapped);
        assert!(super::allocated_bytes() >= aligned);

        assert_eq!(slice_a.to_f32().unwrap(), a);
        assert_eq!(slice_b.to_f32().unwrap(), b);

        // Compute kernel (convert_float) and MPSMatrix matmul over SubBuffer slices.
        let arr_a = super::ops::convert(&device, &slice_a, 8, 8, info_a.dtype).unwrap();
        let arr_b = super::ops::convert(&device, &slice_b, 8, 8, info_b.dtype).unwrap();
        let prod = arr_a.linear(&arr_b).unwrap().to_f32().unwrap();
        for row in 0..8 {
            for col in 0..8 {
                let expected: f32 = (0..8).map(|k| a[row * 8 + k] * b[col * 8 + k]).sum();
                assert!((prod[row * 8 + col] - expected).abs() < 1e-4);
            }
        }

        // Atomic rename replacement over the path must keep the open mapping valid and readable.
        let replacement = std::env::temp_dir().join(format!(
            "mmh3-metal-mapped-slice-repl-{}.safetensors",
            std::process::id()
        ));
        let _repl_guard = TempFile(replacement.clone());
        let c: Vec<f32> = vec![42.0; 64];
        write_f32(&replacement, &[("a", &[8, 8], &c), ("b", &[8, 8], &c)], &[]).unwrap();
        let mapped_rename = device.wrap_mapped(&file).unwrap();
        let slice_rename = device
            .slice(&mapped_rename, off_a, info_a.byte_count())
            .unwrap();
        std::fs::rename(&replacement, &path).unwrap();
        mapped_rename.check_open_version().unwrap();
        assert_eq!(slice_rename.to_f32().unwrap(), a);

        // In-place file mutation (without truncating) must be detected by `check_open_version`.
        let file2 = SafeTensors::open(&path).unwrap();
        let off_a2 = file2.file_offset(file2.get("a").unwrap()) as usize;
        let mapped2 = device.wrap_mapped(&file2).unwrap();
        mapped2.check_open_version().unwrap();
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            f.seek(SeekFrom::Start(off_a2 as u64)).unwrap();
            f.write_all(&[0, 0, 0, 0]).unwrap();
            f.sync_data().unwrap();
        }
        assert!(mapped2.check_open_version().is_err());
    }

    #[test]
    fn biased_views_are_read_only_and_keep_their_region_alive() {
        use mmh3_core::safetensors::DType;

        let device = Device::new().unwrap();
        let mut region = Region::new(2 * PAGE).unwrap();
        let pattern: Vec<u8> = (0..2 * PAGE).map(|index| (index * 29 + 7) as u8).collect();
        write_region(&mut region, |index| pattern[index]);
        let (offset, bytes) = (5, PAGE + 100);
        let bias = offset % PAGE;
        assert!(device.wrap(&region, offset, bytes).is_err());
        let view = device
            .wrap_view(&region, 0, bias, bytes, DType::I8)
            .unwrap();
        assert!(view.0.read_only);
        assert_eq!(view.0.bytes, bytes);
        assert_eq!(view.0.reserved, bias + bytes);
        assert!(!Region::unused(&region), "a live view retains its region");
        let expected = &pattern[offset..offset + bytes];
        assert_eq!(view.to_bytes().unwrap(), expected);
        let values =
            super::ops::convert(&device, &view, 1, bytes, mmh3_core::safetensors::DType::I8)
                .unwrap()
                .to_f32()
                .unwrap();
        assert!(
            values
                .iter()
                .zip(expected)
                .all(|(&value, &byte)| value == (byte as i8) as f32)
        );
        let out = device.alloc(bytes, None).unwrap();
        out.copy_range(&view, 0, 0, bytes).unwrap();
        assert!(view.copy_range(&out, 0, 0, 4).is_err());
        device.synchronize().unwrap();
        assert_eq!(out.to_bytes().unwrap(), expected);
        drop(view);
        drop(out);
        let start = std::time::Instant::now();
        while !Region::unused(&region) {
            assert!(start.elapsed().as_secs() < 10, "Metal kept the region");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        let mut small = Region::new(PAGE).unwrap();
        write_region(&mut small, |_| 3);
        for (offset, bytes) in [
            (0, 0),
            (1, PAGE),
            (PAGE, PAGE + 1),
            (PAGE + 1, 1),
            (usize::MAX, 1),
        ] {
            assert!(
                device
                    .wrap_view(&small, 0, offset, bytes, DType::I8)
                    .is_err(),
                "{offset} {bytes}"
            );
        }
        assert!(device.wrap_view(&small, 8, 8, 16, DType::I8).is_err());
        assert!(
            device
                .wrap_view(&small, 0, 8, usize::MAX, DType::I8)
                .is_err()
        );
        let aligned = device.wrap_view(&small, 0, 0, 100, DType::I8).unwrap();
        assert!(!aligned.0.read_only);
        assert_eq!((aligned.0.bytes, aligned.0.reserved), (100, 100));
        assert_eq!(aligned.to_bytes().unwrap(), vec![3; 100]);
        assert!(
            device
                .wrap_view(&small, 0, 1, PAGE - 1, DType::F32)
                .is_err()
        );
        let edge = device.wrap_view(&small, 0, 8, PAGE - 8, DType::I8).unwrap();
        assert_eq!((edge.0.bytes, edge.0.reserved), (PAGE - 8, PAGE));
        assert_eq!(edge.to_bytes().unwrap(), vec![3; PAGE - 8]);
    }
}
