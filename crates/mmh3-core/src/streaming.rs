//! Weights read from their checkpoints while a model runs, for a device that cannot hold them all.
//!
//! A model is cut into units, a layer or a block each, and the device either keeps a unit or reads
//! it again every time it runs it. A unit is laid out as one region, so that its bytes land in
//! place with one copy, whether that place is a buffer of its own or one of the regions the units
//! read on the way take turns in.
//!
//! Which units a device keeps, the order it gives them up in and how their bytes come off the disk
//! are the same on every backend, so they live here. How the bytes reach the device, and how a
//! backend knows that a region is free again, are its own business.

use crate::direct_file::{DIRECT_ALIGNMENT, DirectFile, PAGE};
use crate::safetensors::{DType, SafeTensors, TensorInfo};
use std::alloc::{Layout, alloc, dealloc};
use std::io;
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

/// Default alignment for tensor allocations, sufficient for each kernel's vector loads.
pub const UNIT_ALIGNMENT: usize = 256;

/// Bytes a reader holds between the file and the unit, for a file that takes only aligned reads.
const STAGING_BYTES: usize = 64 << 20;
/// Threads that read a unit into place. One thread leaves most of the bandwidth of the page cache,
/// and of an SSD that serves several reads at once, unused.
const DEFAULT_READ_THREADS: usize = 8;
/// The most bytes one read into place asks for, so that the threads share a large tensor.
const READ_BYTES: usize = 16 << 20;
/// Pieces closer than this are read in one pass rather than seeking over the gap.
const MERGE_GAP: u64 = 4 << 20;
// Avoid two extra reads for tensors too small to pollute the page cache.
const PAGE_BIAS_MIN_BYTES: usize = 1 << 20;

/// The bytes of one tensor, or of one part of a tensor, in a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    /// Index of the checkpoint in the unit's `Files`.
    pub file: usize,
    /// Offset from the start of the file.
    pub offset: u64,
    pub bytes: usize,
}

/// How the pieces of a tensor are arranged in its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arrangement {
    /// End to end, in order.
    Contiguous,
    /// Rows of `row_bytes` whose first half and second half are interleaved `group` rows at a
    /// time: `group` rows of the first half, then the same rows of the second half. It is the order
    /// in which the CUDA INT8 GEMM wants the SwiGLU gate and up projections.
    InterleavedHalves { row_bytes: usize, group: usize },
}

/// One tensor of a unit and where it sits in the unit's region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitTensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub pieces: Vec<Piece>,
    pub arrangement: Arrangement,
    /// Offset from the start of the unit's region.
    pub offset: usize,
}

impl UnitTensor {
    pub fn bytes(&self) -> usize {
        self.pieces.iter().map(|piece| piece.bytes).sum()
    }

    /// Where byte `position` of the tensor's pieces, taken end to end, lands in the tensor, and how
    /// many bytes from there on follow it without a break.
    fn place(&self, position: usize) -> (usize, usize) {
        match self.arrangement {
            Arrangement::Contiguous => (position, self.bytes() - position),
            Arrangement::InterleavedHalves { row_bytes, group } => {
                let half = self.bytes() / row_bytes / 2;
                let (row, column) = (position / row_bytes, position % row_bytes);
                let (second, row) = (row >= half, row % half);
                let placed = row / group * 2 * group + usize::from(second) * group + row % group;
                let run = (group - row % group) * row_bytes - column;
                (placed * row_bytes + column, run)
            }
        }
    }
}

/// A group of tensors the device keeps or reads again together, such as one block of a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub name: String,
    tensors: Vec<UnitTensor>,
    bytes: usize,
    /// The alignment of each tensor's allocation, before any page offset for its values.
    alignment: usize,
}

impl Unit {
    pub fn new(name: &str) -> Self {
        Self::aligned(name, UNIT_ALIGNMENT)
    }

    /// Align allocations to a multiple of `UNIT_ALIGNMENT`, such as a device page.
    pub fn aligned(name: &str, alignment: usize) -> Self {
        assert!(
            alignment != 0 && alignment.is_multiple_of(UNIT_ALIGNMENT),
            "{name}: an alignment of {alignment} bytes"
        );
        Unit {
            name: name.to_owned(),
            tensors: Vec::new(),
            bytes: 0,
            alignment,
        }
    }

    pub fn tensors(&self) -> &[UnitTensor] {
        &self.tensors
    }

    /// Each allocation's start and the tensor it holds. A prefix before the tensor
    /// can align its reads without changing the alignment of the allocation.
    pub fn allocations(&self) -> impl Iterator<Item = (usize, &UnitTensor)> {
        self.tensors
            .iter()
            .map(|t| (t.offset - t.offset % self.alignment, t))
    }

    pub fn get(&self, name: &str) -> Option<&UnitTensor> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    /// Bytes of the unit's region.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// A compact copy of the selected allocations. Keep any padding within each
    /// allocation so omitting a mapped tensor cannot misalign another one's reads.
    pub fn subset(&self, mut include: impl FnMut(&UnitTensor) -> bool) -> Self {
        let mut subset = Self::aligned(&self.name, self.alignment);
        subset.tensors = self
            .tensors
            .iter()
            .filter(|t| include(t))
            .cloned()
            .collect();
        subset.lay_out();
        subset
    }

    /// Match each eligible tensor's file position within a page, subject to the
    /// device's alignment for its type. Apply after inserting or replacing tensors.
    pub fn align_file_pages(&mut self, required: impl Fn(DType) -> usize) {
        if self.alignment == PAGE {
            for tensor in &mut self.tensors {
                tensor.offset = page_offset(tensor, required(tensor.dtype));
            }
            self.lay_out();
        }
    }

    /// Adds a tensor, or replaces the one of the same name, and lays the unit out again.
    pub fn insert(
        &mut self,
        name: &str,
        dtype: DType,
        shape: Vec<usize>,
        pieces: Vec<Piece>,
        arrangement: Arrangement,
    ) {
        let tensor = UnitTensor {
            name: name.to_owned(),
            dtype,
            shape,
            pieces,
            arrangement,
            offset: 0,
        };
        if let Arrangement::InterleavedHalves { row_bytes, group } = arrangement {
            assert!(
                group
                    .checked_mul(row_bytes)
                    .and_then(|half| half.checked_mul(2))
                    .is_some_and(|pair| pair != 0 && tensor.bytes().is_multiple_of(pair)),
                "{name}: the rows do not split into halves of whole groups"
            );
        }
        match self.tensors.iter_mut().find(|kept| kept.name == name) {
            Some(kept) => *kept = tensor,
            None => self.tensors.push(tensor),
        }
        self.lay_out();
    }

    fn lay_out(&mut self) {
        let alignment = self.alignment;
        let mut offset = 0;
        for tensor in &mut self.tensors {
            tensor.offset = offset + tensor.offset % alignment;
            offset = (tensor.offset + tensor.bytes()).next_multiple_of(alignment);
        }
        self.bytes = offset;
    }
}

// Darwin may cache the rest of a large F_NOCACHE read if either end is unaligned.
// Separate the two partial pages so the body can go straight into the destination.
fn page_body(
    offset: u64,
    address: usize,
    len: usize,
    chunk: usize,
    page: Option<usize>,
) -> std::ops::Range<usize> {
    let Some(page) = page else { return 0..len };
    if address % page != offset as usize % page || !chunk.is_multiple_of(page) {
        return 0..len;
    }
    let start = address.wrapping_neg() % page;
    let body = len.saturating_sub(start) / page * page;
    if body == 0 {
        0..len
    } else {
        start..start + body
    }
}

fn page_offset(tensor: &UnitTensor, alignment: usize) -> usize {
    if tensor.arrangement != Arrangement::Contiguous || tensor.bytes() < PAGE_BIAS_MIN_BYTES {
        return 0;
    }
    if !alignment.is_power_of_two() || alignment > PAGE {
        return 0;
    }
    // A joined matrix can use this layout only when every piece lands at its file offset
    // modulo a page. All pieces of the tensor still share one contiguous device view.
    let bias = tensor.pieces[0].offset as usize % PAGE;
    if !bias.is_multiple_of(alignment) {
        return 0;
    }
    let mut offset = bias;
    for piece in &tensor.pieces {
        if piece.bytes == 0 || piece.offset as usize % PAGE != offset {
            return 0;
        }
        offset = (offset + piece.bytes % PAGE) % PAGE;
    }
    bias
}

/// The checkpoints the pieces of a model's units come from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Files {
    paths: Vec<PathBuf>,
    identities: Vec<u64>,
}

impl Files {
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    pub fn identities(&self) -> &[u64] {
        &self.identities
    }

    /// The piece of `file` that holds `tensor`.
    pub fn piece(&mut self, file: &SafeTensors, tensor: &TensorInfo) -> Piece {
        Piece {
            file: self.index(file),
            offset: file.file_offset(tensor),
            bytes: tensor.byte_count(),
        }
    }

    fn index(&mut self, file: &SafeTensors) -> usize {
        let id = file.local_identity();
        if let Some(index) = self
            .paths
            .iter()
            .zip(&self.identities)
            .position(|(path, &version)| version == id && path == file.path())
        {
            return index;
        }
        self.paths.push(file.path().to_owned());
        self.identities.push(id);
        self.paths.len() - 1
    }
}

/// Host memory aligned for direct reads, uninitialised until a read fills it.
struct AlignedBuffer {
    pointer: *mut MaybeUninit<u8>,
    bytes: usize,
}

impl AlignedBuffer {
    fn new(bytes: usize) -> Self {
        let layout = Layout::from_size_align(bytes, DIRECT_ALIGNMENT).expect("a valid layout");
        // SAFETY: the layout has a non-zero size.
        let pointer = unsafe { alloc(layout) }.cast::<MaybeUninit<u8>>();
        if pointer.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        AlignedBuffer { pointer, bytes }
    }

    fn as_mut_uninit(&mut self) -> &mut [MaybeUninit<u8>] {
        // SAFETY: the allocation holds `bytes` bytes and lives as long as self. Its bytes stay
        // uninitialised until a read fills them, so they are exposed as `MaybeUninit`.
        unsafe { std::slice::from_raw_parts_mut(self.pointer, self.bytes) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.bytes, DIRECT_ALIGNMENT).expect("a valid layout");
        // SAFETY: the pointer came from `alloc` with this layout.
        unsafe { dealloc(self.pointer.cast::<u8>(), layout) };
    }
}

// SAFETY: the buffer is plain memory owned by one reader.
unsafe impl Send for AlignedBuffer {}

struct ReadJob {
    file: usize,
    offset: u64,
    ptr: *mut MaybeUninit<u8>,
    len: usize,
}

// SAFETY: Every ReadJob in a batch points to a disjoint subslice of the caller's
// `&mut [MaybeUninit<u8>]`, and `ReadPool::run` waits until all queued and active jobs finish
// before returning (including on unwind via `InFlightGuard`), so no worker ever accesses memory
// past the borrow's lifetime.
unsafe impl Send for ReadJob {}

struct PoolState {
    queue: Vec<ReadJob>,
    active: usize,
    error: Option<io::Error>,
    shutdown: bool,
}

struct ReadPool {
    shared: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl ReadPool {
    fn new() -> Self {
        let shared = Arc::new((
            Mutex::new(PoolState {
                queue: Vec::new(),
                active: 0,
                error: None,
                shutdown: false,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        Self {
            shared,
            workers: Vec::new(),
        }
    }

    // Grow before publishing the batch so a spawn error never leaves outstanding borrows.
    fn grow(&mut self, files: &Arc<Vec<DirectFile>>, background_threads: usize) -> io::Result<()> {
        while self.workers.len() < background_threads {
            let worker_shared = Arc::clone(&self.shared);
            let worker_files = Arc::clone(files);
            let handle = std::thread::Builder::new()
                .name("unit-reader".to_owned())
                .spawn(move || Self::worker_loop(worker_shared, worker_files))?;
            self.workers.push(handle);
        }
        Ok(())
    }

    fn execute_job(files: &[DirectFile], job: ReadJob) -> io::Result<()> {
        // SAFETY: `ReadPool::run` guarantees the slice is disjoint from all other jobs in the
        // batch and remains uniquely borrowed for the entire duration of active workers.
        let place = unsafe { std::slice::from_raw_parts_mut(job.ptr, job.len) };
        let read = files[job.file].read_uninit_at(job.offset, place)?;
        if read.len() != job.len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the checkpoint is shorter than its header says",
            ));
        }
        Ok(())
    }

    fn worker_loop(shared: Arc<(Mutex<PoolState>, Condvar, Condvar)>, files: Arc<Vec<DirectFile>>) {
        let (lock, work_cv, done_cv) = &*shared;
        loop {
            let job = {
                let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
                loop {
                    if let Some(job) = state.queue.pop() {
                        state.active += 1;
                        break job;
                    }
                    if state.shutdown {
                        return;
                    }
                    state = work_cv.wait(state).unwrap_or_else(PoisonError::into_inner);
                }
            };
            let result = catch_unwind(AssertUnwindSafe(|| Self::execute_job(&files, job)))
                .unwrap_or_else(|_| Err(io::Error::other("a reader thread panicked")));
            let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
            if let Err(error) = result {
                state.queue.clear();
                if state.error.is_none() {
                    state.error = Some(error);
                }
            }
            state.active -= 1;
            if state.active == 0 && state.queue.is_empty() {
                done_cv.notify_one();
            }
        }
    }

    fn run(&mut self, files: &[DirectFile], jobs: Vec<ReadJob>) -> io::Result<()> {
        struct InFlightGuard<'a>(&'a (Mutex<PoolState>, Condvar, Condvar));
        impl Drop for InFlightGuard<'_> {
            fn drop(&mut self) {
                let (lock, _, done_cv) = self.0;
                let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
                state.queue.clear();
                while state.active > 0 {
                    state = done_cv.wait(state).unwrap_or_else(PoisonError::into_inner);
                }
            }
        }

        let (lock, work_cv, done_cv) = &*self.shared;
        {
            let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
            debug_assert!(state.queue.is_empty() && state.active == 0);
            state.queue = jobs;
            state.error = None;
            work_cv.notify_all();
        }
        let _guard = InFlightGuard(&self.shared);
        loop {
            let job = {
                let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
                state.queue.pop()
            };
            let Some(job) = job else {
                break;
            };
            if let Err(error) = Self::execute_job(files, job) {
                let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
                state.queue.clear();
                if state.error.is_none() {
                    state.error = Some(error);
                }
                break;
            }
        }
        let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while state.active > 0 {
            state = done_cv.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        match state.error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        let (lock, work_cv, _) = &*self.shared;
        lock.lock().unwrap_or_else(PoisonError::into_inner).shutdown = true;
        work_cv.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Reads units from their checkpoints with direct reads, so that a unit read at every step leaves
/// nothing in the page cache. Where the files take reads at any offset, a persistent pool of
/// threads reads each tensor straight into its place. A file that takes only aligned reads goes
/// through a staging buffer. The in-place reader honours MMH3_READ_WORKERS, including the calling
/// thread.
pub struct UnitReader {
    files: Arc<Vec<DirectFile>>,
    threads: usize,
    pool: Option<ReadPool>,
    /// Allocated only when some file takes only aligned reads.
    staging: Option<AlignedBuffer>,
}

/// One piece of one tensor of the unit being read.
struct Wanted {
    file: usize,
    offset: u64,
    bytes: usize,
    tensor: usize,
    /// Offset of the piece within the tensor's pieces, taken end to end.
    position: usize,
}

fn reader_threads(value: Option<&std::ffi::OsStr>, available: usize) -> io::Result<usize> {
    let requested = match value {
        None => DEFAULT_READ_THREADS,
        Some(value) => value
            .to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| (1..=64).contains(n))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "MMH3_READ_WORKERS must be between 1 and 64",
                )
            })?,
    };
    Ok(requested.min(available))
}

impl UnitReader {
    pub fn new(files: &Files) -> io::Result<Self> {
        let threads = reader_threads(
            std::env::var_os("MMH3_READ_WORKERS").as_deref(),
            std::thread::available_parallelism().map_or(1, usize::from),
        )?;
        let files: Vec<DirectFile> = files
            .paths
            .iter()
            .zip(&files.identities)
            .map(|(path, &id)| DirectFile::open_version(path, id))
            .collect::<io::Result<_>>()?;
        let staging = files
            .iter()
            .any(DirectFile::is_direct)
            .then(|| AlignedBuffer::new(STAGING_BYTES));
        Ok(UnitReader {
            files: Arc::new(files),
            staging,
            threads,
            pool: None,
        })
    }

    /// Reads `unit` into `destination`, laid out as the unit says. The files are those the reader
    /// was made with, so a unit whose pieces name a file added since needs a new reader.
    pub fn read(&mut self, unit: &Unit, destination: &mut [u8]) -> io::Result<()> {
        // SAFETY: every byte of `destination` is initialised. The read overwrites only tensor
        // bytes, leaving the rest, including padding, untouched and initialised.
        let uninit = unsafe { crate::direct_file::uninit_view(destination) };
        self.read_uninit(unit, uninit)
    }

    /// Reads `unit` into `destination`, laid out as the unit says. On success every byte of every
    /// placed tensor is initialised. Padding between tensors and any unused tail of
    /// `destination` are left untouched. The files are those the reader was made with,
    /// so a unit whose pieces name a file added since needs a new reader.
    pub fn read_uninit(
        &mut self,
        unit: &Unit,
        destination: &mut [MaybeUninit<u8>],
    ) -> io::Result<()> {
        assert!(
            destination.len() >= unit.bytes(),
            "{}: the destination is smaller than the unit",
            unit.name
        );
        for tensor in &unit.tensors {
            let mut end = tensor.offset;
            for piece in &tensor.pieces {
                if piece.file >= self.files.len() {
                    return Err(io::Error::other(format!(
                        "{}: a piece from a file the reader does not have",
                        tensor.name
                    )));
                }
                // An overflowing aligned end could skip a staged read and leave a tensor unwritten.
                if piece
                    .offset
                    .checked_add(piece.bytes as u64)
                    .is_none_or(|n| n > i64::MAX as u64)
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("{}: piece outside the addressable file range", tensor.name),
                    ));
                }
                end = end
                    .checked_add(piece.bytes)
                    .filter(|&n| n <= unit.bytes())
                    .ok_or(io::ErrorKind::InvalidInput)?;
            }
        }
        match self.staging.as_mut() {
            Some(staging) => Self::read_staged(&self.files, staging, unit, destination),
            None => self.read_in_place(unit, destination, READ_BYTES),
        }
    }

    /// Reads each run of bytes that lies end to end in both a file and the unit straight into
    /// `destination`, with several threads, in reads of at most `read_bytes`.
    fn read_in_place(
        &mut self,
        unit: &Unit,
        destination: &mut [MaybeUninit<u8>],
        read_bytes: usize,
    ) -> io::Result<()> {
        // (file, offset in the file, offset in the unit, bytes), joined where they continue.
        let mut runs: Vec<(usize, u64, usize, usize)> = Vec::new();
        for tensor in &unit.tensors {
            let mut position = 0;
            for piece in &tensor.pieces {
                let mut at = 0;
                while at < piece.bytes {
                    let (placed, run) = tensor.place(position + at);
                    let length = run.min(piece.bytes - at);
                    let offset = piece.offset + at as u64;
                    let target = tensor.offset + placed;
                    match runs.last_mut() {
                        Some(last)
                            if last.0 == piece.file
                                && last.1 + last.3 as u64 == offset
                                && last.2 + last.3 == target =>
                        {
                            last.3 += length;
                        }
                        _ => runs.push((piece.file, offset, target, length)),
                    }
                    at += length;
                }
                position += piece.bytes;
            }
        }

        // The runs never overlap in the unit, so each takes its own part of the destination.
        runs.sort_by_key(|run| run.2);
        let page = crate::direct_file::page_aligned_reads();
        let mut reads = Vec::new();
        let mut rest = destination;
        let mut start = 0;
        for (file, offset, target, bytes) in runs {
            let (_, tail) = std::mem::take(&mut rest).split_at_mut(target - start);
            let (place, tail) = tail.split_at_mut(bytes);
            rest = tail;
            start = target + bytes;
            let body = page_body(offset, place.as_ptr() as usize, bytes, read_bytes, page);
            let (head, rest) = place.split_at_mut(body.start);
            let (middle, tail) = rest.split_at_mut(body.len());
            let mut at = offset;
            for chunk in [head, middle, tail]
                .into_iter()
                .flat_map(|part| part.chunks_mut(read_bytes))
            {
                let length = chunk.len();
                reads.push((file, at, chunk));
                at += length as u64;
            }
        }
        // Taken from the end, so the files are read from their starts.
        reads.sort_by_key(|read| std::cmp::Reverse((read.0, read.1)));

        let read = |(file, offset, place): (usize, u64, &mut [MaybeUninit<u8>])| {
            let bytes = place.len();
            let read = self.files[file].read_uninit_at(offset, place)?;
            if read.len() != bytes {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "the checkpoint is shorter than its header says",
                ));
            }
            Ok(())
        };
        let threads = self.threads.min(reads.len());
        if threads <= 1 {
            return reads.into_iter().rev().try_for_each(read);
        }

        let pool = self.pool.get_or_insert_with(ReadPool::new);
        pool.grow(&self.files, threads - 1)?;
        let jobs = reads
            .into_iter()
            .map(|(file, offset, place)| ReadJob {
                file,
                offset,
                ptr: place.as_mut_ptr(),
                len: place.len(),
            })
            .collect();
        pool.run(&self.files, jobs)
    }

    /// Reads aligned ranges covering the pieces into `staging` and copies the pieces from there.
    fn read_staged(
        files: &[DirectFile],
        staging: &mut AlignedBuffer,
        unit: &Unit,
        destination: &mut [MaybeUninit<u8>],
    ) -> io::Result<()> {
        let mut wanted = Vec::new();
        for (index, tensor) in unit.tensors.iter().enumerate() {
            let mut position = 0;
            for piece in &tensor.pieces {
                wanted.push(Wanted {
                    file: piece.file,
                    offset: piece.offset,
                    bytes: piece.bytes,
                    tensor: index,
                    position,
                });
                position += piece.bytes;
            }
        }
        wanted.sort_by_key(|piece| (piece.file, piece.offset));

        // Aligned ranges covering the pieces, merged across small gaps, with the end of the data
        // each one needs and the pieces it covers.
        let alignment = DIRECT_ALIGNMENT as u64;
        let mut ranges: Vec<(usize, u64, u64, u64, std::ops::Range<usize>)> = Vec::new();
        for (index, piece) in wanted.iter().enumerate() {
            let data_end = piece.offset + piece.bytes as u64;
            let start = piece.offset / alignment * alignment;
            let end = data_end.div_ceil(alignment) * alignment;
            match ranges.last_mut() {
                Some(last) if last.0 == piece.file && start <= last.2 + MERGE_GAP => {
                    last.2 = last.2.max(end);
                    last.3 = last.3.max(data_end);
                    last.4.end = index + 1;
                }
                _ => ranges.push((piece.file, start, end, data_end, index..index + 1)),
            }
        }

        for (file, range_start, range_end, data_end, covered) in ranges {
            let mut position = range_start;
            while position < range_end {
                let length = ((range_end - position) as usize).min(staging.bytes);
                let staging = &mut staging.as_mut_uninit()[..length];
                let read = files[file].read_uninit_at(position, &mut *staging)?;
                let chunk_end = position + read.len() as u64;
                // Only the aligned tail past the end of the file may come back short.
                if chunk_end < data_end.min(position + length as u64) {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "the checkpoint is shorter than its header says",
                    ));
                }
                for piece in &wanted[covered.clone()] {
                    let start = piece.offset.max(position);
                    let end = (piece.offset + piece.bytes as u64).min(chunk_end);
                    if start >= end {
                        continue;
                    }
                    let tensor = &unit.tensors[piece.tensor];
                    let mut from = (start - position) as usize;
                    let mut at = piece.position + (start - piece.offset) as usize;
                    let mut left = (end - start) as usize;
                    while left > 0 {
                        let (placed, run) = tensor.place(at);
                        let length = run.min(left);
                        let target = tensor.offset + placed;
                        destination[target..target + length]
                            .write_copy_of_slice(&read[from..from + length]);
                        from += length;
                        at += length;
                        left -= length;
                    }
                }
                position += length as u64;
            }
        }
        Ok(())
    }
}

/// The order in which a device gives up `count` units of the same kind, spread out so that the
/// units it reads on the way have units it keeps between them. A unit read while the ones before it
/// run is a unit the device does not wait for.
pub fn give_up_order(count: usize) -> Vec<usize> {
    let bits = count.next_power_of_two().trailing_zeros();
    (0..count.next_power_of_two())
        .map(|index| match bits {
            0 => 0,
            bits => index.reverse_bits() >> (usize::BITS - bits),
        })
        .filter(|&index| index < count)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn write_checkpoint(path: &Path, tensors: &[(&str, &[u8])]) {
        let mut header = String::from("{");
        let mut offset = 0;
        for (index, (name, bytes)) in tensors.iter().enumerate() {
            if index > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
                bytes.len(),
                offset + bytes.len()
            ));
            offset += bytes.len();
        }
        header.push('}');
        let mut contents = (header.len() as u64).to_le_bytes().to_vec();
        contents.extend_from_slice(header.as_bytes());
        for (_, bytes) in tensors {
            contents.extend_from_slice(bytes);
        }
        std::fs::write(path, contents).unwrap();
    }

    fn as_uninit(buffer: &mut [u8]) -> &mut [MaybeUninit<u8>] {
        // SAFETY: the test readers leave padding untouched and only write initialised bytes.
        unsafe { crate::direct_file::uninit_view(buffer) }
    }

    /// A unit with padding between its tensors and an interleaved matrix, and the bytes each tensor
    /// should hold.
    fn padded_unit(path: &Path) -> (Unit, Vec<u8>, Vec<u8>, Vec<u8>) {
        let first: Vec<u8> = (0..300).map(|index| (index % 251) as u8).collect();
        let second: Vec<u8> = (0..100).map(|index| (index % 7) as u8 + 100).collect();
        let rows: Vec<u8> = (0..32).collect();
        write_checkpoint(
            path,
            &[("first", &first), ("second", &second), ("rows", &rows)],
        );
        let file = SafeTensors::open(path).unwrap();
        let mut files = Files::default();
        let mut unit = Unit::new("layer");
        let piece = |files: &mut Files, name: &str| files.piece(&file, file.get(name).unwrap());
        unit.insert(
            "first",
            DType::U8,
            vec![300],
            vec![piece(&mut files, "first")],
            Arrangement::Contiguous,
        );
        unit.insert(
            "second",
            DType::U8,
            vec![100],
            vec![piece(&mut files, "second")],
            Arrangement::Contiguous,
        );
        unit.insert(
            "rows",
            DType::U8,
            vec![8, 4],
            vec![piece(&mut files, "rows")],
            Arrangement::InterleavedHalves {
                row_bytes: 4,
                group: 2,
            },
        );
        let row = |index: u8| (index * 4..index * 4 + 4).collect::<Vec<u8>>();
        let expected_rows: Vec<u8> = [0, 1, 4, 5, 2, 3, 6, 7].into_iter().flat_map(row).collect();
        (unit, first, second, expected_rows)
    }

    fn padded_readers(path: &Path) -> [(&'static str, UnitReader); 2] {
        [
            (
                "in place",
                UnitReader {
                    files: Arc::new(vec![DirectFile::open_buffered(path).unwrap()]),
                    threads: 4,
                    pool: None,
                    staging: None,
                },
            ),
            (
                "staged",
                UnitReader {
                    files: Arc::new(vec![DirectFile::open(path).unwrap()]),
                    threads: 4,
                    pool: None,
                    staging: Some(AlignedBuffer::new(DIRECT_ALIGNMENT)),
                },
            ),
        ]
    }

    #[test]
    fn an_invalid_file_range_leaves_the_whole_destination_untouched() {
        let path =
            std::env::temp_dir().join(format!("mmh3-streaming-range-{}", std::process::id()));
        let (mut unit, ..) = padded_unit(&path);
        let mut destination = vec![0xa5; unit.bytes()];
        for (name, mut reader) in padded_readers(&path) {
            for offset in [i64::MAX as u64, u64::MAX - 101, u64::MAX] {
                unit.tensors[1].pieces[0].offset = offset;
                let error = reader.read(&unit, &mut destination).unwrap_err();
                assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{name}");
                assert!(destination.iter().all(|&byte| byte == 0xa5), "{name}");
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn staged_and_in_place_reads_preserve_padding_and_recover_after_eof() {
        let path =
            std::env::temp_dir().join(format!("mmh3-streaming-padding-{}", std::process::id()));
        let (unit, first, second, rows) = padded_unit(&path);
        let checkpoint = std::fs::read(&path).unwrap();
        let mut expected = vec![0xa5; unit.bytes() + UNIT_ALIGNMENT];
        let ranges = [("first", first), ("second", second), ("rows", rows)].map(|(name, data)| {
            let tensor = unit.get(name).unwrap();
            let range = tensor.offset..tensor.offset + tensor.bytes();
            expected[range.clone()].copy_from_slice(&data);
            range
        });
        assert!(ranges[0].end < ranges[1].start);
        for (name, mut reader) in padded_readers(&path) {
            let mut fresh = vec![MaybeUninit::uninit(); expected.len()];
            let mut destination = vec![0xa5; expected.len()];
            for attempt in 0..3 {
                if attempt == 2 {
                    std::fs::write(&path, []).unwrap();
                    let error = reader.read_uninit(&unit, &mut fresh).unwrap_err();
                    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof, "{name}");
                    let error = reader.read(&unit, &mut destination).unwrap_err();
                    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof, "{name}");
                    std::fs::write(&path, &checkpoint).unwrap();
                }
                fresh.fill(MaybeUninit::uninit());
                reader.read_uninit(&unit, &mut fresh).unwrap();
                for range in &ranges {
                    // SAFETY: a successful read initialises every tensor byte, but not the padding.
                    let actual = unsafe { fresh[range.clone()].assume_init_ref() };
                    assert_eq!(actual, &expected[range.clone()], "{name}");
                }
                destination.fill(0xa5);
                reader.read(&unit, &mut destination).unwrap();
                assert_eq!(destination, expected, "{name}");
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_reader_never_substitutes_a_replacement_checkpoint() {
        let path = std::env::temp_dir().join(format!("mmh3-plan-{}", std::process::id()));
        let next = path.with_extension("new");
        write_checkpoint(&path, &[("x", &[1, 2, 3, 4])]);
        let file = SafeTensors::open(&path).unwrap();
        let mut files = Files::default();
        let x = file.get("x").unwrap();
        let piece = files.piece(&file, x);
        assert_eq!(piece.file, files.piece(&file, x).file);
        let mut reader = UnitReader::new(&files).unwrap();
        let mut unit = Unit::new("layer");
        unit.insert(
            "x",
            DType::U8,
            vec![4],
            vec![piece],
            Arrangement::Contiguous,
        );

        write_checkpoint(&next, &[("x", &[5, 6, 7, 8])]);
        std::fs::rename(next, &path).unwrap();
        let mut out = vec![0; unit.bytes()];
        reader.read(&unit, &mut out).unwrap();
        assert_eq!(out[..4], [1, 2, 3, 4]);
        assert!(
            matches!(UnitReader::new(&files), Err(e) if e.kind() == io::ErrorKind::InvalidData)
        );

        let newer = SafeTensors::open(&path).unwrap();
        let mut mixed = Files::default();
        let current = mixed.piece(&newer, newer.get("x").unwrap());
        UnitReader::new(&mixed).unwrap();
        let stale = mixed.piece(&file, x);
        assert_ne!(stale.file, current.file);
        assert!(UnitReader::new(&mixed).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn reads_a_unit_into_its_layout() {
        let path = std::env::temp_dir().join(format!("mmh3-streaming-{}", std::process::id()));
        // Two tensors of the same layer, a third one far away, and a matrix of eight rows of four
        // bytes whose halves interleave two rows at a time.
        let first: Vec<u8> = (0..1000).map(|index| (index % 251) as u8).collect();
        let second: Vec<u8> = (0..300).map(|index| (index % 7) as u8 + 100).collect();
        let gap = vec![0u8; 9 << 20];
        let rows: Vec<u8> = (0..32).collect();
        write_checkpoint(
            &path,
            &[
                ("first", &first),
                ("second", &second),
                ("gap", &gap),
                ("rows", &rows),
            ],
        );
        let file = SafeTensors::open(&path).unwrap();
        let mut files = Files::default();
        let mut unit = Unit::new("layer");
        let piece = |files: &mut Files, name: &str| files.piece(&file, file.get(name).unwrap());
        let pieces = vec![piece(&mut files, "second"), piece(&mut files, "first")];
        unit.insert(
            "joined",
            DType::U8,
            vec![1300],
            pieces,
            Arrangement::Contiguous,
        );
        let pieces = vec![piece(&mut files, "rows")];
        unit.insert(
            "rows",
            DType::U8,
            vec![8, 4],
            pieces,
            Arrangement::InterleavedHalves {
                row_bytes: 4,
                group: 2,
            },
        );
        assert_eq!(unit.get("rows").unwrap().offset, 1536);
        assert_eq!(unit.bytes(), 1536 + 256);

        let mut paged = Unit::aligned("layer", 4096);
        for tensor in unit.tensors() {
            paged.insert(
                &tensor.name,
                tensor.dtype,
                tensor.shape.clone(),
                tensor.pieces.clone(),
                tensor.arrangement,
            );
        }
        assert_eq!(paged.get("rows").unwrap().offset, 4096);
        assert_eq!(paged.bytes(), 8192);

        let mut destination = vec![0u8; unit.bytes()];
        UnitReader::new(&files)
            .unwrap()
            .read(&unit, &mut destination)
            .unwrap();
        assert_eq!(&destination[..300], &second[..]);
        assert_eq!(&destination[300..1300], &first[..]);
        let row = |index: u8| (index * 4..index * 4 + 4).collect::<Vec<u8>>();
        let expected: Vec<u8> = [0, 1, 4, 5, 2, 3, 6, 7].into_iter().flat_map(row).collect();
        assert_eq!(&destination[1536..1568], &expected[..]);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn reads_the_same_bytes_in_place_and_staged() {
        let path = std::env::temp_dir().join(format!("mmh3-streaming-ways-{}", std::process::id()));
        let bytes = |count: usize, seed: usize| -> Vec<u8> {
            (0..count)
                .map(|index| (index * seed + index / 256) as u8)
                .collect()
        };
        // Tensors that cross many reads and staging chunks, with a tensor the unit leaves out
        // between them, and rows of 48 bytes whose halves interleave three rows at a time.
        let (first, skipped, second, rows) = (
            bytes(20000, 31),
            bytes(5000, 7),
            bytes(7001, 13),
            bytes(66 * 48, 5),
        );
        write_checkpoint(
            &path,
            &[
                ("first", &first),
                ("skipped", &skipped),
                ("second", &second),
                ("rows", &rows),
            ],
        );
        let file = SafeTensors::open(&path).unwrap();
        let mut files = Files::default();
        let mut unit = Unit::new("layer");
        let piece = |files: &mut Files, name: &str| files.piece(&file, file.get(name).unwrap());
        let pieces = vec![piece(&mut files, "second"), piece(&mut files, "first")];
        unit.insert(
            "joined",
            DType::U8,
            vec![27001],
            pieces,
            Arrangement::Contiguous,
        );
        let pieces = vec![piece(&mut files, "rows")];
        unit.insert(
            "rows",
            DType::U8,
            vec![66, 48],
            pieces,
            Arrangement::InterleavedHalves {
                row_bytes: 48,
                group: 3,
            },
        );

        let mut expected = vec![0u8; unit.bytes()];
        expected[..7001].copy_from_slice(&second);
        expected[7001..27001].copy_from_slice(&first);
        let offset = unit.get("rows").unwrap().offset;
        let row = |index: usize| &rows[index * 48..index * 48 + 48];
        let order = (0..11).flat_map(|group| {
            let first_half = group * 3..group * 3 + 3;
            first_half.clone().chain(first_half.map(|row| row + 33))
        });
        for (placed, index) in order.enumerate() {
            expected[offset + placed * 48..offset + placed * 48 + 48].copy_from_slice(row(index));
        }

        let reader = UnitReader::new(&files).unwrap();
        // Reads in place need a file that takes reads at any offset, which a direct one may not.
        for threads in [1, 2, 8] {
            let mut buffered = UnitReader {
                files: Arc::new(vec![DirectFile::open_buffered(&path).unwrap()]),
                threads,
                pool: None,
                staging: None,
            };
            for read_bytes in [READ_BYTES, 1000, 1000] {
                let mut destination = vec![0u8; unit.bytes()];
                buffered
                    .read_in_place(&unit, as_uninit(&mut destination), read_bytes)
                    .unwrap();
                assert!(
                    destination == expected,
                    "{threads} readers, reads of {read_bytes}"
                );
            }
        }
        for staging_bytes in [STAGING_BYTES, DIRECT_ALIGNMENT] {
            let mut destination = vec![0u8; unit.bytes()];
            let mut staging = AlignedBuffer::new(staging_bytes);
            UnitReader::read_staged(
                &reader.files,
                &mut staging,
                &unit,
                as_uninit(&mut destination),
            )
            .unwrap();
            assert!(destination == expected, "staged through {staging_bytes}");
        }
        let saved = std::fs::read(&path).unwrap();
        for threads in [1, 2, 8] {
            let mut buffered = UnitReader {
                files: Arc::new(vec![DirectFile::open_buffered(&path).unwrap()]),
                threads,
                pool: None,
                staging: None,
            };
            // Warm the persistent pool, fail on a truncated file, restore, and reuse the pool.
            let mut destination = vec![0u8; unit.bytes()];
            buffered
                .read_in_place(&unit, as_uninit(&mut destination), 1000)
                .unwrap();
            assert!(destination == expected);

            let truncated = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            truncated.set_len(0).unwrap();
            let error = buffered
                .read_in_place(&unit, as_uninit(&mut destination), 1000)
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);

            std::fs::write(&path, &saved).unwrap();
            destination.fill(0);
            buffered
                .read_in_place(&unit, as_uninit(&mut destination), 1000)
                .unwrap();
            assert!(destination == expected, "{threads} readers after error");
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn pool_grows_lazily_to_each_batch_and_keeps_its_high_water_mark() {
        let path = std::env::temp_dir().join(format!("mmh3-streaming-grow-{}", std::process::id()));
        let bytes: Vec<u8> = (0..8192).map(|index| (index % 251) as u8).collect();
        write_checkpoint(&path, &[("bytes", &bytes)]);
        let file = SafeTensors::open(&path).unwrap();
        let mut files = Files::default();
        let piece = files.piece(&file, file.get("bytes").unwrap());
        let mut unit = Unit::new("layer");
        unit.insert(
            "bytes",
            DType::U8,
            vec![bytes.len()],
            vec![piece],
            Arrangement::Contiguous,
        );
        let mut reader = UnitReader {
            files: Arc::new(vec![DirectFile::open_buffered(&path).unwrap()]),
            threads: 8,
            pool: None,
            staging: None,
        };
        for (read_bytes, expected_workers) in [(4096, 1), (1024, 7), (3000, 7)] {
            let mut destination = vec![0u8; unit.bytes()];
            reader
                .read_in_place(&unit, as_uninit(&mut destination), read_bytes)
                .unwrap();
            assert_eq!(&destination[..bytes.len()], &bytes[..]);
            assert_eq!(
                reader.pool.as_ref().unwrap().workers.len(),
                expected_workers,
                "reads of {read_bytes} bytes"
            );
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn worker_panic_surfaces_as_io_error_without_hanging() {
        let files = Arc::new(Vec::<DirectFile>::new());
        let mut pool = ReadPool::new();
        pool.grow(&files, 1).unwrap();
        let mut buf = [MaybeUninit::<u8>::new(0); 4];
        // Push one out-of-range file job directly onto the pool queue and park the caller until
        // the background worker runs it and unwinds, proving worker_loop recovers cleanly.
        let (lock, work_cv, done_cv) = &*pool.shared;
        {
            let mut state = lock.lock().unwrap();
            state.queue.push(ReadJob {
                file: 99,
                offset: 0,
                ptr: buf.as_mut_ptr(),
                len: buf.len(),
            });
            work_cv.notify_all();
        }
        let mut state = lock.lock().unwrap();
        while !state.queue.is_empty() || state.active > 0 {
            state = done_cv.wait(state).unwrap();
        }
        let err = state
            .error
            .take()
            .expect("worker panic must record an error");
        assert!(err.to_string().contains("panicked"));
        drop(state);
        // The pool remains usable for an empty follow-up batch and shuts down cleanly on drop.
        pool.run(&files, Vec::new()).unwrap();
    }

    #[test]
    fn reader_count_is_bounded_by_available_cpus() {
        let limit = |s: &str| reader_threads(Some(s.as_ref()), 16);
        assert_eq!(reader_threads(None, 16).unwrap(), 8);
        assert_eq!(reader_threads(None, 2).unwrap(), 2);
        assert_eq!(limit("1").unwrap(), 1);
        assert_eq!(limit("2").unwrap(), 2);
        assert_eq!(limit("64").unwrap(), 16);
        assert_eq!(reader_threads(Some("64".as_ref()), 128).unwrap(), 64);
        for invalid in ["", "-1", "0", "65", "1.5"] {
            assert_eq!(
                limit(invalid).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
    }

    #[test]
    fn gives_up_units_spread_out() {
        for count in [0, 1, 2, 3, 7, 50, 64] {
            let mut order = give_up_order(count);
            assert_eq!(order.len(), count);
            order.sort_unstable();
            assert!(order.iter().copied().eq(0..count));
        }
        let order = give_up_order(50);
        assert_eq!(&order[..4], &[0, 32, 16, 48]);
        // Any first few units given up are at least a few units apart.
        let mut first: Vec<usize> = order[..6].to_vec();
        first.sort_unstable();
        assert!(first.windows(2).all(|pair| pair[1] - pair[0] >= 4));
    }

    #[test]
    fn only_matching_pages_split_into_edges_and_an_aligned_body() {
        let n = 3 * PAGE + 1;
        let body = |at, to, len| page_body(at, to, len, READ_BYTES, Some(PAGE));
        assert_eq!(body(0, PAGE, n), 0..3 * PAGE);
        assert_eq!(body(8, PAGE + 8, n), PAGE - 8..3 * PAGE - 8);
        assert_eq!(body(8, 8, PAGE), 0..PAGE);
        assert_eq!(body(8, 0, n), 0..n);
        assert_eq!(page_body(8, 8, n, PAGE - 1, Some(PAGE)), 0..n);
        assert_eq!(page_body(8, 8, n, READ_BYTES, None), 0..n);
    }

    #[test]
    fn page_biased_reads_cover_non_page_offsets_with_edges() {
        const BIAS: usize = 8536;
        let path = std::env::temp_dir().join(format!("mmh3-file-pages-{}", std::process::id()));
        let bytes = PAGE_BIAS_MIN_BYTES + 2 * PAGE + 123;
        let file_offset = 3 * PAGE + BIAS;
        let end = file_offset + bytes;
        let contents: Vec<u8> = (0..end.next_multiple_of(PAGE))
            .map(|index| (index * 37 + index / 251) as u8)
            .collect();
        let mut input = std::fs::File::create_new(&path).unwrap();
        std::io::Write::write_all(&mut input, &contents).unwrap();
        let files = Files {
            paths: vec![path.clone()],
            identities: vec![crate::mapped_file::identity_of(&input.metadata().unwrap())],
        };
        let mut reader = UnitReader::new(&files).unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut unit = Unit::aligned("layer", PAGE);
        unit.insert(
            "big",
            DType::U8,
            vec![bytes],
            vec![Piece {
                file: 0,
                offset: file_offset as u64,
                bytes,
            }],
            Arrangement::Contiguous,
        );
        unit.align_file_pages(|_| 8);
        let tensor = unit.get("big").unwrap();
        assert_eq!(tensor.offset, BIAS);
        assert_eq!(unit.bytes(), (BIAS + bytes).next_multiple_of(PAGE));
        let mut storage = vec![0; unit.bytes() + PAGE];
        let start = storage.as_ptr().addr().wrapping_neg() % PAGE;
        for shift in [0, 1] {
            let at = start + shift;
            let out = &mut storage[at..at + unit.bytes()];
            out.fill(0);
            reader.read(&unit, out).unwrap();
            assert_eq!(&out[BIAS..BIAS + bytes], &contents[file_offset..end]);
        }
        input.set_len((end / PAGE * PAGE) as u64).unwrap();
        let error = reader.read(&unit, &mut storage[start..]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn contiguous_pieces_must_agree_on_the_page_offset() {
        const BIAS: usize = 8536;
        const BIG: usize = PAGE_BIAS_MIN_BYTES;
        let mut unit = Unit::aligned("layer", PAGE);
        let piece = |offset, bytes| Piece {
            file: 0,
            offset,
            bytes,
        };
        let add = |unit: &mut Unit, name, pieces: Vec<Piece>, order| {
            let bytes = pieces.iter().map(|p| p.bytes).sum();
            unit.insert(name, DType::I8, vec![bytes], pieces, order);
        };
        let contiguous = Arrangement::Contiguous;
        let joined = vec![piece(BIAS as u64, BIG), piece((BIAS + 3 * BIG) as u64, BIG)];
        add(&mut unit, "joined", joined.clone(), contiguous);
        add(
            &mut unit,
            "uneven",
            vec![joined[0].clone(), piece(0, BIG)],
            contiguous,
        );
        add(&mut unit, "odd", vec![piece(1, BIG)], contiguous);
        add(&mut unit, "small", vec![piece(8, 12)], contiguous);
        add(
            &mut unit,
            "split",
            joined,
            Arrangement::InterleavedHalves {
                row_bytes: 32,
                group: 8,
            },
        );
        unit.align_file_pages(|_| 8);
        assert_eq!(unit.get("joined").unwrap().offset, BIAS);
        let mut next = 0;
        for (base, tensor) in unit.allocations() {
            assert_eq!(base, next);
            next = (tensor.offset + tensor.bytes()).next_multiple_of(PAGE);
        }
        assert_eq!(next, unit.bytes());
        for name in ["uneven", "odd", "small", "split"] {
            assert_eq!(unit.get(name).unwrap().offset % PAGE, 0, "{name}");
        }
        add(&mut unit, "odd", vec![piece(8, BIG)], contiguous);
        unit.align_file_pages(|_| 8);
        assert_eq!(unit.get("joined").unwrap().offset, BIAS);
        assert_eq!(unit.get("odd").unwrap().offset % PAGE, 8);
    }

    #[test]
    fn page_alignment_policy_is_typed_and_survives_layout_changes() {
        const BIG: usize = PAGE_BIAS_MIN_BYTES;
        let permitted = |dtype: DType| match dtype {
            DType::I8 => 1,
            DType::F32 => 8,
            DType::BF16 => 3,
            _ => 0,
        };
        let piece = |bias: usize| Piece {
            file: 0,
            offset: (3 * PAGE + bias) as u64,
            bytes: BIG,
        };
        let add = |unit: &mut Unit, name: &str, dtype: DType, bias: usize| {
            unit.insert(
                name,
                dtype,
                vec![BIG],
                vec![piece(bias)],
                Arrangement::Contiguous,
            );
        };
        let mut unit = Unit::aligned("layer", PAGE);
        add(&mut unit, "i8", DType::I8, 5);
        add(&mut unit, "f32", DType::F32, 5);
        add(&mut unit, "bf16", DType::BF16, 8);
        add(&mut unit, "u8", DType::U8, 8);
        unit.align_file_pages(permitted);
        for (name, bias) in [("i8", 5), ("f32", 0), ("bf16", 0), ("u8", 0)] {
            assert_eq!(unit.get(name).unwrap().offset % PAGE, bias, "{name}");
        }
        let subset = unit.subset(|t| t.name == "i8");
        assert_eq!(subset.get("i8").unwrap().offset % PAGE, 5);
        add(&mut unit, "i8", DType::I8, 7);
        unit.align_file_pages(permitted);
        assert_eq!(unit.get("i8").unwrap().offset % PAGE, 7);
        add(&mut unit, "i8", DType::F32, 8);
        unit.align_file_pages(permitted);
        assert_eq!(unit.get("i8").unwrap().offset % PAGE, 8);
        let mut smaller = Unit::aligned("smaller", 4096);
        add(&mut smaller, "i8", DType::I8, 5);
        smaller.align_file_pages(permitted);
        assert_eq!(smaller.get("i8").unwrap().offset, 0);
    }
}
