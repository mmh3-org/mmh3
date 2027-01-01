//! The units of a model's weights that a Mac reads again each time it runs them, when the share of
//! memory the GPU may fill cannot hold them all. `mmh3_core::streaming` says what a unit is and
//! holds what the backends share: the layouts, the reads from the disk and the order units are
//! given up in.
//!
//! The GPU reads the host's memory, so a unit needs no copy at all: a thread of its own reads it
//! from the disk into a region of pages, and its tensors become buffers over that region where
//! they lie. A unit read on the way lands in one of a few regions that the units take turns in,
//! while the ones before it run. A region is read into again only once Metal has let go of every
//! buffer over it, which is after the last command that reads them completes. A unit kept back
//! has a region of its own, read the first time a call runs it, so that its read overlaps the work
//! before it as a unit read on the way does.
//!
//! Metal does not refuse memory past the GPU's share: it pages. So a model decides from what the
//! device says it has left whether a whole checkpoint fits, and keeps back units only within it.

use crate::mapped::{
    MIN_MAPPED_FILE_BYTES, MappingDecisionInput, advice_spans, claim_advice, mmap_enabled,
    should_map_file, tensor_can_map,
};
use crate::model::{Loaded, Weight, Weights};
use crate::{Error, MappedFileBuffer, PAGE, Region, Result, free_bytes, memory_budget};
use mmh3_core::safetensors::{SafeTensors, TensorInfo};
use mmh3_core::streaming::{Arrangement, Files, Piece, Unit, UnitReader, UnitTensor};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Memory a model leaves free beside what it keeps and what its calls compute in.
const HEADROOM: usize = 1 << 30;
/// The regions units read on the way take turns in: one the GPU reads, one ready for it, and one
/// the reader fills.
const REGIONS: usize = 3;
/// Aim for a block's worth of pages per buffer, so first use need not fault in later blocks.
const MAPPED_BLOCK_BYTES: usize = 256 << 20;
/// How long a unit waits for Metal to let go of a region after the work over it has completed.
const RELEASE_TIMEOUT: Duration = Duration::from_secs(10);
/// Darwin's `F_RDADVISE`, which prefetches a file range into the page cache.
const F_RDADVISE: i32 = 44;

unsafe extern "C" {
    fn fcntl(descriptor: i32, command: i32, ...) -> i32;
}

/// Darwin's `struct radvisory`, the argument to `F_RDADVISE`.
#[repr(C)]
struct Radvisory {
    ra_offset: i64,
    ra_count: i32,
}

struct MappedHint {
    checkpoint: SafeTensors,
    range: Range<usize>,
}

/// Metal can fault in an entire mapped buffer when the GPU first reads it.
pub(crate) fn advise_mapping(file: &SafeTensors, bytes: Range<usize>) {
    let fd = file.reader().as_raw_fd();
    for range in advice_spans(bytes) {
        let advice = Radvisory {
            ra_offset: range.start as i64,
            ra_count: range.len() as i32,
        };
        // SAFETY: `F_RDADVISE` only reads the live `Radvisory` through the descriptor the
        // checkpoint keeps open. A file system refusing advice changes nothing else.
        let _ = unsafe { fcntl(fd, F_RDADVISE, &advice as *const Radvisory) };
    }
}

/// Metal can wrap an allocation directly when it starts on a page boundary.
pub(crate) fn unit(name: &str) -> Unit {
    Unit::aligned(name, PAGE)
}

pub(crate) fn read_unit(files: &Files, unit: &Unit) -> Result<Arc<Region>> {
    let mut region = Region::new(unit.bytes())?;
    UnitReader::new(files)?.read_uninit(
        unit,
        Region::spare_mut(&mut region).expect("nothing else holds a new region"),
    )?;
    Ok(region)
}

fn align_reads(unit: &mut Unit) {
    if mmh3_core::direct_file::page_aligned_reads().is_some() {
        unit.align_file_pages(crate::mapped::required_alignment);
    }
}

/// Whether `bytes` more fit in the GPU's share of memory beside the headroom.
pub(crate) fn fits(bytes: usize) -> Result<bool> {
    Ok(free_bytes()? >= bytes.saturating_add(HEADROOM))
}

pub(crate) fn checked_elements(shape: &[usize]) -> Option<usize> {
    shape
        .iter()
        .try_fold(1usize, |total, &dimension| total.checked_mul(dimension))
}

/// A failure to read a unit, which says what it could not read.
fn read_error(error: impl std::fmt::Display) -> Error {
    Error::new(format!("reading weights: {error}"))
}

enum ReadJob {
    Region(Unit, Arc<Region>),
    Mapped {
        fallback: Option<(Unit, Arc<Region>)>,
        hints: Vec<MappedHint>,
    },
}

enum ReadyUnit {
    Region(Arc<Region>),
    Mapped {
        fallback: Option<(Unit, Arc<Region>)>,
    },
}

impl ReadJob {
    fn run(self, reader: &mut UnitReader) -> std::result::Result<ReadyUnit, String> {
        let mut fill = |(unit, mut region): (Unit, Arc<Region>)| {
            let bytes = Region::spare_mut(&mut region)
                .ok_or_else(|| format!("{}: its region is still in use", unit.name))?;
            reader
                .read_uninit(&unit, bytes)
                .map_err(|error| error.to_string())?;
            Ok::<_, String>((unit, region))
        };
        match self {
            Self::Region(unit, region) => {
                let (_, filled) = fill((unit, region))?;
                Ok(ReadyUnit::Region(filled))
            }
            Self::Mapped { fallback, hints } => {
                // Only new loads need advice. Retained weights may be reused on every step.
                for hint in &hints {
                    advise_mapping(&hint.checkpoint, hint.range.clone());
                }
                Ok(ReadyUnit::Mapped {
                    fallback: fallback.map(fill).transpose()?,
                })
            }
        }
    }
}

/// The thread that reads units (or unaligned fallback tensors) into regions.
struct Loader {
    requests: Option<Sender<ReadJob>>,
    answers: Receiver<std::result::Result<ReadyUnit, String>>,
    thread: Option<JoinHandle<()>>,
}

impl Loader {
    fn start(files: &Files) -> Result<Self> {
        let mut reader = UnitReader::new(files).map_err(read_error)?;
        let (requests, received) = channel::<ReadJob>();
        let (answer, answers) = channel();
        let thread = std::thread::Builder::new()
            .name("weights".to_owned())
            .spawn(move || {
                for job in received {
                    let result = job.run(&mut reader);
                    if answer.send(result).is_err() {
                        break;
                    }
                }
            })
            .map_err(|error| Error::new(format!("starting the weight reader: {error}")))?;
        Ok(Loader {
            requests: Some(requests),
            answers,
            thread: Some(thread),
        })
    }

    fn send(&self, job: ReadJob) -> Result<()> {
        self.requests
            .as_ref()
            .expect("the requests close only on drop")
            .send(job)
            .map_err(|_| Error::new("the weight reader stopped".into()))
    }

    /// Waits for the oldest unit asked for and not answered yet.
    fn answer(&self) -> Result<ReadyUnit> {
        match self.answers.recv() {
            Ok(Ok(ready)) => Ok(ready),
            Ok(Err(error)) => Err(read_error(error)),
            Err(_) => Err(Error::new("the weight reader stopped".into())),
        }
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        self.requests = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// A rank may change between sessions. Keep its projections in separate regions
/// so changing the head range need not read the rest of each block again.
struct Projections {
    first: usize,
    full: Vec<Unit>,
    // A whole block retained from a previous session can supply any range
    // until eviction. Both parts still refer to the same original region.
    joined: Vec<bool>,
    rows: Option<[Range<usize>; 3]>,
}

fn copy_tensor(dest: &mut Unit, t: &UnitTensor) {
    dest.insert(
        &t.name,
        t.dtype,
        t.shape.clone(),
        t.pieces.clone(),
        t.arrangement,
    );
}

fn copy_rows(dest: &mut Unit, t: &UnitTensor, rows: &[Range<usize>; 3]) -> Result<()> {
    let [source] = &t.pieces[..] else {
        return Err(Error::new(format!("{}: expected a single source", t.name)));
    };
    let count = t.shape.first().copied().unwrap_or(0);
    if count == 0
        || !source.bytes.is_multiple_of(count)
        || t.arrangement != Arrangement::Contiguous
        || rows.iter().any(|row| row.is_empty() || row.end > count)
    {
        return Err(Error::new(format!("{}: invalid projection rows", t.name)));
    }
    let stride = source.bytes / count;
    let mut shape = t.shape.clone();
    shape[0] = rows.iter().map(Range::len).sum();
    let pieces = rows
        .iter()
        .map(|row| Piece {
            file: source.file,
            offset: source.offset + (row.start * stride) as u64,
            bytes: row.len() * stride,
        })
        .collect();
    dest.insert(&t.name, t.dtype, shape, pieces, t.arrangement);
    Ok(())
}

/// The units of one model, which of them stay on the device, and the thread that reads the rest.
pub(crate) struct Stream {
    /// What the units are, for the line that says how many are kept, such as "DiT blocks".
    what: &'static str,
    files: Files,
    units: Vec<Unit>,
    projections: Option<Projections>,
    /// The order in which the units are given up.
    give_up: Vec<usize>,
    kept: Vec<bool>,
    /// Which of the units kept back are on the device yet.
    loaded: Vec<bool>,
    /// Which loaded units are backed by zero-copy slices of `mapped`.
    sliced: Vec<bool>,
    /// Whole-file read-only `bytesNoCopy` buffers active when every unit fits in memory.
    mapped: Vec<Option<Arc<MappedFileBuffer>>>,
    /// Minimum checkpoint byte length to wrap zero-copy (configurable in tests).
    min_mapped_bytes: usize,
    /// The memory a call computes in that the kept units were chosen beside, once they were.
    settled: Option<usize>,
    rank: Option<RankShare>,
    loader: Option<Loader>,
    /// The regions units read on the way take turns in, which nothing holds.
    spare: Vec<Arc<Region>>,
    /// Those whose units have run, until Metal lets go of the buffers over them.
    used: VecDeque<Arc<Region>>,
    /// How many of them there are, wherever they are.
    regions: usize,
    /// Whether units may be kept back at all.
    keeps: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct RankShare {
    pub slots: usize,
    pub fixed: usize,
}

fn rank_room(free: usize, held: usize, budget: usize, rank: Option<RankShare>) -> (usize, bool) {
    let Some(RankShare { slots, fixed }) = rank else {
        return (free.saturating_add(held), false);
    };
    // Every sibling can see the same free bytes. Only this rank can reuse its own
    // blocks, and even a warm rank must leave the others their share of the device.
    let available = (free / slots).saturating_add(held);
    let share = (budget / slots).saturating_sub(fixed);
    (available.min(share), available >= share)
}

/// A unit tensor backed directly by a mapped checkpoint buffer.
struct MappedTensor<'a> {
    buffer: &'a Arc<MappedFileBuffer>,
    file: usize,
    offset: usize,
    bytes: usize,
}

impl Stream {
    /// `units` in the order a call runs them, none of them on the device yet. `give_up` is the
    /// order in which they go when there is not the room for all of them.
    pub(crate) fn new(
        what: &'static str,
        files: Files,
        mut units: Vec<Unit>,
        give_up: Vec<usize>,
    ) -> Self {
        assert_eq!(give_up.len(), units.len(), "every unit has a place to go");
        for unit in &mut units {
            align_reads(unit);
        }
        Stream {
            what,
            files,
            kept: vec![false; units.len()],
            loaded: vec![false; units.len()],
            sliced: vec![false; units.len()],
            mapped: Vec::new(),
            min_mapped_bytes: MIN_MAPPED_FILE_BYTES,
            units,
            projections: None,
            give_up,
            settled: None,
            rank: None,
            loader: None,
            spare: Vec::new(),
            used: VecDeque::new(),
            regions: 0,
            keeps: true,
        }
    }

    /// Even a LoRA that replaces no tensors needs room beside the blocks kept by the last run.
    /// Plan again after its weights are in place and any patch has changed the units.
    pub(crate) fn before_adapter(&mut self, weights: &Weights) {
        self.kept.fill(false);
        self.unload_unkept(weights);
        self.mapped.clear();
        self.settled = None;
        self.loader = None;
        self.clear_regions();
        if let Some(plan) = self.projections.take() {
            self.units.truncate(plan.first);
            self.units.extend(plan.full);
            self.loaded.truncate(self.units.len());
            self.sliced.truncate(self.units.len());
            self.kept.truncate(self.units.len());
        }
    }

    pub(crate) fn insert(
        &mut self,
        index: usize,
        name: &str,
        file: &SafeTensors,
        info: &TensorInfo,
    ) {
        let piece = self.files.piece(file, info);
        self.units[index].insert(
            name,
            info.dtype,
            info.shape.clone(),
            vec![piece],
            Arrangement::Contiguous,
        );
        align_reads(&mut self.units[index]);
    }

    pub(crate) fn select_rows(
        &mut self,
        weights: &Weights,
        first: usize,
        rows: Option<[Range<usize>; 3]>,
        applies: impl Fn(&UnitTensor) -> bool,
    ) -> Result<()> {
        if self.projections.as_ref().and_then(|p| p.rows.as_ref()) == rows.as_ref() {
            return Ok(());
        }
        let count = self.give_up.len();
        let full = match &self.projections {
            Some(p) => &p.full[..],
            None => &self.units[first..],
        };
        let mut extra = Vec::with_capacity(full.len());
        for block in full {
            let mut projection = unit(&block.name);
            for tensor in block.tensors().iter().filter(|t| applies(t)) {
                if let Some(keep) = &rows {
                    copy_rows(&mut projection, tensor, keep)?;
                } else {
                    copy_tensor(&mut projection, tensor);
                }
            }
            if projection.bytes() == 0 || projection.tensors().len() == block.tensors().len() {
                return Err(Error::new(format!(
                    "{}: expected a projection and block weights",
                    block.name
                )));
            }
            align_reads(&mut projection);
            extra.push(projection);
        }
        if let Some(plan) = &mut self.projections {
            plan.rows = rows;
            self.kept[count..].copy_from_slice(&plan.joined);
            self.unload_unkept(weights);
            self.units.truncate(count);
        } else {
            let full = self.units.split_off(first);
            for block in &full {
                self.units.push(block.subset(|t| !applies(t)));
            }
            let joined = self.loaded[first..].to_vec();
            let joined_sliced = self.sliced[first..].to_vec();
            self.kept.extend_from_slice(&joined);
            self.loaded.extend_from_slice(&joined);
            self.sliced.extend_from_slice(&joined_sliced);
            self.projections = Some(Projections {
                first,
                full,
                joined,
                rows,
            });
        }
        self.units.extend(extra);
        self.clear_regions();
        self.settled = None;
        Ok(())
    }

    fn parts(&self, index: usize) -> impl Iterator<Item = usize> + use<> {
        let extra = self
            .projections
            .as_ref()
            .and_then(|p| index.checked_sub(p.first))
            .map(|i| self.give_up.len() + i);
        std::iter::once(index).chain(extra)
    }

    /// Keeps no unit back, for a model that runs once: it reads each unit once either way, and a
    /// unit kept back only holds memory that the model after it wants.
    pub(crate) fn keep_none(&mut self) {
        self.keeps = false;
        self.settled = None;
    }

    fn clear_regions(&mut self) {
        self.spare.clear();
        self.used.clear();
        self.regions = 0;
    }

    fn unload_unkept(&mut self, weights: &Weights) {
        for (((unit, &kept), loaded), sliced) in self
            .units
            .iter()
            .zip(&self.kept)
            .zip(&mut self.loaded)
            .zip(&mut self.sliced)
        {
            if *loaded && !kept {
                weights.unload_unit(unit.tensors().iter().map(|tensor| tensor.name.as_str()));
                *loaded = false;
                *sliced = false;
            }
        }
        if let Some(plan) = &mut self.projections {
            for (joined, &loaded) in plan.joined.iter_mut().zip(&self.loaded[plan.first..]) {
                *joined &= loaded;
            }
        }
    }

    fn drop_mapped(&mut self, weights: &Weights) {
        if self.mapped.is_empty() && !self.sliced.iter().any(|&s| s) {
            return;
        }
        self.mapped.clear();
        for ((unit, loaded), sliced) in self
            .units
            .iter()
            .zip(&mut self.loaded)
            .zip(&mut self.sliced)
        {
            if *loaded && *sliced {
                weights.unload_unit(unit.tensors().iter().map(|tensor| tensor.name.as_str()));
                *loaded = false;
                *sliced = false;
            }
        }
        if let Some(plan) = &mut self.projections {
            for (joined, &loaded) in plan.joined.iter_mut().zip(&self.loaded[plan.first..]) {
                *joined &= loaded;
            }
        }
    }

    fn mapped_tensor(&self, tensor: &UnitTensor) -> Option<MappedTensor<'_>> {
        let piece = tensor.pieces.first()?;
        let buffer = self.mapped.get(piece.file)?.as_ref()?;
        let (offset, bytes) = tensor_can_map(
            tensor.dtype,
            tensor.arrangement,
            &tensor.pieces,
            piece.file,
            buffer.bytes(),
        )?;
        Some(MappedTensor {
            buffer,
            file: piece.file,
            offset,
            bytes,
        })
    }

    fn check_mapped_versions(&self) -> Result<()> {
        for mf in self.mapped.iter().flatten() {
            mf.check_open_version()?;
        }
        Ok(())
    }

    /// Bytes of `Region` storage held by or still needed for unit `index`, assuming existing
    /// mappings plus an optional `candidate` `(file_index, file_len)`.
    fn non_mapped_unit_bytes(
        &self,
        weights: &Weights,
        index: usize,
        candidate: Option<(usize, usize)>,
    ) -> usize {
        let Some(unit) = self.charged(index) else {
            return 0;
        };
        // A mapping added after a unit was loaded cannot replace its existing buffers.
        if self.loaded[index] {
            return unit
                .tensors()
                .iter()
                .filter_map(|t| weights.region_reservation(&t.name))
                .map(|bytes| bytes.next_multiple_of(PAGE))
                .sum();
        }
        unit.subset(|tensor| {
            self.mapped_tensor(tensor).is_none()
                && !candidate.is_some_and(|(file_idx, file_len)| {
                    tensor_can_map(
                        tensor.dtype,
                        tensor.arrangement,
                        &tensor.pieces,
                        file_idx,
                        file_len,
                    )
                    .is_some()
                })
        })
        .bytes()
    }

    fn prepare_mapped(&mut self, weights: &Weights, room: usize) {
        if !self.keeps || !self.kept.iter().all(|&keep| keep) || !mmap_enabled() {
            self.drop_mapped(weights);
            return;
        }
        let count = self.files.paths().len();
        if self.mapped.len() < count {
            self.mapped.resize(count, None);
        }
        let mut already_mapped: usize = self
            .mapped
            .iter()
            .flatten()
            .map(|mf| mf.aligned_bytes())
            .sum();
        if already_mapped > 0 {
            let non_mapped: usize = (0..self.units.len())
                .map(|i| self.non_mapped_unit_bytes(weights, i, None))
                .sum();
            if already_mapped.saturating_add(non_mapped) > room {
                self.drop_mapped(weights);
                self.mapped.resize(count, None);
                already_mapped = 0;
            }
        }
        let max_buffer_length = weights.device.max_buffer_length();
        for file_idx in 0..count {
            if self.mapped[file_idx].is_some() {
                continue;
            }
            let Ok(checkpoint) = SafeTensors::open_version(
                &self.files.paths()[file_idx],
                self.files.identities()[file_idx],
            ) else {
                continue;
            };
            let file_len = checkpoint.mapped_bytes().len();
            // Count only not-yet-loaded units: units already resident in Regions are not re-sliced.
            let unloaded_eligible: usize = (0..self.units.len())
                .filter(|&i| !self.loaded[i])
                .filter_map(|i| self.charged(i))
                .flat_map(Unit::tensors)
                .filter(|t| {
                    tensor_can_map(t.dtype, t.arrangement, &t.pieces, file_idx, file_len).is_some()
                })
                .map(UnitTensor::bytes)
                .sum();
            if unloaded_eligible == 0 {
                continue;
            }
            let non_mapped: usize = (0..self.units.len())
                .map(|i| self.non_mapped_unit_bytes(weights, i, Some((file_idx, file_len))))
                .sum();
            let other = already_mapped.saturating_add(non_mapped);
            if !should_map_file(MappingDecisionInput {
                enabled: true,
                file_len,
                min_file_bytes: self.min_mapped_bytes,
                mapped_tensor_bytes: unloaded_eligible,
                non_mapped_bytes: other,
                max_buffer_length,
                available_room: room,
                page_size: PAGE,
            }) {
                continue;
            }
            if let Ok(mf) =
                weights
                    .device
                    .wrap_mapped_chunks(&checkpoint, MAPPED_BLOCK_BYTES, room - other)
            {
                already_mapped = already_mapped.saturating_add(mf.aligned_bytes());
                self.mapped[file_idx] = Some(mf);
            }
        }
    }

    /// Groups unmapped tensors into a single read and queues each mapped part at most once.
    fn mapped_job(
        &self,
        index: usize,
        advised: &mut HashSet<(usize, usize)>,
    ) -> Result<Option<ReadJob>> {
        if !self.kept[index] || !self.mapped.iter().any(Option::is_some) {
            return Ok(None);
        }
        let unit = &self.units[index];
        let mut hints = Vec::new();
        let fallback = unit.subset(|tensor| {
            if let Some(MappedTensor {
                buffer,
                file,
                offset,
                bytes,
            }) = self.mapped_tensor(tensor)
            {
                if let Some((_, part)) = buffer.part_containing(offset, bytes)
                    && let Some(range) = claim_advice(advised, file, part, buffer.bytes())
                {
                    hints.push(MappedHint {
                        checkpoint: buffer.file.clone(),
                        range,
                    });
                }
                false
            } else {
                true
            }
        });
        if fallback.tensors().len() == unit.tensors().len() {
            return Ok(None);
        }
        let fallback = if fallback.tensors().is_empty() {
            None
        } else {
            let region = Region::new(fallback.bytes())?;
            Some((fallback, region))
        };
        Ok(Some(ReadJob::Mapped { fallback, hints }))
    }

    fn mapped_buffers(
        &self,
        weights: &Weights,
        unit: &Unit,
        fallback: Option<&(Unit, Arc<Region>)>,
        rows: Option<[Range<usize>; 3]>,
    ) -> Result<Vec<(String, Loaded)>> {
        let mut out = Vec::with_capacity(unit.tensors().len());
        for tensor in unit.tensors() {
            if let Some(MappedTensor {
                buffer,
                offset,
                bytes,
                ..
            }) = self.mapped_tensor(tensor)
            {
                out.push((
                    tensor.name.clone(),
                    Loaded {
                        weight: Weight {
                            buffer: weights.device.slice(buffer, offset, bytes)?,
                            shape: tensor.shape.clone(),
                            dtype: tensor.dtype,
                        },
                        rows: rows.clone(),
                    },
                ));
            }
        }
        if let Some((fallback_unit, region)) = fallback {
            out.extend(Self::buffers(weights, fallback_unit, region, rows)?);
        }
        Ok(out)
    }

    fn charged(&self, part: usize) -> Option<&Unit> {
        if let Some(p) = &self.projections {
            let count = self.give_up.len();
            if part >= count {
                if p.joined[part - count] {
                    return None;
                }
            } else if part >= p.first && p.joined[part - p.first] {
                return Some(&p.full[part - p.first]);
            }
        }
        Some(&self.units[part])
    }

    fn total(&self) -> usize {
        (0..self.units.len())
            .filter_map(|i| self.charged(i))
            .map(Unit::bytes)
            .sum()
    }

    fn largest(&self) -> usize {
        self.units.iter().map(Unit::bytes).max().unwrap_or(0)
    }

    pub(crate) fn staging_bytes(&self) -> usize {
        self.largest().saturating_mul(REGIONS)
    }

    /// Starts the thread, the first time a unit is read.
    fn start(&mut self) -> Result<()> {
        if self.loader.is_none() {
            self.loader = Some(Loader::start(&self.files)?);
        }
        Ok(())
    }

    /// A region to read a unit on the way into, if one is free: a spare one, one Metal has let go
    /// of, or, while there are fewer than `REGIONS`, a new one.
    fn free_region(&mut self) -> Result<Option<Arc<Region>>> {
        if let Some(position) = self.used.iter().position(Region::unused) {
            let region = self.used.remove(position).expect("found above");
            self.spare.push(region);
        }
        if let Some(region) = self.spare.pop() {
            return Ok(Some(region));
        }
        if self.regions < REGIONS {
            let region = Region::new(self.largest())?;
            self.regions += 1;
            return Ok(Some(region));
        }
        Ok(None)
    }

    /// Waits for Metal to let go of a region a unit has run from, once the work that reads it has
    /// completed.
    fn wait_for_region(&mut self, weights: &Weights) -> Result<Arc<Region>> {
        weights.device.synchronize()?;
        let start = Instant::now();
        loop {
            if let Some(region) = self.free_region()? {
                return Ok(region);
            }
            if self.used.is_empty() || start.elapsed() > RELEASE_TIMEOUT {
                return Err(Error::new(format!(
                    "the {} read on the way still hold their regions",
                    self.what
                )));
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    /// The buffers of `unit`'s tensors, over its bytes in `region`.
    fn buffers(
        weights: &Weights,
        unit: &Unit,
        region: &Arc<Region>,
        rows: Option<[Range<usize>; 3]>,
    ) -> Result<Vec<(String, Loaded)>> {
        unit.allocations()
            .map(|(base, tensor)| {
                let (offset, bytes) = (tensor.offset - base, tensor.bytes());
                let buffer = weights
                    .device
                    .wrap_view(region, base, offset, bytes, tensor.dtype)?;
                Ok((
                    tensor.name.clone(),
                    Loaded {
                        weight: Weight {
                            buffer,
                            shape: tensor.shape.clone(),
                            dtype: tensor.dtype,
                        },
                        rows: rows.clone(),
                    },
                ))
            })
            .collect()
    }

    /// Keeps as many units as fit beside `work` bytes of a call's own. A larger call, such as
    /// the first step after a draft, only gives up the blocks that no longer fit.
    pub(crate) fn settle(&mut self, weights: &Weights, work: usize) -> Result<()> {
        if self.settled.is_some_and(|settled| settled >= work) {
            return Ok(());
        }
        self.plan(weights, work, &mut || false)?;
        self.settled = Some(work);
        Ok(())
    }

    /// A worker can still refuse the session until it announces readiness. If the
    /// patched model fits, finish its reads while the leader can still fall back.
    pub(crate) fn prepare_worker(
        &mut self,
        weights: &Weights,
        work: usize,
        rank: Option<RankShare>,
        release: &mut dyn FnMut() -> bool,
    ) -> Result<()> {
        self.rank = rank;
        self.plan(weights, work, release)?;
        if self.kept.iter().all(|&keep| keep) {
            let count = self.give_up.len();
            let mut pass = self.pass(weights, 0..count)?;
            for index in 0..count {
                pass.enter(index)?;
                pass.leave();
            }
        }
        self.settled = Some(work);
        Ok(())
    }

    fn held_bytes(&self, weights: &Weights) -> usize {
        let mappings: usize = self
            .mapped
            .iter()
            .flatten()
            .map(|file| file.aligned_bytes())
            .sum();
        let regions: usize = self
            .loaded
            .iter()
            .enumerate()
            .filter(|&(_, loaded)| *loaded)
            .filter_map(|(index, _)| self.charged(index))
            .flat_map(Unit::tensors)
            .filter_map(|tensor| weights.region_reservation(&tensor.name))
            .sum();
        mappings.saturating_add(regions)
    }

    fn plan(
        &mut self,
        weights: &Weights,
        work: usize,
        release: &mut dyn FnMut() -> bool,
    ) -> Result<()> {
        self.settled = None;
        weights.device.synchronize()?;
        self.start()?;
        let room = if self.keeps {
            let held = self.held_bytes(weights);
            let total = self.total();
            loop {
                let (free, budget) = memory_budget()?;
                let (room, bounded) = rank_room(free, held, budget, self.rank);
                let available = room.saturating_sub(work).saturating_sub(HEADROOM);
                if available >= total || bounded || !release() {
                    break available;
                }
            }
        } else {
            0
        };
        self.keep_fitting(weights, room);
        self.prepare_mapped(weights, room);
        println!(
            "keeping {} of {} {} on the device and reading the rest as they run",
            self.kept[..self.give_up.len()]
                .iter()
                .filter(|&&kept| kept)
                .count(),
            self.give_up.len(),
            self.what
        );
        Ok(())
    }

    fn keep_fitting(&mut self, weights: &Weights, room: usize) {
        if self.keeps && self.total() <= room {
            self.kept.fill(true);
            self.clear_regions();
            return;
        }
        // Units read on the way share REGIONS buffers, plus one Metal may still hold.
        self.drop_mapped(weights);
        let mut room = room.saturating_sub(self.largest().saturating_mul(REGIONS + 1));
        self.kept.fill(false);
        for &index in self.give_up.iter().rev() {
            let bytes = self
                .parts(index)
                .filter_map(|i| self.charged(i))
                .map(Unit::bytes)
                .sum::<usize>();
            if bytes > room {
                break;
            }
            room -= bytes;
            for part in self.parts(index) {
                self.kept[part] = true;
            }
        }
        self.unload_unkept(weights);
    }

    /// A pass over `order`, the units one call runs in the order it runs them.
    pub(crate) fn pass<'a>(
        &'a mut self,
        weights: &'a Weights,
        order: impl IntoIterator<Item = usize>,
    ) -> Result<Pass<'a>> {
        self.check_mapped_versions()?;
        self.start()?;
        let queue = order
            .into_iter()
            .flat_map(|index| self.parts(index))
            .filter(|&index| !self.loaded[index])
            .collect();
        let mut pass = Pass {
            stream: self,
            weights,
            queue,
            current: None,
            next: 0,
            loading: VecDeque::new(),
            ready: HashMap::new(),
            advised: HashSet::new(),
        };
        pass.request()?;
        Ok(pass)
    }
}

/// The units read on the way during one call, in the order it runs them.
pub(crate) struct Pass<'a> {
    stream: &'a mut Stream,
    weights: &'a Weights,
    queue: Vec<usize>,
    current: Option<usize>,
    /// The first unit of the queue not asked for yet.
    next: usize,
    /// Units asked for whose answers have not come yet, oldest first.
    loading: VecDeque<usize>,
    /// Units read and not run yet.
    ready: HashMap<usize, ReadyUnit>,
    /// Parts already requested by this pass's read queue, by `(file index, part start)`.
    advised: HashSet<(usize, usize)>,
}

impl Pass<'_> {
    /// Limit even the reads with their own regions. A failed pass must drain every queued read.
    fn next_read(&self) -> Option<usize> {
        if self.loading.len() + self.ready.len() >= REGIONS {
            return None;
        }
        self.queue.get(self.next).copied()
    }

    fn request(&mut self) -> Result<()> {
        while let Some(index) = self.next_read() {
            let job = if let Some(job) = self.stream.mapped_job(index, &mut self.advised)? {
                job
            } else {
                let region = match self.stream.kept[index] {
                    true => Region::new(self.stream.units[index].bytes())?,
                    false => match self.stream.free_region()? {
                        Some(region) => region,
                        None => break,
                    },
                };
                ReadJob::Region(self.stream.units[index].clone(), region)
            };
            self.send(index, job)?;
        }
        Ok(())
    }

    /// Takes back the region of a unit read and not run, or counts it lost with a read that
    /// failed. A kept unit's region goes with it.
    fn take_back(&mut self, index: usize, ready: Option<ReadyUnit>) {
        match (ready, self.stream.kept[index]) {
            (Some(ReadyUnit::Region(region)), false) => self.stream.spare.push(region),
            (None, false) => self.stream.regions -= 1,
            (_, true) | (Some(ReadyUnit::Mapped { .. }), false) => {}
        }
    }

    fn send(&mut self, index: usize, job: ReadJob) -> Result<()> {
        let loader = self
            .stream
            .loader
            .as_ref()
            .expect("a pass starts the loader");
        if let Err(error) = loader.send(job) {
            self.take_back(index, None);
            return Err(error);
        }
        self.loading.push_back(index);
        self.next += 1;
        Ok(())
    }

    /// Brings `index`'s tensors to the device, before the work that reads them is encoded.
    pub(crate) fn enter(&mut self, index: usize) -> Result<()> {
        self.leave();
        self.stream.check_mapped_versions()?;
        self.current = Some(index);
        for part in self.stream.parts(index) {
            if let Err(e) = self.enter_part(part) {
                self.leave();
                return Err(e);
            }
        }
        Ok(())
    }

    fn enter_part(&mut self, index: usize) -> Result<()> {
        if self.stream.loaded[index] {
            return Ok(());
        }
        // If a read still fits after request(), it was waiting for a staging region.
        // Submit the work holding those regions before waiting on the reader.
        if self.next_read().is_some() {
            self.weights.device.submit()?;
        }
        while !self.ready.contains_key(&index) {
            // Every region holds a unit that has run, so the next one waits for one of them.
            if self.loading.is_empty() && self.queue.get(self.next) == Some(&index) {
                let region = self.stream.wait_for_region(self.weights)?;
                let job = ReadJob::Region(self.stream.units[index].clone(), region);
                self.send(index, job)?;
            }
            let Some(answered) = self.loading.pop_front() else {
                return Err(Error::new(format!(
                    "{} runs out of the order its pass was given",
                    self.stream.units[index].name
                )));
            };
            let loader = self
                .stream
                .loader
                .as_ref()
                .expect("a pass starts the loader");
            match loader.answer() {
                Ok(ready) => {
                    self.ready.insert(answered, ready);
                }
                // A read that failed loses its region, which the next one makes again.
                Err(error) => {
                    self.take_back(answered, None);
                    return Err(error);
                }
            }
        }
        let ready = self.ready.remove(&index).expect("read above");
        let rows = self
            .stream
            .projections
            .as_ref()
            .filter(|_| index >= self.stream.give_up.len())
            .and_then(|p| p.rows.clone());
        let (buffers, is_sliced) = match ready {
            ReadyUnit::Region(region) => {
                let buffers =
                    Stream::buffers(self.weights, &self.stream.units[index], &region, rows);
                // A failed wrap can still leave earlier buffers referencing the region.
                if !self.stream.kept[index] {
                    self.stream.used.push_back(region);
                }
                (buffers?, false)
            }
            ReadyUnit::Mapped { fallback } => {
                let buffers = self.stream.mapped_buffers(
                    self.weights,
                    &self.stream.units[index],
                    fallback.as_ref(),
                    rows,
                )?;
                (buffers, true)
            }
        };
        self.stream.loaded[index] = self.stream.kept[index];
        self.stream.sliced[index] = self.stream.kept[index] && is_sliced;
        self.weights.load_unit(buffers);
        self.request()
    }

    /// Work already encoded keeps the current unit's buffers until it is done.
    pub(crate) fn leave(&mut self) {
        let Some(index) = self.current.take() else {
            return;
        };
        for part in self.stream.parts(index) {
            if !self.stream.loaded[part] {
                let unit = &self.stream.units[part];
                self.weights
                    .unload_unit(unit.tensors().iter().map(|tensor| tensor.name.as_str()));
            }
        }
    }
}

impl Drop for Pass<'_> {
    /// Waits for the reads still under way, so that the next pass reads only its own answers, and
    /// takes back their regions. A read that failed leaves one to make again.
    fn drop(&mut self) {
        self.leave();
        while let Some(index) = self.loading.pop_front() {
            let loader = self
                .stream
                .loader
                .as_ref()
                .expect("a pass starts the loader");
            let region = loader.answer().ok();
            self.take_back(index, region);
        }
        for (index, region) in std::mem::take(&mut self.ready) {
            self.take_back(index, Some(region));
        }
    }
}

/// Target size of one staging chunk when preparing checkpoint weights in parallel.
/// Large enough to saturate the multi-threaded reader, small enough to overlap GPU
/// preparation with the next disk read and bound transient memory.
const BATCH_BYTES: usize = 256 << 20;

/// One page-aligned staging region read in parallel from a checkpoint.
pub(crate) struct Batch {
    region: Arc<Region>,
    offsets: HashMap<String, (usize, usize)>,
}

impl Batch {
    fn read(
        reader: &mut UnitReader,
        file: &SafeTensors,
        files: &mut Files,
        infos: &[&TensorInfo],
        extra_bytes: usize,
    ) -> Result<Option<Self>> {
        let mut block = unit("batch");
        let mut seen = HashSet::with_capacity(infos.len());
        for info in infos {
            if info.byte_count() == 0 || !seen.insert(info.name.as_str()) {
                return Ok(None);
            }
            block.insert(
                &info.name,
                info.dtype,
                info.shape.clone(),
                vec![files.piece(file, info)],
                Arrangement::Contiguous,
            );
        }
        if block.bytes() == 0 || !fits(block.bytes().saturating_add(extra_bytes))? {
            return Ok(None);
        }
        let mut region = Region::new(block.bytes())?;
        reader
            .read_uninit(
                &block,
                Region::spare_mut(&mut region).expect("nothing else holds a new region"),
            )
            .map_err(read_error)?;
        let offsets = block
            .tensors()
            .iter()
            .map(|tensor| (tensor.name.clone(), (tensor.offset, tensor.bytes())))
            .collect();
        Ok(Some(Self { region, offsets }))
    }

    pub(crate) fn wrap(&self, device: &crate::Device, info: &TensorInfo) -> Result<crate::Buffer> {
        let &(offset, bytes) = self
            .offsets
            .get(&info.name)
            .ok_or_else(|| Error::new(format!("{} was not staged in batch", info.name)))?;
        if bytes != info.byte_count() {
            return Err(Error::new(format!(
                "{} batch size mismatch ({bytes} != {})",
                info.name,
                info.byte_count()
            )));
        }
        device.wrap(&self.region, offset, bytes)
    }

    #[cfg(test)]
    pub(crate) fn region(&self) -> Arc<Region> {
        self.region.clone()
    }
}

#[cfg(test)]
pub(crate) fn wait_region_unused(region: &Arc<Region>) -> bool {
    let deadline = Instant::now() + RELEASE_TIMEOUT;
    while !Region::unused(region) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    Region::unused(region)
}

/// Reads groups of tensors from one checkpoint in parallel chunks, submitting GPU work after
/// every chunk so conversion overlaps the next disk read and releases the staging region promptly.
pub(crate) fn read_chunks<'a, T, O>(
    device: &crate::Device,
    file: &'a SafeTensors,
    items: &[T],
    tensors: impl Fn(&T) -> Vec<&'a TensorInfo>,
    output_bytes: impl Fn(&T) -> usize,
    scratch_bytes: impl Fn(&T) -> usize,
    load_one: impl FnMut(&T, Option<&Batch>) -> Result<O>,
) -> Result<Vec<O>> {
    read_chunks_with_limit(
        device,
        file,
        items,
        BATCH_BYTES,
        tensors,
        output_bytes,
        scratch_bytes,
        load_one,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn read_chunks_with_limit<'a, T, O>(
    device: &crate::Device,
    file: &'a SafeTensors,
    items: &[T],
    chunk_limit: usize,
    tensors: impl Fn(&T) -> Vec<&'a TensorInfo>,
    output_bytes: impl Fn(&T) -> usize,
    scratch_bytes: impl Fn(&T) -> usize,
    mut load_one: impl FnMut(&T, Option<&Batch>) -> Result<O>,
) -> Result<Vec<O>> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let item_tensors: Vec<Vec<&'a TensorInfo>> = items.iter().map(&tensors).collect();
    let mut files = Files::default();
    if let Some(first) = item_tensors.iter().flat_map(|list| list.iter()).next() {
        let _ = files.piece(file, first);
    } else {
        return items.iter().map(|item| load_one(item, None)).collect();
    }
    let mut reader = match UnitReader::new(&files) {
        Ok(reader) => reader,
        // If the checkpoint path was unlinked while SafeTensors still holds an open descriptor,
        // fall back to reading through that descriptor instead of reopening by path.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return items.iter().map(|item| load_one(item, None)).collect();
        }
        Err(error) => return Err(read_error(error)),
    };

    let mut out = Vec::with_capacity(items.len());
    let mut start = 0;
    while start < items.len() {
        let mut end = start;
        let mut chunk_bytes = 0usize;
        let mut chunk_infos = Vec::new();
        let mut chunk_outputs = 0usize;
        let mut chunk_scratch = 0usize;
        while end < items.len() {
            let item_bytes: usize = item_tensors[end]
                .iter()
                .map(|info| info.byte_count().next_multiple_of(PAGE))
                .sum();
            if end > start && chunk_bytes.saturating_add(item_bytes) > chunk_limit {
                break;
            }
            chunk_bytes = chunk_bytes.saturating_add(item_bytes);
            chunk_infos.extend_from_slice(&item_tensors[end]);
            chunk_outputs = chunk_outputs.saturating_add(output_bytes(&items[end]));
            chunk_scratch = chunk_scratch.max(scratch_bytes(&items[end]));
            end += 1;
        }
        let extra = chunk_outputs.saturating_add(chunk_scratch);
        let batch = if chunk_infos.is_empty() {
            None
        } else {
            Batch::read(&mut reader, file, &mut files, &chunk_infos, extra)?
        };
        for item in &items[start..end] {
            out.push(load_one(item, batch.as_ref())?);
        }
        if batch.is_some() {
            // Submit every staged chunk (including the last) so GPU conversion overlaps the next
            // disk read and Metal releases the staging region instead of holding it uncommitted.
            drop(batch);
            device.submit()?;
        }
        start = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn sibling_plans_respect_free_memory_and_the_process_limit() {
        let budget = 10_001;
        let rank = |fixed| Some(RankShare { slots: 2, fixed });
        let first = rank_room(budget - 200, 0, budget, rank(200));
        let second = rank_room(budget - 200 - 400, 0, budget, rank(400));
        assert_eq!(first, (4_800, true));
        assert_eq!(first.0 + 200 + second.0 + 400, budget - 1);
        assert_eq!(rank_room(100, 4_750, budget, rank(200)), first);
        assert_eq!(rank_room(100, 4_600, budget, rank(200)), (4_650, false));
        assert_eq!(rank_room(100, 0, budget, rank(6_000)), (0, true));
        assert_eq!(rank_room(6_500, 2_500, budget, None), (9_000, false));

        // Both cold ranks may plan before the cached text encoder has been evicted.
        let free = 54 - 24 - 2;
        let cold = rank_room(free, 0, 54, rank(1));
        assert_eq!(cold, (14, false));
        assert_eq!(2 * cold.0, free);
        assert_eq!(rank_room(52, 0, 54, rank(1)), (26, true));
        assert_eq!(rank_room(26, 0, 54, rank(1)), (13, false));
    }

    #[test]
    fn changing_heads_only_discards_the_projection_and_streams_both_parts_together() {
        let file = SafeTensors::open(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/dit_tiny.safetensors"
        )))
        .unwrap();
        let weights = Weights::load(&file, "weight.").unwrap();
        let mut files = Files::default();
        let count = REGIONS + 2;
        let units = (0..count)
            .map(|i| {
                let mut block = unit(&format!("block.{i}"));
                for (suffix, key) in [
                    ("norm", "norm1.weight"),
                    ("projection", "attn.qkv_proj.weight"),
                ] {
                    let tensor = file.get(&format!("weight.blocks.0.{key}")).unwrap();
                    block.insert(
                        &format!("{i}.{suffix}"),
                        tensor.dtype,
                        tensor.shape.clone(),
                        vec![files.piece(&file, tensor)],
                        Arrangement::Contiguous,
                    );
                }
                block
            })
            .collect();
        let mut stream = Stream::new("blocks", files, units, (0..count).collect());
        let select = |s: &mut Stream, first: usize| {
            let rows = std::array::from_fn(|i| i * 256 + first..i * 256 + first + 128);
            s.select_rows(&weights, 0, Some(rows), |t| t.name.ends_with(".projection"))
        };
        let last = count - 1;
        let unsplit = stream.units[last].bytes();
        stream.kept[last] = true;
        {
            let mut pass = stream.pass(&weights, [last]).unwrap();
            pass.enter(last).unwrap();
            pass.leave();
        }
        select(&mut stream, 0).unwrap();
        assert_eq!(stream.units.len(), 2 * count);
        let split = stream.units[0].bytes() + stream.units[count].bytes();
        assert_eq!(stream.total(), last * split + unsplit);
        assert!(weights.array(&format!("{last}.projection")).is_ok());
        stream
            .prepare_worker(&weights, 1, None, &mut || false)
            .unwrap();
        assert!(stream.loaded.iter().all(|&loaded| loaded));
        select(&mut stream, 0).unwrap();
        assert!(stream.loaded.iter().all(|&loaded| loaded));
        select(&mut stream, 128).unwrap();
        assert!(stream.loaded[..count].iter().all(|&loaded| loaded));
        assert!(
            stream.loaded[count..count + last]
                .iter()
                .all(|&loaded| !loaded)
        );
        assert!(stream.loaded[count + last]);
        assert!(weights.array(&format!("{last}.projection")).is_ok());
        assert!(select(&mut stream, 129).is_err());
        assert_eq!(stream.units[count].tensors()[0].shape, [384, 192]);
        stream.keep_fitting(&weights, 0);
        assert!(split < unsplit);
        assert_eq!(stream.total(), count * split);
        // An exchange can fail after the block enters and skip the normal leave.
        {
            let mut pass = stream.pass(&weights, [last]).unwrap();
            pass.enter(last).unwrap();
        }
        assert!(weights.array(&format!("{last}.norm")).is_err());
        assert!(
            weights
                .array(&format!("{last}.projection"))
                .err()
                .unwrap()
                .to_string()
                .contains("missing tensor")
        );
        for _ in 0..2 {
            let mut pass = stream.pass(&weights, 0..count).unwrap();
            for i in 0..count {
                pass.enter(i).unwrap();
                let norm = format!("{i}.norm");
                let projection = format!("{i}.projection");
                assert!(weights.array(&norm).is_ok());
                assert!(weights.array(&projection).is_err());
                pass.leave();
                assert!(weights.array(&norm).is_err());
            }
        }
        stream
            .prepare_worker(&weights, 1, None, &mut || false)
            .unwrap();
        assert!(stream.loaded.iter().all(|&loaded| loaded));
    }

    #[test]
    fn rejected_host_allocations_leave_every_read_slot_available() {
        let impossible = isize::MAX as usize + 1;
        let mut block = unit("oversized");
        block.insert(
            "large",
            mmh3_core::safetensors::DType::U8,
            vec![impossible],
            vec![Piece {
                file: 0,
                offset: 0,
                bytes: impossible,
            }],
            Arrangement::Contiguous,
        );
        let mut stream = Stream::new("blocks", Files::default(), vec![block], vec![0]);
        for _ in 0..REGIONS {
            assert!(stream.free_region().is_err());
        }
        stream.units[0] = unit("small");
        let mut held = Vec::new();
        for _ in 0..REGIONS {
            let region = stream.free_region().unwrap().unwrap();
            held.push(region.clone());
            stream.used.push_back(region);
        }
        assert!(stream.free_region().unwrap().is_none());
        drop(held);
        assert!(stream.free_region().unwrap().is_some());
    }

    #[test]
    fn a_failed_second_buffer_wrap_does_not_exhaust_the_region_pool() {
        let file = SafeTensors::open(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/dit_tiny.safetensors"
        )))
        .unwrap();
        let weights = Weights::load(&file, "weight.").unwrap();
        let mut files = Files::default();
        let info = file.get("weight.blocks.0.norm1.weight").unwrap();
        let mut block = unit("block");
        for name in ["norm", "norm2", "part1", "part2"] {
            block.insert(
                name,
                info.dtype,
                info.shape.clone(),
                vec![files.piece(&file, info)],
                Arrangement::Contiguous,
            );
        }
        let mut stream = Stream::new("blocks", files, vec![block], vec![0]);
        stream
            .select_rows(&weights, 0, Some([0..32, 64..96, 128..160]), |t| {
                t.name.starts_with("part")
            })
            .unwrap();
        // The second tensor starts between pages, so Metal refuses its wrap.
        let mut broken = Unit::new("unaligned");
        for tensor in stream.units[1].tensors() {
            copy_tensor(&mut broken, tensor);
        }
        let good = std::mem::replace(&mut stream.units[1], broken);
        for _ in 0..REGIONS + 1 {
            {
                let mut pass = stream.pass(&weights, [0]).unwrap();
                let error = pass.enter(0).unwrap_err();
                assert!(error.to_string().contains("whole pages"), "{error}");
            }
            assert!(weights.array("norm").is_err());
            assert_eq!(stream.regions, stream.spare.len() + stream.used.len());
        }
        assert_eq!(good.bytes(), stream.largest());
        stream.units[1] = good;
        let mut pass = stream.pass(&weights, [0]).unwrap();
        pass.enter(0).unwrap();
        pass.leave();
    }

    fn fixture_stream(file: &SafeTensors, count: usize) -> Stream {
        let mut files = Files::default();
        let units = (0..count)
            .map(|index| {
                let key = if index == 0 {
                    "input.context"
                } else {
                    "input.audio"
                };
                let info = file.get(key).unwrap();
                let name = format!("block.{index}");
                let mut block = unit(&name);
                block.insert(
                    &name,
                    info.dtype,
                    info.shape.clone(),
                    vec![files.piece(file, info)],
                    Arrangement::Contiguous,
                );
                block
            })
            .collect();
        Stream::new("blocks", files, units, (0..count).collect())
    }

    #[test]
    fn submits_work_before_a_pending_read_needs_the_same_region() {
        let file = SafeTensors::open(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/dit_tiny.safetensors"
        )))
        .unwrap();
        let expected: Vec<_> = file
            .data(file.get("input.context").unwrap())
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| 2.0 * f32::from_le_bytes(x))
            .collect();
        let mut weights = Weights::load_selected(&file, "", |_| false).unwrap();
        // Other tests can submit work on the shared device between counter reads.
        weights.device = crate::Device::new().unwrap();
        for (count, keep, submits) in [
            (REGIONS, false, false),
            (REGIONS + 1, false, true),
            (REGIONS + 1, true, false),
        ] {
            let mut stream = fixture_stream(&file, count);
            stream.keep_fitting(&weights, if keep { stream.total() } else { 0 });
            let mut pass = stream.pass(&weights, 0..count).unwrap();
            pass.enter(0).unwrap();
            let before = weights.device.stats().command_buffers;
            let doubled = {
                let x = weights.array("block.0").unwrap();
                x.add(&x).unwrap()
            };
            pass.leave();
            pass.enter(1).unwrap();
            assert_eq!(
                weights.device.stats().command_buffers,
                before + u64::from(submits)
            );
            for index in 2..count {
                pass.enter(index).unwrap();
            }
            assert_eq!(doubled.to_f32().unwrap(), expected);
        }
    }

    #[test]
    fn a_larger_step_reuses_loaded_blocks_and_evicts_only_what_no_longer_fits() {
        let file = SafeTensors::open(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/dit_tiny.safetensors"
        )))
        .unwrap();
        let weights = Weights::load(&file, "weight.").unwrap();
        let count = REGIONS + 3;
        let mut stream = fixture_stream(&file, count);
        let bytes = stream.largest();

        // The text refiner runs before the first step has picked the blocks to keep.
        drop(stream.pass(&weights, 0..1).unwrap());
        assert_ne!(stream.regions, 0);
        stream.keep_fitting(&weights, count * bytes);
        assert_eq!(stream.regions, 0);
        assert!(stream.kept.iter().all(|&kept| kept));
        {
            let mut pass = stream.pass(&weights, 0..count).unwrap();
            assert_eq!(pass.loading.len(), REGIONS);
            for index in 0..count {
                pass.enter(index).unwrap();
                pass.leave();
            }
        }
        stream.settle(&weights, 1).unwrap();
        stream.settle(&weights, 2).unwrap();
        assert!(stream.loaded.iter().all(|&loaded| loaded));

        stream.keep_fitting(&weights, (REGIONS + 2) * bytes);
        assert_eq!(stream.loaded, stream.kept);
        assert_eq!(stream.loaded.iter().filter(|&&loaded| loaded).count(), 1);
        assert!(stream.loaded[count - 1]);
    }

    struct TempFile(std::path::PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn mixed_and_unmapped_units_keep_the_page_bias_in_their_budget() {
        const MIB: usize = 1 << 20;
        let path = std::env::temp_dir().join(format!(
            "mmh3-region-budget-{}.safetensors",
            std::process::id()
        ));
        let output = std::fs::File::create_new(&path).unwrap();
        let _guard = TempFile(path.clone());
        let values = vec![1.5; MIB / 4];
        mmh3_core::safetensors::write_f32_with(
            || Ok(output),
            &[
                ("mapped", &[MIB / 2], &vec![2.0; MIB / 2]),
                ("joined", &[MIB / 4], &values),
            ],
            &[],
        )
        .unwrap();
        let file = SafeTensors::open(&path).unwrap();
        let mut files = Files::default();
        let mut mixed = unit("both");
        for info in file.tensors() {
            let mut piece = files.piece(&file, info);
            let pieces = if info.name == "joined" {
                piece.bytes /= 2;
                let mut second = piece.clone();
                second.offset += piece.bytes as u64;
                vec![piece, second]
            } else {
                vec![piece]
            };
            mixed.insert(
                &info.name,
                info.dtype,
                info.shape.clone(),
                pieces,
                Arrangement::Contiguous,
            );
        }
        mixed.align_file_pages(crate::mapped::required_alignment);
        let mapped = mixed.subset(|t| t.name == "mapped");
        let joined = mixed.subset(|t| t.name == "joined");
        let bias = file.file_offset(file.get("joined").unwrap()) as usize % PAGE;
        assert!(bias > 0);
        assert_eq!(joined.get("joined").unwrap().offset, bias);
        assert_eq!(joined.bytes(), MIB + PAGE);
        let aligned = file.mapped_bytes().len().next_multiple_of(PAGE);
        let budget = aligned + joined.bytes();
        for units in [vec![mapped, joined], vec![mixed]] {
            let weights = Weights::load_selected(&file, "", |_| false).unwrap();
            let count = units.len();
            let mut stream = Stream::new("blocks", files.clone(), units, (0..count).collect());
            stream.min_mapped_bytes = 1;
            stream.kept.fill(true);
            stream.prepare_mapped(&weights, budget - 1);
            assert!(stream.mapped.iter().all(Option::is_none));
            stream.prepare_mapped(&weights, budget);
            assert!(stream.mapped[0].is_some());
            {
                let mut pass = stream.pass(&weights, 0..count).unwrap();
                for index in 0..count {
                    pass.enter(index).unwrap();
                    pass.leave();
                }
            }
            assert_eq!(weights.array("joined").unwrap().to_f32().unwrap(), values);
            let held = stream.held_bytes(&weights);
            assert_eq!(held, aligned + MIB + bias);
            let (room, _) = rank_room(PAGE - bias, held, budget, None);
            assert_eq!(room, budget);
            stream.prepare_mapped(&weights, room);
            assert!(stream.mapped[0].is_some());
            assert!(stream.loaded.iter().all(|&loaded| loaded));
        }
    }

    #[test]
    fn page_alignment_follows_direct_reads_and_survives_projection_and_rest_rebuilds() {
        use mmh3_core::safetensors::DType;

        const MIB: usize = 1 << 20;
        const BIAS: usize = 8536;
        let piece = |offset: usize, bytes: usize| Piece {
            file: 0,
            offset: offset as u64,
            bytes,
        };
        let mut block = unit("block");
        block.insert(
            "norm",
            DType::I8,
            vec![16],
            vec![piece(8, 16)],
            Arrangement::Contiguous,
        );
        block.insert(
            "rest",
            DType::I8,
            vec![MIB],
            vec![piece(4 * PAGE + 16, MIB)],
            Arrangement::Contiguous,
        );
        block.insert(
            "projection",
            DType::I8,
            vec![2048, 1024],
            vec![piece(3 * PAGE + BIAS, 2 * MIB)],
            Arrangement::Contiguous,
        );
        assert_eq!(block.get("projection").unwrap().offset % PAGE, 0);
        let mut stream = Stream::new("blocks", Files::default(), vec![block], vec![0]);
        let direct = mmh3_core::direct_file::page_aligned_reads().is_some();
        let bias = if direct { BIAS } else { 0 };
        let rest = if direct { 16 } else { 0 };
        assert_eq!(
            stream.units[0].get("projection").unwrap().offset % PAGE,
            bias
        );
        assert_eq!(stream.units[0].get("rest").unwrap().offset % PAGE, rest);
        let file = SafeTensors::open(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/dit_tiny.safetensors"
        )))
        .unwrap();
        let weights = Weights::load_selected(&file, "", |_| false).unwrap();
        stream
            .select_rows(&weights, 0, Some([0..512, 512..1024, 1024..2048]), |t| {
                t.name == "projection"
            })
            .unwrap();
        assert_eq!(stream.units.len(), 2);
        assert_eq!(
            stream.units[1].get("projection").unwrap().offset % PAGE,
            bias
        );
        assert_eq!(
            stream.units[1].bytes(),
            (bias + 2 * MIB).next_multiple_of(PAGE)
        );
        assert_eq!(stream.units[0].get("rest").unwrap().offset % PAGE, rest);
        assert_eq!(stream.units[0].get("norm").unwrap().offset % PAGE, 0);
        stream
            .select_rows(&weights, 0, Some([0..512, 600..1024, 1024..2048]), |t| {
                t.name == "projection"
            })
            .unwrap();
        assert_eq!(stream.units[1].get("projection").unwrap().offset % PAGE, 0);
        assert_eq!(
            stream.units[1].bytes(),
            (1960 * 1024usize).next_multiple_of(PAGE)
        );
        assert_eq!(stream.units[0].get("rest").unwrap().offset % PAGE, rest);
    }

    #[test]
    fn read_chunks_splits_submits_every_chunk_and_releases_regions() {
        let device = crate::Device::new().unwrap();
        let path = std::env::temp_dir().join(format!("mmh3-read-chunks-{}", std::process::id()));
        let values = [1.0f32, -2.5, 3.25, 0.5];
        mmh3_core::safetensors::write_f32(
            &path,
            &[
                ("t0", &[4], &values),
                ("t1", &[4], &values),
                ("t2", &[4], &values),
            ],
            &[],
        )
        .unwrap();
        let file = SafeTensors::open(&path).unwrap();
        let names = ["t0", "t1", "t2"];
        let before = device.stats().command_buffers;
        let mut regions = Vec::new();
        let copies = read_chunks_with_limit(
            &device,
            &file,
            &names,
            PAGE,
            |name| vec![file.get(name).unwrap()],
            |_| 16,
            |_| 0,
            |name, batch| {
                let batch = batch.expect("small chunk should fit in free memory");
                regions.push(batch.region());
                let info = file.get(name).unwrap();
                let staged = batch.wrap(&device, info)?;
                let out = device.alloc(info.byte_count(), None)?;
                out.copy_range(&staged, 0, 0, info.byte_count())?;
                Ok(out)
            },
        )
        .unwrap();
        assert_eq!(regions.len(), 3);
        assert!(
            device.stats().command_buffers >= before + 3,
            "every staged chunk including the last must be submitted"
        );
        device.synchronize().unwrap();
        for region in &regions {
            assert!(
                wait_region_unused(region),
                "staging region must be released once submitted GPU work completes"
            );
        }
        for copy in copies {
            assert_eq!(copy.to_f32().unwrap(), values);
        }

        // Duplicate tensor names within one chunk must fall back cleanly instead of aliasing.
        let mut files = Files::default();
        let t0 = file.get("t0").unwrap();
        let _ = files.piece(&file, t0);
        let mut reader = UnitReader::new(&files).unwrap();
        assert!(
            Batch::read(&mut reader, &file, &mut files, &[t0, t0], 0)
                .unwrap()
                .is_none()
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn mapped_stream_slices_aligned_and_falls_back_for_unaligned_and_drops_on_eviction() {
        use std::io::Write;

        // Construct a valid safetensors file with:
        // - "big_i8": 4096 bytes of I8 (1-byte aligned, > 50% of file)
        // - "aligned_f32": 16 F32 values at a 4-byte aligned offset
        // - "odd_byte": 1 byte of U8 to force the next tensor onto an odd offset
        // - "odd_f32": 8 F32 values at an unaligned (offset % 4 == 1) offset -> must fall back
        let big_i8: Vec<u8> = (0..4096).map(|i| (i % 127) as u8).collect();
        let aligned_f32: Vec<f32> = (0..16).map(|i| i as f32 * 1.25 - 4.0).collect();
        let odd_f32: Vec<f32> = (0..8).map(|i| i as f32 * -0.5 + 3.0).collect();

        let path = std::env::temp_dir().join(format!(
            "mmh3-metal-mixed-align-{}.safetensors",
            std::process::id()
        ));
        let _guard = TempFile(path.clone());
        // Build header padded to a multiple of 4 so data_offset % 4 == 0.
        let make_header = |pad_len: usize| {
            let pad = "x".repeat(pad_len);
            let o0 = 0usize;
            let o1 = o0 + big_i8.len();
            let o2 = o1 + aligned_f32.len() * 4;
            let o3 = o2 + 1;
            let o4 = o3 + odd_f32.len() * 4;
            format!(
                "{{\"__metadata__\":{{\"p\":\"{pad}\"}},\
                 \"big_i8\":{{\"dtype\":\"I8\",\"shape\":[16,256],\"data_offsets\":[{o0},{o1}]}},\
                 \"aligned_f32\":{{\"dtype\":\"F32\",\"shape\":[16],\"data_offsets\":[{o1},{o2}]}},\
                 \"odd_byte\":{{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[{o2},{o3}]}},\
                 \"odd_f32\":{{\"dtype\":\"F32\",\"shape\":[8],\"data_offsets\":[{o3},{o4}]}}}}",
            )
        };
        let base_len = make_header(0).len();
        let pad_len = (4 - (base_len % 4)) % 4;
        let header = make_header(pad_len);
        assert_eq!((8 + header.len()) % 4, 0);
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(header.as_bytes()).unwrap();
            f.write_all(&big_i8).unwrap();
            for &v in &aligned_f32 {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
            f.write_all(&[99u8]).unwrap();
            for &v in &odd_f32 {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
            f.flush().unwrap();
        }

        let file = SafeTensors::open(&path).unwrap();
        assert_eq!(file.file_offset(file.get("aligned_f32").unwrap()) % 4, 0);
        assert_eq!(file.file_offset(file.get("odd_f32").unwrap()) % 4, 1);

        let weights = Weights::load_selected(&file, "", |_| false).unwrap();
        let mut files = Files::default();
        let mut u0 = unit("block.0");
        for name in ["big_i8", "aligned_f32", "odd_byte", "odd_f32"] {
            let info = file.get(name).unwrap();
            u0.insert(
                name,
                info.dtype,
                info.shape.clone(),
                vec![files.piece(&file, info)],
                Arrangement::Contiguous,
            );
        }
        let mut stream = Stream::new("blocks", files, vec![u0], vec![0]);
        stream.min_mapped_bytes = 0;
        stream.settle(&weights, 0).unwrap();
        assert!(stream.mapped.first().and_then(Option::as_ref).is_some());
        {
            let mut pass = stream.pass(&weights, [0]).unwrap();
            // Both aligned tensors share one Metal buffer. The unaligned tensor
            // needs a separate read alongside the hint.
            assert_eq!(pass.advised.len(), 1);
            assert!(pass.advised.contains(&(0, 0)));
            pass.enter(0).unwrap();
            assert_eq!(
                weights.array("aligned_f32").unwrap().to_f32().unwrap(),
                aligned_f32
            );
            assert_eq!(weights.array("odd_f32").unwrap().to_f32().unwrap(), odd_f32);
            pass.leave();
        }
        assert!(stream.loaded[0]);
        assert!(stream.sliced[0]);
        {
            let mut pass = stream.pass(&weights, [0]).unwrap();
            assert!(pass.advised.is_empty());
            pass.enter(0).unwrap();
            assert_eq!(weights.array("odd_f32").unwrap().to_f32().unwrap(), odd_f32);
            pass.leave();
            assert!(pass.advised.is_empty());
        }
        // Shrinking room below `aligned_mapped + fallback` drops existing mapping even when
        // `total() <= room`.
        let aligned_len = stream.mapped[0].as_ref().unwrap().aligned_bytes();
        stream.prepare_mapped(&weights, aligned_len);
        assert!(stream.mapped.iter().all(Option::is_none));
        assert!(!stream.loaded[0]);
        assert!(!stream.sliced[0]);
        assert!(weights.array("aligned_f32").is_err());

        // Re-map, load, and verify in-place file mutation fails the next pass.
        stream.settled = None;
        stream.settle(&weights, 0).unwrap();
        assert!(stream.mapped.first().and_then(Option::as_ref).is_some());
        {
            let mut pass = stream.pass(&weights, [0]).unwrap();
            assert_eq!(pass.advised, HashSet::from([(0, 0)]));
            pass.enter(0).unwrap();
            pass.leave();
        }
        {
            use std::io::{Seek, SeekFrom};
            let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            f.seek(SeekFrom::Start(
                file.file_offset(file.get("big_i8").unwrap()),
            ))
            .unwrap();
            f.write_all(&[1, 2, 3, 4]).unwrap();
            f.sync_data().unwrap();
        }
        assert!(stream.pass(&weights, [0]).is_err());

        // Evicting drops the whole-file mapping and unloads sliced units cleanly.
        stream.keep_fitting(&weights, 0);
        assert!(stream.mapped.is_empty());
        assert!(!stream.loaded[0]);
        assert!(!stream.sliced[0]);
        assert!(weights.array("aligned_f32").is_err());
    }

    #[test]
    fn prepare_mapped_respects_loaded_regions_and_partial_heads_budget() {
        let file = SafeTensors::open(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/dit_tiny.safetensors"
        )))
        .unwrap();
        let weights = Weights::load_selected(&file, "", |_| false).unwrap();
        let mut files = Files::default();
        let mut u0 = unit("block.0");
        let mut u1 = unit("block.1");
        for info in file.tensors() {
            if !info.name.starts_with("weight.blocks.0.") {
                continue;
            }
            if info.name.ends_with(".comfy_quant") {
                continue;
            }
            u0.insert(
                &info.name,
                info.dtype,
                info.shape.clone(),
                vec![files.piece(&file, info)],
                Arrangement::Contiguous,
            );
        }
        for info in file.tensors() {
            if !info.name.starts_with("weight.blocks.1.") {
                continue;
            }
            if info.name.ends_with(".comfy_quant") {
                continue;
            }
            u1.insert(
                &info.name,
                info.dtype,
                info.shape.clone(),
                vec![files.piece(&file, info)],
                Arrangement::Contiguous,
            );
        }
        let mut stream = Stream::new("blocks", files, vec![u0, u1], vec![0, 1]);
        stream.min_mapped_bytes = 0;

        // Pre-load both units into Regions first; prepare_mapped must NOT also map the file when
        // no unloaded eligible units remain.
        stream.kept.fill(true);
        {
            let mut pass = stream.pass(&weights, 0..2).unwrap();
            pass.enter(0).unwrap();
            pass.enter(1).unwrap();
            pass.leave();
        }
        assert!(stream.loaded.iter().all(|&l| l));
        assert!(stream.sliced.iter().all(|&s| !s));
        stream.prepare_mapped(&weights, usize::MAX / 2);
        assert!(stream.mapped.iter().all(Option::is_none));
    }
}
