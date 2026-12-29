use crate::{
    Buffer, Context, Error, MemoryUse, Result,
    context::{ANY_ACCESS, Commands, HOST_READ, RawBuffer, barrier},
    program::{Program, shader},
};
use av2_bitstream::CoefRange;
use av2_dsp::transform::{Tx1d, TxKind, TxSize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::{Duration, Instant},
};

// The shader reads two 16-bit samples as one word, the first in the low half.
const _: () = assert!(cfg!(target_endian = "little"));

/// Mirrors `Block` in shaders/inverse_transform.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Block {
    /// First of the coefficients, `nonzero` columns by rows.
    coefs: u32,
    dst: u32,
    /// Row type, column type (4 bits each) and stride.
    types: u32,
    /// Columns and rows from the first one to the last with a value.
    nonzero: u32,
}

/// In the high bit of `Block::types`: add the residual to the samples of the frame
/// instead of storing it to the target. For inter blocks whose prediction no blend
/// changes afterwards. Mirrors `ADD` in shaders/inverse_transform.comp.
const ADD: u32 = 1 << 31;

impl Block {
    /// `coefs` is the position of the first of the `nonzero` columns by rows.
    fn new(
        (dst, stride): (usize, usize),
        (size, kind): (TxSize, TxKind),
        coefs: u32,
        nonzero: (usize, usize),
    ) -> (Key, Self) {
        let (w, h) = size.coded_dims();
        assert!(nonzero.0 <= w && nonzero.1 <= h);
        assert!(dst.is_multiple_of(2) && stride.is_multiple_of(2), "samples come in pairs");
        let (types, lossless) = match kind {
            TxKind::Lossy { row, col } => {
                let valid = |t: Tx1d, n| t == Tx1d::Identity || t.kernel(n).is_some();
                assert!(valid(row, w) && valid(col, h), "no {kind:?} for {size:?}");
                (row as u32 | (col as u32) << 4, false)
            }
            TxKind::Wht => {
                assert_eq!(size, TxSize::TX_4X4);
                (0, true)
            }
        };
        let block = Self {
            coefs,
            dst: dst as u32,
            types: types | (stride as u32) << 8,
            nonzero: nonzero.0 as u32 | (nonzero.1 as u32) << 16,
        };
        ((size.index(), lossless), block)
    }
}

/// (transform size, lossless): blocks that share a pipeline.
type Key = (usize, bool);

/// The transform blocks of a frame plane. Blocks must not overlap.
pub struct TransformBatch {
    /// Separate for each part that has its own commands
    parts: Vec<BTreeMap<Key, Vec<Block>>>,
    /// Blocks with coefficients from the parser. [`TransformBatch::append`] moves them to
    /// `parts`.
    stored: BTreeMap<Key, Vec<Block>>,
    /// The number of coefficients from the parser, which come before the others.
    stored_coefs: usize,
    coefs: Vec<i32>,
    /// One past the largest (x, y) that a block touches.
    extent: (usize, usize),
    stride: usize,
}

impl Default for TransformBatch {
    fn default() -> Self {
        Self::with_parts(1)
    }
}

impl TransformBatch {
    /// A batch for a frame that is split.
    pub(crate) fn with_parts(count: usize) -> Self {
        Self {
            parts: vec![BTreeMap::new(); count],
            stored: BTreeMap::new(),
            stored_coefs: 0,
            coefs: Vec::new(),
            extent: (0, 0),
            stride: 0,
        }
    }

    /// `stride` is the distance between rows of the plane, in samples.
    pub fn new(stride: usize) -> Self {
        assert!(stride.is_multiple_of(2), "rows must start on a word");
        Self { stride, ..Self::default() }
    }

    /// Adds a block at sample position (x, y). `coefs` holds the dequantized
    /// coefficients in `TxSize::coded_dims`, row by row.
    pub fn push(&mut self, (x, y): (usize, usize), size: TxSize, kind: TxKind, coefs: &[i32]) {
        assert!(x % 4 == 0 && y % 4 == 0, "transform blocks are 4-aligned");
        let (w, h) = size.dims();
        assert!(x + w <= self.stride);
        self.extent = (self.extent.0.max(x + w), self.extent.1.max(y + h));
        self.push_at(y * self.stride + x, self.stride, size, kind, coefs, false);
    }

    /// Adds a block whose first sample has the index `dst`. `add` lets the shader add
    /// the residual to the frame's samples instead of storing it.
    pub(crate) fn push_at(
        &mut self,
        dst: usize,
        stride: usize,
        size: TxSize,
        kind: TxKind,
        coefs: &[i32],
        add: bool,
    ) {
        let (w, h) = size.coded_dims();
        assert_eq!(coefs.len(), w * h);
        // Leave out the high frequencies, which are zero in most blocks.
        let (mut columns, mut rows) = (0, 0);
        for (y, row) in coefs.chunks(w).enumerate() {
            if let Some(last) = row[columns..].iter().rposition(|&c| c != 0) {
                columns += last + 1;
                rows = y + 1;
            } else if row[..columns].iter().any(|&c| c != 0) {
                rows = y + 1;
            }
        }
        if kind == TxKind::Wht {
            (columns, rows) = (w, h);
        }
        let start = self.coefs.len() as u32;
        let (key, mut block) = Block::new((dst, stride), (size, kind), start, (columns, rows));
        block.types |= u32::from(add) * ADD;
        for row in coefs.chunks(w).take(rows) {
            self.coefs.extend_from_slice(&row[..columns]);
        }
        self.parts[0].entry(key).or_default().push(block);
    }

    /// The same for a block whose coefficients are among those given to
    /// [`TransformPass::prepare`].
    pub(crate) fn push_stored(
        &mut self,
        dst: usize,
        stride: usize,
        size: TxSize,
        kind: TxKind,
        coefs: CoefRange,
        add: bool,
    ) {
        let dims = (coefs.columns.into(), coefs.rows.into());
        let (key, mut block) = Block::new((dst, stride), (size, kind), coefs.start, dims);
        block.types |= u32::from(add) * ADD;
        self.stored.entry(key).or_default().push(block);
    }

    /// Makes room for the coefficients of other batches, to avoid copies. `stored` is the
    /// number of coefficients from the parser.
    pub(crate) fn reserve<'a>(&mut self, stored: usize, others: impl Iterator<Item = &'a Self>) {
        self.stored_coefs = stored;
        self.coefs.reserve(others.map(|other| other.coefs.len()).sum());
    }

    /// Adds the blocks of another batch for the same plane to a part.
    pub(crate) fn append(&mut self, part: usize, other: Self) {
        let start = (self.stored_coefs + self.coefs.len()) as u32;
        self.coefs.extend_from_slice(&other.coefs);
        for (key, blocks) in other.parts.into_iter().flatten() {
            let moved = blocks.into_iter().map(|b| Block { coefs: b.coefs + start, ..b });
            self.parts[part].entry(key).or_default().extend(moved);
        }
        for (key, blocks) in other.stored {
            self.parts[part].entry(key).or_default().extend(blocks);
        }
        let (w, h) = other.extent;
        self.extent = (self.extent.0.max(w), self.extent.1.max(h));
    }
}

/// All kernels in the order that kernel_offset() in the shader expects: by size,
/// then DCT, ADST, FDST, DDTX. There is no DDTX of size 4 (its slot is zero) and
/// size 32 has only the DCT.
pub(crate) fn kernel_table() -> Vec<i32> {
    let mut table = Vec::new();
    for size in [4, 8, 16, 32] {
        for kind in [Tx1d::Dct, Tx1d::Adst, Tx1d::Fdst, Tx1d::Ddtx] {
            match kind.kernel(size) {
                Some(kernel) => table.extend(kernel.iter().map(|&v| i32::from(v))),
                None if size == 32 => {}
                None => table.resize(table.len() + size * size, 0),
            }
        }
    }
    table
}

/// Where the time of one [`TransformPass::run`] went.
#[derive(Clone, Copy, Debug, Default)]
pub struct RunTimes {
    /// Creating buffers. Close to zero when those of an earlier run fit.
    pub allocate: Duration,
    /// Copying the input to buffers.
    pub upload: Duration,
    /// From the submission until the queue is idle.
    pub submit: Duration,
    /// Copying the result from the mapped buffer.
    pub readback: Duration,
    /// Time of the dispatches on the device, if it supports timestamps.
    pub gpu: Option<Duration>,
    /// Time on the device for copying the result to host memory.
    pub gpu_copy: Option<Duration>,
}

/// The inverse transform stage: adds residuals to a predicted plane.
pub struct TransformPass {
    context: Arc<Context>,
    kernels: Buffer<i32>,
    program: Program,
    /// Indices of the shaders in `program`.
    shaders: BTreeMap<Key, usize>,
    /// Whether residuals are stored instead of added to samples.
    store: bool,
    // Kept between runs, because allocating is slow.
    blocks: Option<Buffer<Block>>,
    coefs: Option<Buffer<i32>>,
    samples: Option<Buffer<u16>>,
    result: Option<Buffer<u16>>,
    times: RunTimes,
}

impl TransformPass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Self::with_output(context, false)
    }

    /// A pass that stores the residuals instead of adding them to samples.
    pub(crate) fn for_residuals(context: &Arc<Context>) -> Result<Self> {
        Self::with_output(context, true)
    }

    fn with_output(context: &Arc<Context>, store: bool) -> Result<Self> {
        let limits = &context.limits;
        if limits.max_compute_work_group_invocations < 64
            || limits.max_compute_work_group_size[0] < 64
            || limits.max_compute_shared_memory_size < 4096
        {
            return Err(Error::Limit("compute workgroup"));
        }
        Ok(Self {
            kernels: Buffer::from_slice(context, &kernel_table())?,
            context: context.clone(),
            program: Program::new(context, 5, 12, &[])?,
            shaders: BTreeMap::new(),
            store,
            blocks: None,
            coefs: None,
            samples: None,
            result: None,
            times: RunTimes::default(),
        })
    }

    /// Creates the pipelines that do not exist yet.
    fn add_shaders(&mut self, keys: impl Iterator<Item = Key>) -> Result<()> {
        let missing: BTreeSet<Key> = keys.filter(|key| !self.shaders.contains_key(key)).collect();
        if missing.is_empty() {
            return Ok(());
        }
        let constants = |key: &Key| {
            let size = TxSize::from_index(key.0).expect("keys come from a TxSize");
            let (log2_w, log2_h) = size.log2_dims();
            let (row_shift, col_shift) = size.shifts();
            [log2_w, log2_h, row_shift, col_shift, u32::from(key.1), u32::from(self.store)]
        };
        let constants: Vec<_> = missing.iter().map(constants).collect();
        let shaders: Vec<_> =
            constants.iter().map(|c| (shader!("inverse_transform"), &c[..])).collect();
        let first = self.program.add(&shaders)?;
        self.shaders.extend(missing.into_iter().zip(first..));
        Ok(())
    }

    /// Creates the pipelines of all blocks that are not lossless.
    pub(crate) fn add_common_shaders(&mut self) -> Result<()> {
        self.add_shaders(TxSize::all().map(|size| (size.index(), false)))
    }

    /// The times of the last run that succeeded.
    pub fn times(&self) -> RunTimes {
        self.times
    }

    /// Uploads a batch and creates the pipelines it needs. No submission may use the last one.
    /// `stored` are the coefficients from the parser, as many as the batch expects.
    pub(crate) fn prepare(&mut self, batch: &TransformBatch, stored: &[i32]) -> Result<()> {
        assert_eq!(stored.len(), batch.stored_coefs);
        self.add_shaders(batch.parts.iter().flat_map(BTreeMap::keys).copied())?;
        let context = &self.context;
        let start = Instant::now();
        let count = batch.parts.iter().flat_map(BTreeMap::values).map(Vec::len).sum();
        let blocks = Buffer::reserve(&mut self.blocks, context, count, MemoryUse::Upload)?;
        let coef_count = stored.len() + batch.coefs.len();
        let coefs = Buffer::reserve(&mut self.coefs, context, coef_count, MemoryUse::Upload)?;
        self.times.allocate = start.elapsed();

        let start = Instant::now();
        let mut at = 0;
        for group in batch.parts.iter().flat_map(BTreeMap::values) {
            blocks.write(at, group);
            at += group.len();
        }
        coefs.write(0, stored);
        coefs.write(stored.len(), &batch.coefs);
        self.times.upload = start.elapsed();
        Ok(())
    }

    /// Sets where the prepared batch stores its residuals (`target`), and the samples of
    /// the frame (`frame`) that blocks with [`ADD`] add to.
    pub(crate) fn set_targets(&self, target: RawBuffer, frame: RawBuffer) {
        let (Some(blocks), Some(coefs)) = (&self.blocks, &self.coefs) else {
            panic!("prepare() comes first");
        };
        self.program.set_buffers(&[blocks.raw, coefs.raw, self.kernels.raw, target, frame]);
    }

    /// Records the transforms of a part of the prepared batch.
    pub(crate) fn record(
        &self,
        commands: Commands,
        batch: &TransformBatch,
        part: usize,
        bit_depth: u32,
    ) {
        assert!(matches!(bit_depth, 8 | 10));
        let max_groups = self.context.limits.max_compute_work_group_count[0] as usize;
        let earlier = batch.parts[..part].iter().flat_map(BTreeMap::values);
        let mut first = earlier.map(Vec::len).sum::<usize>() as i32;
        for (key, blocks) in &batch.parts[part] {
            self.program.bind(commands, self.shaders[key]);
            let (w, h) = TxSize::from_index(key.0).unwrap().coded_dims();
            let per_group = (64 / (w * h)).max(1);
            // Blocks do not overlap, so dispatches need no barriers between them.
            for chunk in blocks.chunks(max_groups.saturating_mul(per_group)) {
                let count = chunk.len();
                self.program.push(commands, 0, &[first, count as i32, bit_depth as i32]);
                self.program.dispatch(commands, (count.div_ceil(per_group), 1));
                first += count as i32;
            }
        }
    }

    /// Adds the residuals of `batch` to `plane`, whose rows are `batch.stride`
    /// samples apart, and waits for the result.
    pub fn run(&mut self, batch: &TransformBatch, bit_depth: u32, plane: &mut [u16]) -> Result<()> {
        // Rows below the last block stay as they are.
        let plane = &mut plane[..batch.extent.1 * batch.stride];
        if batch.parts.iter().all(BTreeMap::is_empty) {
            return Ok(());
        }
        let context = self.context.clone();
        let start = Instant::now();
        let samples = Buffer::reserve(&mut self.samples, &context, plane.len(), MemoryUse::Upload)?;
        let target = samples.raw;
        let result =
            Buffer::reserve(&mut self.result, &context, plane.len(), MemoryUse::Readback)?.raw;
        let allocated = start.elapsed();
        let start = Instant::now();
        samples.write(0, plane);
        let uploaded = start.elapsed();
        self.prepare(batch, &[])?;
        self.set_targets(target, target);
        let mut times = self.times;
        times.allocate += allocated;
        times.upload += uploaded;

        let (submit, gpu) = context.run(None, |commands| {
            context.write_timestamp(commands, 0);
            self.record(commands, batch, 0, bit_depth);
            context.write_timestamp(commands, 1);
            context.copy_buffer(commands, target, result, size_of_val(plane) as u64);
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
            context.write_timestamp(commands, 2);
        })?;
        times.submit = submit;
        if let Some([gpu, gpu_copy]) = gpu {
            (times.gpu, times.gpu_copy) = (Some(gpu), Some(gpu_copy));
        }

        let start = Instant::now();
        if let Some(result) = &self.result {
            result.read(0, plane)?;
        }
        times.readback = start.elapsed();
        self.times = times;
        Ok(())
    }
}
