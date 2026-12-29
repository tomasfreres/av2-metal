//! The Metal implementation of the interface in `src/context.rs`. The passes above both are
//! the same, so the names and the rules for synchronization follow Vulkan:
//!
//! - A queue has a timeline, which is an [`MTLSharedEvent`]. Submissions signal the next value.
//! - The commands of a queue run in order. A fence that every encoder waits for and updates
//!   does this, because the buffers have no hazard tracking.
//! - Dispatches of one encoder run at the same time unless there is a [`barrier`].
use crate::{Result, metal::program::Pipelines};
use block2::RcBlock;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::*;
use std::{
    cell::RefCell,
    ffi::c_void,
    ops::Range,
    ptr::NonNull,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

// MTLCreateSystemDefaultDevice needs this framework.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

type Obj<T> = Retained<ProtocolObject<T>>;

#[derive(Debug)]
pub enum Error {
    /// There is no Metal device, or its name does not match the filter.
    NoDevice,
    /// The size of a request exceeds a limit of the device.
    Limit(&'static str),
    /// Metal could not create something, or a command buffer failed.
    Metal(String),
    /// The stream is damaged or uses something that is not supported.
    Stream(av2_bitstream::Error),
    /// A thread could not start.
    Thread(std::io::Error),
    /// A thread of the decoder stopped after an internal error.
    Stopped,
}

impl From<av2_bitstream::Error> for Error {
    fn from(e: av2_bitstream::Error) -> Self {
        Self::Stream(e)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoDevice => f.write_str("no suitable Metal device"),
            Self::Limit(what) => write!(f, "device limit exceeded: {what}"),
            Self::Metal(e) => write!(f, "Metal error: {e}"),
            Self::Stream(e) => write!(f, "{e}"),
            Self::Thread(e) => write!(f, "cannot start a thread: {e}"),
            Self::Stopped => f.write_str("the decoder stopped after an internal error"),
        }
    }
}

impl std::error::Error for Error {}

fn missing(what: &str) -> Error {
    Error::Metal(format!("cannot create a {what}"))
}

/// Timestamps that a submission can write, see [`Context::write_timestamp`].
const TIMESTAMPS: usize = 16;
/// Encoders with timestamps in a submission.
const TIMED_ENCODERS: usize = 256;
const DEFAULT_QUEUES: usize = 4;
/// Command buffers of a queue that can wait for the device.
const MAX_COMMAND_BUFFERS: usize = 256;
/// Indices of buffers for the push constants, the first workgroup and the sizes of the buffers.
const PUSH_INDEX: usize = 28;
const BASE_INDEX: usize = 27;
const SIZES_INDEX: usize = 26;
pub(crate) const PUSH_WORDS: usize = 32;
pub(crate) const MAX_BINDINGS: usize = 10;

/// The limits that the passes check, with the names of Vulkan.
pub(crate) struct Limits {
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_shared_memory_size: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub max_storage_buffer_range: u32,
}

/// Only there so that [`barrier`] has the same arguments as with Vulkan.
pub(crate) struct Device(pub(crate) Obj<dyn MTLDevice>);

/// A Metal device with its command queues.
///
/// `AV2_QUEUES` sets how many queues are used. For Metal's own checks set
/// `MTL_DEBUG_LAYER=1` and `MTL_SHADER_VALIDATION=1`.
pub struct Context {
    pub(crate) device: Device,
    pub(crate) limits: Limits,
    name: String,
    /// Metal does not promise that a threadgroup makes progress while another one waits for
    /// it, and a device that hangs also stops the desktop.
    pub(crate) runs_all_workgroups: bool,
    /// Kept between frames
    pub(crate) writers: crate::predict::WriterPool,
    queues: Vec<Queue>,
    pipelines: Mutex<Pipelines>,
    /// Whether submissions measure times, which needs more encoders
    is_timed: AtomicBool,
    failure: Arc<Mutex<Option<String>>>,
    /// Dropped objects that Metal still needs, with the last submission of each queue then
    retired: Mutex<Vec<(Vec<u64>, Retired)>>,
}

/// The value is only there to be dropped later.
#[allow(dead_code)]
enum Retired {
    Buffer(Obj<dyn MTLBuffer>),
    Samples(Samples),
}

// Metal's buffers can be used by several threads.
unsafe impl Send for Retired {}

impl Context {
    pub fn new() -> Result<Arc<Self>> {
        Self::with_device_filter(std::env::var("AV2_GPU").ok())
    }

    /// Like [`Context::new`], but the device name filter is passed instead of read
    /// from `AV2_GPU`. `None` accepts every device.
    pub fn with_device_filter(filter: Option<String>) -> Result<Arc<Self>> {
        let wanted = filter.unwrap_or_default().to_lowercase();
        let device = MTLCreateSystemDefaultDevice().ok_or(Error::NoDevice)?;
        let name = device.name().to_string();
        if !name.to_lowercase().contains(&wanted) {
            return Err(Error::NoDevice);
        }
        if !device.supportsFamily(MTLGPUFamily::Metal3) {
            return Err(Error::Limit("the device does not support Metal 3"));
        }
        let size = device.maxThreadsPerThreadgroup();
        let clamp = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        let limits = Limits {
            max_compute_work_group_invocations: clamp(size.width),
            max_compute_work_group_size: [size.width, size.height, size.depth].map(clamp),
            max_compute_work_group_count: [i32::MAX as u32; 3],
            max_compute_shared_memory_size: clamp(device.maxThreadgroupMemoryLength()),
            max_per_stage_descriptor_storage_buffers: MAX_BINDINGS as u32,
            max_storage_buffer_range: clamp(device.maxBufferLength()),
        };
        let queue = |_| {
            Ok(Queue {
                raw: device
                    .newCommandQueueWithMaxCommandBufferCount(MAX_COMMAND_BUFFERS)
                    .ok_or(missing("command queue"))?,
                last: Mutex::new(0),
                released: Arc::default(),
                timeline: device.newSharedEvent().ok_or(missing("shared event"))?,
                fence: device.newFence().ok_or(missing("fence"))?,
            })
        };
        let count = crate::env_usize("AV2_QUEUES", DEFAULT_QUEUES);
        Ok(Arc::new(Self {
            queues: (0..count).map(queue).collect::<Result<_>>()?,
            device: Device(device),
            limits,
            name,
            runs_all_workgroups: false,
            writers: Default::default(),
            pipelines: Mutex::default(),
            is_timed: AtomicBool::new(false),
            failure: Arc::default(),
            retired: Mutex::default(),
        }))
    }

    pub fn device_name(&self) -> &str {
        &self.name
    }

    pub(crate) fn pipelines(&self) -> MutexGuard<'_, Pipelines> {
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Always zero: Metal's validation layers stop the process instead.
    pub fn validation_errors(&self) -> u32 {
        0
    }

    /// Lets submissions that start later measure the times of their steps. Metal only has
    /// timestamps between encoders, so that this makes them a bit slower.
    pub fn measure_steps(&self) {
        self.is_timed.store(true, Ordering::Relaxed);
    }

    /// Records the time at which all earlier commands have finished. Each index below
    /// `TIMESTAMPS` can be used once between resets of a [`Submission`].
    pub(crate) fn write_timestamp(&self, commands: Commands, index: u32) {
        commands.0.write_timestamp(index as usize);
    }

    /// Copies the first `size` bytes between buffers, after all earlier commands
    /// and before all later ones on the device.
    pub(crate) fn copy_buffer(
        &self,
        commands: Commands,
        from: RawBuffer,
        to: RawBuffer,
        size: u64,
    ) {
        self.copy_ranges(commands, from, to, std::iter::once(0..size));
    }

    /// Like [`Context::copy_buffer`] for some ranges of bytes, which stay where they are.
    pub(crate) fn copy_ranges(
        &self,
        commands: Commands,
        from: RawBuffer,
        to: RawBuffer,
        ranges: impl Iterator<Item = Range<u64>>,
    ) {
        for range in ranges.filter(|range| !range.is_empty()) {
            let (at, size) = (range.start as usize, (range.end - range.start) as usize);
            commands.0.blit(|encoder| unsafe {
                encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    from.get(),
                    at,
                    to.get(),
                    at,
                    size,
                );
            });
        }
    }

    /// Fills a buffer with zeros, after all earlier commands and before all later ones
    /// on the device.
    pub(crate) fn clear_buffer(&self, commands: Commands, buffer: RawBuffer) {
        commands.0.blit(|encoder| {
            let buffer = unsafe { buffer.get() };
            encoder.fillBuffer_range_value(buffer, NSRange::new(0, buffer.length()), 0);
        });
    }

    /// Declares buffers that the shaders of this submission read through their addresses.
    pub(crate) fn use_buffers(
        &self,
        commands: Commands,
        buffers: impl IntoIterator<Item = RawBuffer>,
    ) {
        commands.0.state.borrow_mut().used.extend(buffers);
    }

    /// Records commands, submits them after `after`, and waits until they finish. Returns the
    /// host time from the submission until then, and the times between the timestamps
    /// 0 to `N`. The commands must have written these.
    pub(crate) fn run<const N: usize>(
        self: &Arc<Self>,
        after: Option<Point>,
        record: impl FnOnce(Commands),
    ) -> Result<(Duration, Option<[Duration; N]>)> {
        let mut submission = Submission::with_timing(self, N > 0)?;
        let start = Instant::now();
        submission.submit(self.choose_queue(after), after, record)?;
        submission.wait()?;
        Ok((start.elapsed(), submission.timestamp_deltas()?))
    }

    /// The best queue for commands that need the result of `after`: the queue of one that is
    /// not complete, if nothing else would come before them there, or else the one with the
    /// least work.
    pub(crate) fn choose_queue(&self, after: impl IntoIterator<Item = Point>) -> usize {
        let waiting = |queue: &Queue| queue.last().saturating_sub(queue.timeline.signaledValue());
        let is_pending = |point: &Point| {
            let queue = &self.queues[point.queue];
            queue.last() == point.number && waiting(queue) > 0
        };
        let pending = after.into_iter().filter(is_pending).last();
        // The first one is for urgent work.
        let first = usize::from(self.queues.len() > 1);
        let least = || (first..self.queues.len()).min_by_key(|&i| waiting(&self.queues[i]));
        pending.map(|point| point.queue).or_else(least).unwrap_or(0)
    }

    /// The queue for short commands whose result the host waits for.
    pub(crate) const URGENT_QUEUE: usize = 0;

    /// None: the host and the device share the memory, so that shaders write the results to
    /// where the host reads them.
    pub(crate) fn copy_queue(&self) -> Option<usize> {
        None
    }

    /// Keeps `object` until Metal has finished with all command buffers so far. The timeline
    /// is not enough for that: a command buffer signals it shortly before its own end, and it
    /// does not keep what it uses.
    fn retire(&self, object: Retired) {
        let last: Vec<u64> = self.queues.iter().map(Queue::last).collect();
        self.retired.lock().unwrap_or_else(|e| e.into_inner()).push((last, object));
        self.release_retired();
    }

    fn release_retired(&self) {
        let is_needed = |(last, _): &mut (Vec<u64>, Retired)| {
            last.iter().zip(&self.queues).any(|(&last, queue)| queue.released() < last)
        };
        self.retired.lock().unwrap_or_else(|e| e.into_inner()).retain_mut(is_needed);
    }

    /// Waits until this submission and all before it on its queue are complete.
    pub(crate) fn wait(&self, point: Point) -> Result<()> {
        let timeline = &self.queues[point.queue].timeline;
        loop {
            let is_done = timeline.signaledValue() >= point.number
                || timeline.waitUntilSignaledValue_timeoutMS(point.number, 1000);
            // After an error, the event may never come.
            if let Some(e) = &*self.failure.lock().unwrap_or_else(|e| e.into_inner()) {
                return Err(Error::Metal(e.clone()));
            }
            if is_done {
                return Ok(());
            }
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // The command buffers do not keep the pipelines and fences either. Every submission
        // was waited for, so that this takes no time to speak of.
        while self.queues.iter().any(|queue| queue.released() < queue.last()) {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
}

/// A queue with the number of its last submission.
struct Queue {
    raw: Obj<dyn MTLCommandQueue>,
    last: Mutex<u64>,
    /// The number of the last submission that is complete.
    timeline: Obj<dyn MTLSharedEvent>,
    /// The number of the last submission whose objects Metal does not need any more.
    released: Arc<AtomicU64>,
    /// Puts the encoders of the queue in order.
    fence: Obj<dyn MTLFence>,
}

impl Queue {
    fn last(&self) -> u64 {
        *self.last.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn released(&self) -> u64 {
        self.released.load(Ordering::Acquire)
    }
}

/// The end of a submission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Point {
    queue: usize,
    number: u64,
}

/// A buffer without its lifetime, like a handle of Vulkan. The owner of the [`Buffer`] keeps it
/// until the device is done with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawBuffer(*const ProtocolObject<dyn MTLBuffer>);

// Metal's buffers can be used by several threads.
unsafe impl Send for RawBuffer {}
unsafe impl Sync for RawBuffer {}

impl RawBuffer {
    pub fn null() -> Self {
        Self(std::ptr::null::<ProtocolObject<dyn MTLBuffer>>())
    }

    /// The buffer must still exist.
    unsafe fn get<'a>(self) -> &'a ProtocolObject<dyn MTLBuffer> {
        assert!(!self.0.is_null(), "the buffer exists");
        unsafe { &*self.0 }
    }
}

/// What the next dispatch uses.
#[derive(Clone)]
pub(crate) struct Bound {
    pub pipeline: Obj<dyn MTLComputePipelineState>,
    pub threads: MTLSize,
    pub buffers: [Option<RawBuffer>; MAX_BINDINGS],
}

enum Encoder {
    Compute(Obj<dyn MTLComputeCommandEncoder>),
    Blit(Obj<dyn MTLBlitCommandEncoder>),
}

struct State {
    encoder: Option<Encoder>,
    bound: Option<Bound>,
    push: [i32; PUSH_WORDS],
    /// Whether the encoder does not have the latest value yet
    is_bound_new: bool,
    is_push_new: bool,
    base: Option<[u32; 2]>,
    used: Vec<RawBuffer>,
}

/// The device writes to it, and the host only reads it after that.
#[derive(Clone)]
struct Samples(Obj<dyn MTLCounterSampleBuffer>);

unsafe impl Send for Samples {}
unsafe impl Sync for Samples {}

/// Timestamps of a submission.
struct Timing {
    samples: Samples,
    /// The number of samples in use: two for each encoder
    count: usize,
    /// The sample of each timestamp
    marks: [Option<usize>; TIMESTAMPS],
}

pub(crate) struct Recorder<'a> {
    commands: Obj<dyn MTLCommandBuffer>,
    fence: &'a ProtocolObject<dyn MTLFence>,
    state: RefCell<State>,
    timing: Option<RefCell<&'a mut Timing>>,
}

/// Commands that are being recorded.
#[derive(Clone, Copy)]
pub(crate) struct Commands<'a>(&'a Recorder<'a>);

impl Commands<'_> {
    pub fn bind(self, bound: Bound) {
        let mut state = self.0.state.borrow_mut();
        state.bound = Some(bound);
        state.is_bound_new = true;
    }

    pub fn push(self, at: usize, values: &[i32]) {
        let mut state = self.0.state.borrow_mut();
        state.push[at..at + values.len()].copy_from_slice(values);
        state.is_push_new = true;
    }

    /// `first` is added to the position of each workgroup.
    pub fn dispatch(self, first: [u32; 2], groups: [usize; 2]) {
        if groups.contains(&0) {
            return;
        }
        self.0.with_compute(|encoder, state| {
            let bound = state.bound.as_ref().expect("bind() comes first");
            let set = |index, words: &[u32]| unsafe {
                let data = NonNull::from(words).cast::<c_void>();
                encoder.setBytes_length_atIndex(data, size_of_val(words), index);
            };
            if state.is_bound_new {
                encoder.setComputePipelineState(&bound.pipeline);
                let mut sizes = [0; MAX_BINDINGS];
                for (i, buffer) in bound.buffers.iter().enumerate() {
                    let Some(buffer) = buffer else { continue };
                    let buffer = unsafe { buffer.get() };
                    sizes[i] = buffer.length() as u32;
                    unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, i) };
                }
                set(SIZES_INDEX, &sizes);
            }
            if state.is_push_new {
                set(PUSH_INDEX, &state.push.map(|v| v as u32));
            }
            if state.base != Some(first) {
                set(BASE_INDEX, &first);
            }
            let groups = MTLSize { width: groups[0], height: groups[1], depth: 1 };
            encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, bound.threads);
            (state.is_bound_new, state.is_push_new, state.base) = (false, false, Some(first));
        });
    }
}

impl Recorder<'_> {
    fn end(&self, state: &mut State) {
        match state.encoder.take() {
            Some(Encoder::Compute(encoder)) => {
                encoder.updateFence(self.fence);
                encoder.endEncoding();
            }
            Some(Encoder::Blit(encoder)) => {
                encoder.updateFence(self.fence);
                encoder.endEncoding();
            }
            None => {}
        }
    }

    /// Samples for the next encoder: the start and the end.
    fn next_samples(&self) -> Option<(Samples, usize)> {
        let mut timing = self.timing.as_ref()?.borrow_mut();
        let first = timing.count;
        (first + 2 <= TIMED_ENCODERS * 2).then(|| {
            timing.count += 2;
            (timing.samples.clone(), first)
        })
    }

    fn with_compute(
        &self,
        record: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>, &mut State),
    ) {
        let state = &mut *self.state.borrow_mut();
        if !matches!(state.encoder, Some(Encoder::Compute(_))) {
            self.end(state);
            let pass = MTLComputePassDescriptor::new();
            pass.setDispatchType(MTLDispatchType::Concurrent);
            if let Some((samples, first)) = self.next_samples() {
                let attachments = pass.sampleBufferAttachments();
                let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
                attachment.setSampleBuffer(Some(&samples.0));
                unsafe {
                    attachment.setStartOfEncoderSampleIndex(first);
                    attachment.setEndOfEncoderSampleIndex(first + 1);
                }
            }
            let encoder = self.commands.computeCommandEncoderWithDescriptor(&pass);
            let encoder = encoder.expect("the command buffer is not committed");
            encoder.waitForFence(self.fence);
            for buffer in &state.used {
                let buffer = unsafe { buffer.get() };
                encoder.useResource_usage(ProtocolObject::from_ref(buffer), MTLResourceUsage::Read);
            }
            state.encoder = Some(Encoder::Compute(encoder));
            (state.is_bound_new, state.is_push_new, state.base) = (true, true, None);
        }
        let Some(Encoder::Compute(encoder)) = &state.encoder else { unreachable!() };
        let encoder = encoder.clone();
        record(&encoder, state);
    }

    fn blit(&self, record: impl FnOnce(&ProtocolObject<dyn MTLBlitCommandEncoder>)) {
        let state = &mut *self.state.borrow_mut();
        if !matches!(state.encoder, Some(Encoder::Blit(_))) {
            self.end(state);
            let pass = MTLBlitPassDescriptor::new();
            if let Some((samples, first)) = self.next_samples() {
                let attachments = pass.sampleBufferAttachments();
                let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
                attachment.setSampleBuffer(Some(&samples.0));
                unsafe {
                    attachment.setStartOfEncoderSampleIndex(first);
                    attachment.setEndOfEncoderSampleIndex(first + 1);
                }
            }
            let encoder = self.commands.blitCommandEncoderWithDescriptor(&pass);
            let encoder = encoder.expect("the command buffer is not committed");
            encoder.waitForFence(self.fence);
            state.encoder = Some(Encoder::Blit(encoder));
        }
        let Some(Encoder::Blit(encoder)) = &state.encoder else { unreachable!() };
        record(encoder);
    }

    fn write_timestamp(&self, index: usize) {
        let Some(timing) = &self.timing else { return };
        self.end(&mut self.state.borrow_mut());
        let mut timing = timing.borrow_mut();
        // The end of the last encoder, or the start of the first one.
        timing.marks[index] = Some(timing.count.saturating_sub(1));
    }
}

/// Command buffers that the device may still execute.
pub(crate) struct Submission {
    context: Arc<Context>,
    timing: Option<Timing>,
    /// The last one on each queue
    last: Vec<Point>,
}

impl Submission {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Self::with_timing(context, true)
    }

    /// For [`Context::copy_queue`].
    pub fn for_copies(context: &Arc<Context>) -> Result<Self> {
        Self::with_timing(context, false)
    }

    fn with_timing(context: &Arc<Context>, has_timestamps: bool) -> Result<Self> {
        let is_timed = has_timestamps && context.is_timed.load(Ordering::Relaxed);
        let timing = is_timed.then(|| context.timing()).transpose()?.flatten();
        Ok(Self { context: context.clone(), timing, last: Vec::new() })
    }

    /// Waits until everything is complete and makes room for new commands.
    pub fn reset(&mut self) -> Result<()> {
        self.wait()?;
        self.last.clear();
        if let Some(timing) = &mut self.timing {
            (timing.count, timing.marks) = (0, Default::default());
        }
        Ok(())
    }

    /// Waits until everything that was submitted since the last reset is complete.
    pub fn wait(&self) -> Result<()> {
        self.last.iter().try_for_each(|&point| self.context.wait(point))
    }

    /// Records and submits commands. They start after all commands of earlier submissions
    /// to the same queue and of those in `after`, and see their writes.
    pub fn submit(
        &mut self,
        queue: usize,
        after: impl IntoIterator<Item = Point>,
        record: impl FnOnce(Commands),
    ) -> Result<Point> {
        autoreleasepool(|_| {
            let context = &self.context;
            let target = &context.queues[queue];
            // The owners of the buffers wait for the device, and Context::retire does the rest.
            let commands = target.raw.commandBufferWithUnretainedReferences();
            let commands = commands.ok_or(missing("command buffer"))?;

            // The last submission of each other queue.
            let mut numbers = vec![0; context.queues.len()];
            for point in after.into_iter().filter(|point| point.queue != queue) {
                numbers[point.queue] = point.number.max(numbers[point.queue]);
            }
            for (queue, number) in context.queues.iter().zip(numbers) {
                if number > queue.timeline.signaledValue() {
                    let event = ProtocolObject::from_ref(&*queue.timeline);
                    commands.encodeWaitForEvent_value(event, number);
                }
            }

            let recorder = Recorder {
                commands: commands.clone(),
                fence: &target.fence,
                state: RefCell::new(State {
                    encoder: None,
                    bound: None,
                    push: [0; PUSH_WORDS],
                    is_bound_new: true,
                    is_push_new: true,
                    base: None,
                    used: Vec::new(),
                }),
                timing: self.timing.as_mut().map(RefCell::new),
            };
            record(Commands(&recorder));
            recorder.end(&mut recorder.state.borrow_mut());

            let mut last = target.last.lock().unwrap_or_else(|e| e.into_inner());
            *last += 1;
            let (failure, released, number) =
                (context.failure.clone(), target.released.clone(), *last);
            let handler =
                RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                    if let Some(e) = unsafe { done.as_ref() }.error() {
                        let mut failure = failure.lock().unwrap_or_else(|e| e.into_inner());
                        failure.get_or_insert_with(|| e.localizedDescription().to_string());
                    }
                    released.fetch_max(number, Ordering::Release);
                });
            unsafe { commands.addCompletedHandler(RcBlock::as_ptr(&handler)) };
            let event = ProtocolObject::from_ref(&*target.timeline);
            commands.encodeSignalEvent_value(event, *last);
            commands.commit();
            let point = Point { queue, number: *last };
            drop(last);
            context.release_retired();
            self.last.retain(|last| last.queue != queue);
            self.last.push(point);
            Ok(point)
        })
    }

    /// The times between the timestamps 0 to `N` since the last reset, if
    /// [`Context::measure_steps`] was called before and they were written.
    pub fn timestamp_deltas<const N: usize>(&self) -> Result<Option<[Duration; N]>> {
        let Some(timing) = self.timing.as_ref().filter(|timing| N > 0 && timing.count > 0) else {
            return Ok(None);
        };
        let marks: Option<Vec<usize>> = timing.marks[..=N].iter().copied().collect();
        let Some(marks) = marks else { return Ok(None) };
        let range = NSRange::new(0, timing.count);
        let data = unsafe { timing.samples.0.resolveCounterRange(range) };
        let data = data.ok_or(missing("timestamp"))?.to_vec();
        // In nanoseconds
        let ticks: Vec<_> = data.as_chunks().0.iter().map(|v| u64::from_ne_bytes(*v)).collect();
        Ok(Some(std::array::from_fn(|i| {
            Duration::from_nanos(ticks[marks[i + 1]].saturating_sub(ticks[marks[i]]))
        })))
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        // An error means that the device failed, so nothing is running.
        let _ = self.wait();
        if let Some(timing) = self.timing.take() {
            self.context.retire(Retired::Samples(timing.samples));
        }
    }
}

impl Context {
    /// `None` if the device has no timestamps.
    fn timing(&self) -> Result<Option<Timing>> {
        let device = &self.device.0;
        if !device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
            return Ok(None);
        }
        let sets = device.counterSets();
        let name = NSString::from_str("timestamp");
        let Some(set) = sets.and_then(|sets| sets.iter().find(|set| set.name() == name)) else {
            return Ok(None);
        };
        let info = MTLCounterSampleBufferDescriptor::new();
        info.setCounterSet(Some(&set));
        info.setStorageMode(MTLStorageMode::Shared);
        unsafe { info.setSampleCount(TIMED_ENCODERS * 2) };
        let samples = device.newCounterSampleBufferWithDescriptor_error(&info);
        let samples = samples.map_err(|e| Error::Metal(e.localizedDescription().to_string()))?;
        Ok(Some(Timing { samples: Samples(samples), count: 0, marks: Default::default() }))
    }
}

/// Who writes before a [`barrier`] or reads after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Access {
    Device,
    Host,
}

pub(crate) const SHADER_ACCESS: Access = Access::Device;
pub(crate) const ANY_ACCESS: Access = Access::Device;
pub(crate) const ALL_WRITES: Access = Access::Device;
pub(crate) const HOST_READ: Access = Access::Host;

/// Makes writes of earlier commands visible to later ones. The host sees them when the
/// submission is complete.
pub(crate) fn barrier(_: &Device, commands: Commands, _: Access, to: Access) {
    if to == Access::Host {
        return;
    }
    // The fence is enough between encoders.
    if let Some(Encoder::Compute(encoder)) = &commands.0.state.borrow().encoder {
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }
}

/// What a [`Buffer`] is for, which decides its memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryUse {
    /// Written by the host and used by shaders.
    Upload,
    /// Used by the device only.
    Device,
    /// Written by the device and read by the host.
    Readback,
}

/// A storage buffer with room for `capacity` values of `T`. It is mapped unless
/// it is for [`MemoryUse::Device`].
pub struct Buffer<T: Copy> {
    context: Arc<Context>,
    owner: Obj<dyn MTLBuffer>,
    pub(crate) raw: RawBuffer,
    memory_use: MemoryUse,
    data: *mut T,
    capacity: usize,
}

// The mapped memory belongs to the buffer. Writing to it needs a mutable reference.
unsafe impl<T: Copy + Send> Send for Buffer<T> {}
unsafe impl<T: Copy + Sync> Sync for Buffer<T> {}

impl<T: Copy> Drop for Buffer<T> {
    fn drop(&mut self) {
        self.context.retire(Retired::Buffer(self.owner.clone()));
    }
}

impl<T: Copy> Buffer<T> {
    pub fn new(context: &Arc<Context>, capacity: usize, memory_use: MemoryUse) -> Result<Self> {
        let size = (capacity as u64 * size_of::<T>() as u64).max(4).next_multiple_of(16);
        if size > u64::from(context.limits.max_storage_buffer_range) {
            return Err(Error::Limit("maxBufferLength"));
        }
        let mode = match memory_use {
            MemoryUse::Device => MTLResourceOptions::StorageModePrivate,
            MemoryUse::Upload | MemoryUse::Readback => MTLResourceOptions::StorageModeShared,
        };
        let options = mode | MTLResourceOptions::HazardTrackingModeUntracked;
        let owner = context.device.0.newBufferWithLength_options(size as usize, options);
        let owner = owner.ok_or(missing("buffer"))?;
        let data = match memory_use {
            MemoryUse::Device => std::ptr::null_mut(),
            MemoryUse::Upload | MemoryUse::Readback => owner.contents().as_ptr().cast(),
        };
        let raw = RawBuffer(&*owner);
        Ok(Self { context: context.clone(), owner, raw, memory_use, data, capacity })
    }

    pub fn from_slice(context: &Arc<Context>, data: &[T]) -> Result<Self> {
        let mut buffer = Self::new(context, data.len(), MemoryUse::Upload)?;
        buffer.write(0, data);
        Ok(buffer)
    }

    /// Makes `slot` hold a buffer with room for `len` values and returns it. An
    /// existing buffer is kept if it is large enough and has the same use;
    /// otherwise its contents are lost.
    pub fn reserve<'a>(
        slot: &'a mut Option<Self>,
        context: &Arc<Context>,
        len: usize,
        memory_use: MemoryUse,
    ) -> Result<&'a mut Self> {
        if slot.as_ref().is_none_or(|b| b.capacity < len || b.memory_use != memory_use) {
            // Free the old memory first.
            *slot = None;
            // Leave room to grow, so that varying sizes settle on one allocation.
            let limit = context.limits.max_storage_buffer_range as usize / size_of::<T>();
            let capacity = len.next_power_of_two().min(limit).max(len);
            *slot = Some(Self::new(context, capacity, memory_use)?);
        }
        Ok(slot.as_mut().expect("filled above"))
    }

    /// The address for shaders that do not bind the buffer, see [`Context::use_buffers`].
    pub(crate) fn address(&self) -> u64 {
        self.owner.gpuAddress()
    }

    /// Copies `data` to the buffer, starting at element `at`.
    pub fn write(&mut self, at: usize, data: &[T]) {
        assert!(!self.data.is_null(), "this is an upload buffer");
        assert!(at <= self.capacity && data.len() <= self.capacity - at);
        // The memory is mapped, and the owner waits for the device before it uses the buffer again.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.data.add(at), data.len()) };
    }

    /// The first `len` values, which the device or the host must have written. The device must
    /// not write to them in the meantime.
    pub(crate) fn slice(&self, len: usize) -> Result<&[T]> {
        assert!(!self.data.is_null() && len <= self.capacity);
        Ok(unsafe { std::slice::from_raw_parts(self.data, len) })
    }

    /// Copies values from element `at` on to `out`. They must have been written by
    /// the device or the host.
    pub fn read(&self, at: usize, out: &mut [T]) -> Result<()> {
        assert!(!self.data.is_null());
        assert!(at <= self.capacity && out.len() <= self.capacity - at);
        // The memory is mapped, and the owner waits for the device before it uses the buffer again.
        unsafe { std::ptr::copy_nonoverlapping(self.data.add(at), out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    /// The context that the buffer belongs to.
    #[allow(dead_code)]
    pub(crate) fn context(&self) -> &Arc<Context> {
        &self.context
    }
}
