//! The Metal implementation of the interface in `src/program.rs`.
use crate::{
    Context, Error, Result,
    metal::context::{Bound, Commands, MAX_BINDINGS, PUSH_WORDS, RawBuffer},
};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::{NSError, NSString};
use objc2_metal::*;
use std::{
    collections::HashMap,
    fmt::Write,
    ops::Range,
    sync::{Arc, Mutex},
};

/// Compute shaders that share buffers and push constants. Buffer `i` has index `i`.
pub(crate) struct Program {
    context: Arc<Context>,
    bindings: usize,
    buffers: Mutex<[Option<RawBuffer>; MAX_BINDINGS]>,
    pipelines: Vec<Pipeline>,
}

/// Source code whose includes the build script resolved. The kernel is `run`.
#[derive(Clone, Copy)]
pub(crate) struct Shader {
    pub name: &'static str,
    pub code: &'static str,
}

macro_rules! shader {
    ($name:literal) => {
        crate::program::Shader {
            name: $name,
            code: include_str!(concat!(env!("OUT_DIR"), "/", $name, ".metal")),
        }
    };
}
pub(crate) use shader;

impl Shader {
    /// The invocations of a workgroup, which Metal does not take from the source.
    fn threads(&self) -> MTLSize {
        let [width, height] = match self.name {
            "forward_transform" | "me" | "download" => [256, 1],
            "inverse_transform" | "predict" => [64, 1],
            // THREADS in these shaders
            "inter" | "refine" => [32, 1],
            _ => [8, 8],
        };
        MTLSize { width, height, depth: 1 }
    }
}

type Pipeline = (Retained<ProtocolObject<dyn MTLComputePipelineState>>, MTLSize);

/// Pipelines, which all programs of a context share, by shader and constants.
#[derive(Default)]
pub(crate) struct Pipelines(HashMap<(&'static str, Vec<u32>), SharedPipeline>);

/// Locked while a thread compiles it, so that others can compile more in the meantime.
type SharedPipeline = Arc<Mutex<Option<Pipeline>>>;

impl Program {
    pub fn new(
        context: &Arc<Context>,
        bindings: usize,
        push_size: usize,
        shaders: &[(Shader, &[u32])],
    ) -> Result<Self> {
        assert!(bindings <= MAX_BINDINGS && push_size <= PUSH_WORDS * 4);
        let mut program = Self {
            context: context.clone(),
            bindings,
            buffers: Mutex::default(),
            pipelines: Vec::new(),
        };
        program.add(shaders)?;
        Ok(program)
    }

    /// Adds shaders with values for their constants. Returns the index of the first one. The
    /// first start of a program compiles them; later the system has them in its cache.
    pub fn add(&mut self, shaders: &[(Shader, &[u32])]) -> Result<usize> {
        let first = self.pipelines.len();
        let program = &*self;
        std::thread::scope(|scope| {
            for &(shader, constants) in shaders.iter().filter(|shader| !program.is_compiled(shader))
            {
                // An error shows up again below.
                scope.spawn(move || program.pipeline(shader, constants).is_ok());
            }
        });
        let pipelines = shaders.iter().map(|(shader, c)| program.pipeline(*shader, c));
        let added: Result<Vec<_>> = pipelines.collect();
        self.pipelines.extend(added?);
        Ok(first)
    }

    fn is_compiled(&self, &(shader, constants): &(Shader, &[u32])) -> bool {
        let pipelines = self.context.pipelines();
        // Another thread may be compiling a pipeline that is locked.
        pipelines
            .0
            .get(&(shader.name, constants.to_vec()))
            .is_some_and(|shared| shared.try_lock().map_or(true, |pipeline| pipeline.is_some()))
    }

    /// `constants` are the values of `C0`, `C1` and so on.
    fn pipeline(&self, shader: Shader, constants: &[u32]) -> Result<Pipeline> {
        let key = (shader.name, constants.to_vec());
        let shared = self.context.pipelines().0.entry(key).or_default().clone();
        let mut shared = shared.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pipeline) = &*shared {
            return Ok(pipeline.clone());
        }
        // Macros and not function constants, because sizes of arrays depend on them.
        let mut code = String::new();
        for (i, value) in constants.iter().enumerate() {
            let _ = writeln!(code, "#define C{i} {value}");
        }
        code.push_str(shader.code);
        let pipeline = autoreleasepool(|_| {
            let device = &self.context.device.0;
            let failed = |e: Retained<NSError>| {
                Error::Metal(format!("{}: {}", shader.name, e.localizedDescription()))
            };
            let options = MTLCompileOptions::new();
            options.setLanguageVersion(MTLLanguageVersion::Version3_0);
            let code = NSString::from_str(&code);
            let library = device.newLibraryWithSource_options_error(&code, Some(&options));
            let function = library.map_err(failed)?.newFunctionWithName(&NSString::from_str("run"));
            let function = function.expect("every shader has this function");
            device.newComputePipelineStateWithFunction_error(&function).map_err(failed)
        })?;
        let threads = shader.threads();
        if pipeline.maxTotalThreadsPerThreadgroup() < threads.width * threads.height {
            return Err(Error::Limit("maxTotalThreadsPerThreadgroup"));
        }
        let pipeline = (pipeline, threads);
        *shared = Some(pipeline.clone());
        Ok(pipeline)
    }

    /// Selects the buffers for later calls of [`Program::bind`].
    pub fn set_buffers(&self, buffers: &[RawBuffer]) {
        assert_eq!(buffers.len(), self.bindings);
        *self.buffers.lock().unwrap_or_else(|e| e.into_inner()) =
            std::array::from_fn(|i| buffers.get(i).copied());
    }

    /// Selects a shader and the buffers for the dispatches that follow.
    pub fn bind(&self, commands: Commands, shader: usize) {
        let (pipeline, threads) = self.pipelines[shader].clone();
        let buffers = *self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        commands.bind(Bound { pipeline, threads, buffers });
    }

    /// Writes push constants, starting at 32-bit word `at`.
    pub fn push(&self, commands: Commands, at: usize, values: &[i32]) {
        commands.push(at, values);
    }

    /// Runs one workgroup for each item of a range. The shader adds the first push
    /// constant to the index of the workgroup.
    pub fn dispatch_range(&self, commands: Commands, items: Range<usize>) {
        self.push(commands, 0, &[items.start as i32]);
        self.dispatch(commands, (items.len(), 1));
    }

    /// Runs the workgroups in some of the rows that [`Program::dispatch`] would run.
    pub fn dispatch_rows(&self, commands: Commands, columns: usize, rows: Range<usize>) {
        commands.dispatch([0, rows.start as u32], [columns, rows.len()]);
    }

    pub fn dispatch(&self, commands: Commands, groups: (usize, usize)) {
        commands.dispatch([0, 0], [groups.0, groups.1]);
    }
}
