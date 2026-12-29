# AGENTS.md — av2-vulkan

AV2 v1.0.0 decoder in Rust: the CPU parses the bitstream, Vulkan (on macOS: Metal) shaders do
the sample work (inverse transform, prediction, in-loop filters, film grain). The goal is
bit-exactness with the AVM v1.0.0 reference decoder on the test streams. See
`docs/architecture.md` for the stage pipeline and why it is split this way.

## Layout

- `crates/av2-bitstream` — OBU/header/tile parsing. The only unsafe code is the SSE2 symbol
  decoder on x86-64 (`symbol.rs`). Feature `trace` prints every symbol (for diffing against
  a traced AVM). The x86-64 targets build for x86-64-v3 (`.cargo/config.toml`).
- `crates/av2-dsp` — scalar kernels that follow the spec literally. This is the model the
  shaders are tested against.
- `crates/av2-decoder` — CPU decoder, written for clarity; it is the model the GPU decoder
  is tested against. Binary `av2dec` lives here.
- `crates/av2-gpu` — Vulkan 1.3 compute device handling and stages, for decoding
  (inverse transform, prediction, filters, grain) and for encoding (the forward
  transform and quantization, `forward_transform.comp` / `ForwardPass`). Shaders in
  `crates/av2-gpu/shaders/*.comp` with checked-in compiled `*.spv` next to them.
- `crates/av2-encoder` — encoder, key frames and simple inter frames. The bitstream crate's
  tile parser runs off encoder-chosen symbols (`encode_tile`, `TileEncoder`, `Symbols`);
  headers go through `header_writer`. The forward transform and quantization run on the
  CPU, or on the GPU with `AV2_ENC_GPU=1` (`ForwardPass` in av2-gpu); both produce
  identical streams. Key frames are searched superblock by superblock in raster order —
  each block is predicted from the reconstruction of the blocks before it, exactly as the
  decoder reconstructs, so the coded residuals match the decoder's prediction. Inter
  motion estimation runs on several threads (`AV2_ENC_THREADS`, default: available
  parallelism); the stream does not depend on the thread count. Verify output with both
  `av2dec` and AVM's `avmdec`
  (build AVM with `-DENABLE_EXAMPLES=1 -DAVM_TARGET_CPU=generic -DCONFIG_TENSORFLOW_LITE=0
  -DCONFIG_ML_PART_SPLIT=0 -DCONFIG_DIP_EXT_PRUNING=0`).
- `crates/av2-ffi` — C API for the decoder (dav1d-style: `av2_decoder_open` /
  `av2_send_data` / `av2_get_picture` / `av2_picture_unref`), built as cdylib+staticlib
  (`lib name = "av2"`); header in `include/av2.h`. CPU or GPU backend via `Av2Settings`.
  Tests feed all reference streams through the C API in odd-sized chunks and check the
  AVM hashes. Not thread-safe; pictures borrow decoder memory until unref'd.
- `crates/av2-player` — `av2play`, a minimal windowed player: decodes an `.obu` stream
  (GPU by default, `--cpu` otherwise) and presents it with its own Vulkan swapchain
  (`src/present.rs`, on macOS
  `src/present_metal.rs` with `shaders/yuv.metal`); the YUV→RGB shader is in `shaders/yuv.frag`. Own build.rs compiles
  `shaders/*.vert|frag` (add new shaders to its `SHADERS` list).
- `contrib/vlc-av2/` — a VLC codec module (`av2.c`, modeled on VLC's dav1d.c) plus a
  README with the meson/fourcc steps to build VLC with AV2 playback. Not yet compiled
  against a VLC tree.
- `tools/` — generators for kernel tables and reference test data (AVM v1.0.0). See
  `tools/README.md` before regenerating anything in `*/tests/data`.

Testing model, three levels: `av2-dsp` vs AVM golden hashes → `av2-decoder` vs AVM output
hashes (`crates/av2-decoder/tests/data/reference.txt`) → `av2-gpu` vs the CPU decoder per
stage. Keep all three exact; "bit-exact" is the bar, not approximate match.

## Commands

- Rust 1.95+ is required (`rust-version` in `Cargo.toml`); Cargo refuses older
  toolchains. (The default toolchain of this PC is older: run `rustup update stable`
  once, or use `cargo +1.95-x86_64-pc-windows-msvc`.)
- Full check (what CI runs, `.github/workflows/test.yml`):
  `cargo test --workspace` then `cargo clippy --workspace --all-targets -- -D warnings`
  (CI sets `AV2_VALIDATION=1`).
- GPU tests need a Vulkan 1.3 device, or Metal 3 on macOS, and panic with "this test needs a GPU"
  otherwise. A software driver (lavapipe / `mesa-vulkan-drivers`) is enough for
  correctness. On a machine without any Vulkan device, test only the CPU crates:
  `cargo test -p av2-bitstream -p av2-dsp -p av2-decoder`.
- One package / one test: `cargo test -p av2-gpu` or `cargo test -p av2-gpu --test frames`.
- Decode a stream: `cargo run --release --bin av2dec -- input.obu output.yuv`.
- Benchmarks/examples: `cargo run --release -p av2-gpu --example bench_decode -- clip.obu`,
  plus `bench_transform`, `bench_cpu`, `bench_parse`, and `test_clip` (see README).

## Shaders (edit this before touching a `.comp`)

`crates/av2-gpu/build.rs` (and `crates/av2-player/build.rs`) run `glslangValidator -V
--target-env vulkan1.3` when a compiler is installed (`$GLSLANG`, `glslangValidator`, or
`glslang` — glslang 15+ merged the validator into the main binary) and otherwise copy the
checked-in `.spv`. Without a compiler they warn only when a source is newer than its `.spv`.
So after editing any `shaders/*.comp` you must regenerate the checked-in SPIR-V and commit both:

    cd crates/av2-gpu/shaders
    for s in *.comp; do glslangValidator -V --target-env vulkan1.3 $s -o ${s%.comp}.spv; done

(PowerShell: `foreach ($s in Get-ChildItem *.comp) { glslangValidator -V --target-env vulkan1.3 $s.Name -o "$($s.BaseName).spv" }`.)
If you add a new shader, also add its name to the `SHADERS` array in `build.rs`.

### Metal

On macOS, `src/metal/` takes the place of `context.rs` and `program.rs` with the same
interface, and `shaders/metal/*.metal` that of the `.comp` files (cfg `metal`, set by
`build.rs`). The shaders are written by hand, so **change both versions together**, and run the
tests on both. There is nothing to regenerate: `build.rs` resolves the includes and the
system compiles the code at run time. New shaders go into the list in `build.rs` and, unless
a threadgroup is 8x8, into `Shader::threads`. Things that Vulkan allows and Metal does not:

- Invocations must not write different components of the same vector in a buffer. Use scalars.
- Buffers must exist until the command buffer has *completed*, which is after its event is
  signaled. `Context::retire` takes care of that.
- No threadgroup may wait for another one (`runs_all_workgroups` is false).
- Threadgroup memory limits how many groups run at once: use 16-bit types where they fit.

## Environment variables

- `AV2_GPU=<text>` — pick the device whose name contains `<text>`.
- `AV2_ENC_GPU=1` — run the encoder's forward transform and motion estimation on the GPU.
- `AV2_ENC_THREADS=<n>` — threads the encoder's RDO runs on (default: available
  parallelism; the encoded stream does not depend on it).
- `AV2_INTER_SPLIT=0` — disable the inter partition search; `=32` stops at 32x32 leaves
  (default: square leaves down to 16x16).
- `AV2_VALIDATION=1` — enable the Khronos validation layer (any value except `0` enables it).
  With Metal, use `MTL_DEBUG_LAYER=1` and `MTL_SHADER_VALIDATION=1` instead.
- `AV2_WAIT=0|1` — force how prediction workgroups wait for neighbouring blocks
  (default: wait-in-one-dispatch on AMD/NVIDIA/Intel/CPU devices, else one dispatch per
  level; see `docs/architecture.md`).
- `AV2_STREAMS=<dir>` — run the `av2-gpu` tests on the `.obu` files in `<dir>` instead of
  the built-in test data.
- `AV2_TRACE=<path>` — write per-frame/per-slice timing trace to `<path>`.
- `AV2_FRAMES`, `AV2_FRAME_THREADS`, `AV2_KEY_FRAME_THREADS`, `AV2_UPLOADS`, `AV2_SAVERS`,
  `AV2_MOTION_THREADS`, `AV2_TRAJECTORY_THREADS`, `AV2_INTRA_THREADS`, `AV2_PREP_THREADS`,
  `AV2_REFINED_GROUP`, `AV2_QUEUE`,
  `AV2_QUEUES`, `AV2_QUEUE_FAMILY`, `AV2_COPY_QUEUE` — tuning knobs for frames in flight,
  threads, OBU parse-ahead, upload passes and queues (parsed in `av2-gpu/src/decoder.rs`,
  `frame.rs`, `predict.rs` and `context.rs`). Benchmark with
  `cargo run --release -p av2-gpu --example thr -- <clip.obu>` (median of several runs; the
  shared PC's load swings timings by ~2x, so compare interleaved runs). `AV2_REFINED_GROUP`
  defaults to 1 (one refined-MV submission per slice), measured fastest at 1080p on the
  7900 XT.
- `AV2_DUMP_PLANES=ref` with `av2dec` dumps planes after each stage; compare with AVM's
  dumps per `tools/README.md`.

## Gotchas

- Software Vulkan drivers (lavapipe) prove correctness only — never quote their timings as
  GPU performance. The real target is a Radeon RX 7900 XT (RDNA 3).
- User-defined quantizer matrices are not implemented (AVM's encoder cannot produce them,
  so no test covers them).
- Workspace lints: `unused_must_use` is denied; clippy `needless_range_loop` is allowed
  (loops index several arrays). `rustfmt.toml` sets `use_small_heuristics = "Max"` — run
  `cargo fmt` before committing.
- The repo is public: no personal details in files or commits.
- Test streams are synthetic clips encoded with `avmenc` (AVM v1.0.0); there are no official
  conformance streams. To find the first divergence in a stream, follow the
  compare-planes-then-symbols recipe in `tools/README.md`.
