# av2-vulkan

An AV2 video codec in Rust, with reconstruction in compute shaders: Vulkan on Windows and
Linux, Metal on macOS.
It targets the [AV2 v1.0.0 specification](https://av2.aomedia.org/). The decoder
comes first. The encoder will reuse its reconstruction stages.

**Status: early work. It decodes key frames and inter frames, on the CPU or with all
sample work on the GPU. There is a C library, a demo player (`av2play`) and a VLC module
patch; speed is still to be worked on.**

| Part | State |
| --- | --- |
| Headers, symbol decoding, block parsing | done, except for user-defined quantizer matrices |
| Motion vectors | done, on the CPU |
| Prediction, transforms and in-loop filters on the CPU | done, bit-exact with the reference decoder |
| Prediction, transforms and in-loop filters on the GPU | done, bit-exact with the CPU decoder |
| Film grain | bit-exact with AVM, on the CPU and the GPU |
| Encoder | key frames with mode/partition/transform RDO, inter frames with motion
  estimation; every stream decodes bit-exact under both `av2dec` and AVM's `avmdec`
  (see docs/encoder.md) |

"Bit-exact" means that every sample matches AVM v1.0.0 on the test streams.
These cover 8 and 10 bit, 4:0:0 to 4:4:4, lossless, screen content, tiles,
scaled references, and all prediction tools for inter blocks.

## Layout

- `crates/av2-bitstream`: parses headers and tile data. No unsafe code except for the
  SSE2 instructions of its symbol decoder on x86-64, where SSE2 is part of the baseline.
- `crates/av2-dsp`: scalar kernels that follow the specification literally. They
  are the model that the shaders are tested against.
- `crates/av2-decoder`: the CPU decoder, which is the model for the GPU decoder.
  It is written for clarity, not speed.
- `crates/av2-gpu`: device handling (Vulkan, or Metal on macOS) and compute stages.
- `crates/av2-ffi`: C API for the decoder (dav1d-style), as `av2.dll` / `libav2.so` /
  `libav2.dylib` / `libav2.a`; header in `crates/av2-ffi/include/av2.h`.
- `crates/av2-player`: `av2play`, a minimal windowed player (winit + a Vulkan swapchain, or a
  `CAMetalLayer` on macOS).
- `crates/av2-encoder`: the encoder (`av2enc`), see docs/encoder.md.
- `contrib/vlc-av2`: a VLC codec module patch, modeled on VLC's dav1d module.
- `docs/architecture.md`: what runs where, and why.
- `docs/encoder.md`: how the encoder drives the bitstream parser, and its benchmarks.
- `tools`: generators for tables and reference test data.

## Build and test

Needs Rust 1.95+ (`rust-version` in `Cargo.toml`; Cargo refuses older toolchains) and,
for the GPU tests, a Vulkan 1.3 driver, or macOS with Metal 3. A software driver such as
lavapipe (`mesa-vulkan-drivers`) is enough to check correctness.

The x86-64 targets are built for x86-64-v3 (`.cargo/config.toml`): the binaries need
AVX2, BMI and FMA, which every x86-64 processor since about 2013 (Intel) or 2017 (AMD)
has, and the parser and the DSP kernels are noticeably faster with them. A `RUSTFLAGS`
environment variable replaces these flags.

    cargo test --workspace

To decode a stream to raw planar video, on the CPU or on the GPU:

    cargo run --release --bin av2dec -- input.obu output.yuv
    cargo run --release -p av2-gpu --example gpu_dec -- input.obu output.yuv

- `AV2_GPU=<text>` selects the device whose name contains the text.
- `AV2_WAIT=0` or `1` selects how blocks wait for their neighbours, see the prediction
  stage in docs/architecture.md.
- `AV2_VALIDATION=1` enables the Khronos validation layer.

### macOS

The GPU path uses Metal and needs a device of the family Metal 3 and Rust, but no Vulkan
loader, MoltenVK or shader compiler: the system compiles the shaders at the first start and
keeps them in its cache. Only Apple M4 has been tested. For Metal's own checks, set
`MTL_DEBUG_LAYER=1` and `MTL_SHADER_VALIDATION=1` instead of `AV2_VALIDATION`. The cargo
feature `vulkan` of `av2-gpu` selects the Vulkan code on macOS too, for comparisons through
a driver such as MoltenVK; it compiles, but has not been run.

### Vulkan shaders

`glslangValidator` is used if installed; otherwise the build uses the checked-in
SPIR-V. Prebuilt Windows binaries are on the glslang GitHub releases (`glslang.exe`
in `bin`, which the build finds through `GLSLANG`). After a shader change, update
those files too:

    cd crates/av2-gpu/shaders
    for s in *.comp; do glslangValidator -V --target-env vulkan1.3 $s -o ${s%.comp}.spv; done

To time the decoding of a stream, encode a large clip and run the benchmark:

    cargo run --release -p av2-decoder --example test_clip -- 3840 2160 10 clip.y4m 4
    avmenc --obu --cpu-used=9 --end-usage=q --qp=120 clip.y4m -o clip.obu
    cargo run --release -p av2-gpu --example bench_decode -- clip.obu

`bench_decode` checks every frame against the CPU decoder before it times; `thr` with
the same argument gives the throughput alone in a few seconds.

To encode a raw YUV 4:2:0 file (first frame key, the rest inter with motion
estimation; sizes must be multiples of 64):

    cargo run --release --bin av2enc -- input.yuv 1920 1024 out.obu 10 100

Verify the output decodes identically everywhere:

    cargo run --release --bin av2dec -- out.obu out.yuv
    avmdec --rawvideo -o out-avm.yuv out.obu   # AVM v1.0.0, see docs/encoder.md

`AV2_ENC_GPU=1` runs the forward transform and motion estimation on the GPU,
`AV2_ENC_THREADS=<n>` sets the inter ME threads, and `AV2_MV_PRECISION=5` opts into
quarter-pel motion vectors (default is half-pel). Details and benchmarks:
docs/encoder.md.

## Library API and player

- `cargo build --release -p av2-ffi` builds a C library with a dav1d-style API
  (`crates/av2-ffi/include/av2.h`): `av2_decoder_open`, `av2_send_data`,
  `av2_get_picture`, `av2_picture_unref`, `av2_decoder_close`. Set
  `Av2Settings.use_gpu` to decode with Vulkan or Metal compute or on the CPU.
- `cargo run --release -p av2-player -- clips/tears1080.obu` plays one of the bundled
  sample clips (Tears of Steel, CC BY — see `clips/README.md`) in a window. Any other
  length-delimited `.obu` stream works too (`--fps N`, `--cpu` to decode on the CPU).
- `contrib/vlc-av2/` has a VLC codec module (`av2.c`) and a README with the steps
  to build VLC with AV2 playback through the library.

## Performance

Decode speed, pictures per second with the output left on the GPU, median of 5
interleaved runs against dav2d 293407c (CPU, auto threads) on the same machine —
AMD Ryzen 5 5600X + Radeon RX 7900 XT, Windows, Vulkan 1.4.367 (shared PC at
60-80% background load). Every frame is bit-exact with AVM v1.0.0.

| Clip | av2-vulkan (GPU) | dav2d (CPU) | ratio |
| --- | --- | --- | --- |
| 1080p synthetic, 2000 frames | 758 | 337 | 2.2x |
| 720p synthetic, 2000 frames | 1299 | 749 | 1.7x |
| 4K synthetic 2160p, 240 frames | 117 | 72 | 1.6x |
| 1080p film, 612 frames | 544 | 318 | 1.7x |
| 4K film, 216 frames | 189 | 97 | 2.0x |

Reproduce with `cargo run --release -p av2-gpu --example thr -- clip.obu`, which
takes seconds. `bench_decode` measures the same speed after checking every frame
against the CPU decoder (see "Build and test" above for making clips).

### Metal on Apple M4, M4 Max and A18 Pro

Pictures per second against dav2d (CPU), with the output left on the GPU. The five clips are
in this repository (the synthetic ones in `crates/av2-gpu/examples/data`, the others in
`clips`); dav2d decoded each one repeated up to the number of frames in the table.

**M4** (10 CPU cores, 24 GB, macOS 27.3; dav2d 293407c, release build with NEON, auto
threads), best run of each decoder:

| Clip | Metal (GPU) | dav2d (CPU) | ratio |
| --- | --- | --- | --- |
| 720p synthetic, 2000 frames | 524 | 584 | 0.90x |
| 1080p synthetic, 1998 frames | 319 | 309 | 1.03x |
| 4K synthetic, 240 frames | 76 | 53 | 1.43x |
| 1080p film, 1920x856, 660 frames | 333 | 229 | 1.45x |
| 4K film, 3840x1714, 340 frames | 114 | 94 | 1.21x |

The best runs are used because background services of macOS took up to four cores in some of
the others. That slows dav2d, which needs all cores, much more than the Metal decoder. Metal was
measured at 1a04606 in 7 runs. The values of dav2d are from an earlier series, because it did not
reach them again in this one (576, 299, 49, 220 and 90).

**M4 Max** (before 1a04606; the version of dav2d was not recorded), the better of two measurements:

| Clip | Metal (GPU) | dav2d (CPU) | ratio |
| --- | --- | --- | --- |
| 720p synthetic, 2000 frames | 439* | 872 | 0.50x |
| 1080p synthetic, 1998 frames | 363 | 484 | 0.75x |
| 4K synthetic, 240 frames | 105* | 92 | 1.14x |
| 1080p film, 1920x856, 660 frames | 487 | 359 | 1.36x |
| 4K film, 3840x1714, 340 frames | 244 | 158 | 1.54x |

\* Measured at f44fa59, before `inter` and `refine` changed to threadgroups of 32. With them, it
was 438 and 97.

**A18 Pro** (MacBook Neo; the versions of both decoders and the number of runs were not
recorded):

| Clip | Metal (GPU) | dav2d (CPU) | ratio |
| --- | --- | --- | --- |
| 720p synthetic | 354 | 247 | 1.43x |
| 1080p synthetic | 176 | 123 | 1.43x |
| 4K synthetic | 35 | 20 | 1.74x |
| 1080p film, 1920x856 | 175 | 92 | 1.90x |
| 4K film, 3840x1714 | 48 | 36 | 1.35x |

dav2d is not finished for ARM: about 64% of its processor time at 1080p goes to the
guided detail filter (`gdf_prep_c`), which has no NEON version at this commit. Expect it to
become faster.

This project's own CPU decoder reaches 5.5 and 1.4 pictures per second (`thr_cpu`). It is a
model for the tests, without SIMD or threads.

GPU time per frame in ms for the film clips on the M4, measured at 1a04606 with `bench_decode`
(one frame at a time, median of 3 runs):

| Clip | Inter | Transform | Intra | Deblock | CDEF | CCSO | Restoration | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1080p | 1.21 | 0.04 | 0.69 | 0.17 | 0.16 | 0.01 | 0.40 | 2.7 |
| 4K | 4.18 | 0.11 | 1.33 | 1.06 | 1.01 | 0.03 | 0.86 | 8.6 |

    cargo run --release -p av2-gpu --example thr -- clips/tears1080.obu
    cargo run --release -p av2-gpu --example bench_decode -- clips/tears1080.obu
    cargo run --release -p av2-decoder --example thr_cpu -- clips/tears1080.obu
    for i in $(seq 20); do cat clips/tears1080.obu; done > long.obu
    dav2d -i long.obu --muxer null -o /dev/null

### Encoder

Encode speed of `av2enc`, median of 3 interleaved runs on the same machine, synthetic
clips from `cargo run --release -p av2-encoder --example gen_clip`; every stream is
bit-identical under `av2dec` and AVM's `avmdec` (full table in docs/encoder.md):

| Clip | qp | Size | PSNR (luma) | CPU | GPU |
| --- | --- | --- | --- | --- | --- |
| 512x512, 1 key frame | 60 | 37.7 KB | 21.6 dB | 0.68 s | 0.86 s |
| 512x512, 1 key frame | 100 | 6.2 KB | 24.1 dB | 0.60 s | — |
| 512x512, 10 frames | 60 | 45.5 KB | 25.7 dB | 2.2 s | — |
| 512x512, 10 frames | 100 | 12.6 KB | 28.2 dB | 2.2 s | 2.0 s |
| 1920x1024, 3 frames | 100 | 44.7 KB | 23.6 dB | 6.5 s | 6.9 s |
| 256x256, 10 frames | 100 | 5.1 KB | 26.0 dB | 0.64 s | 0.75 s |

AVM's `avmenc` (full RDO, lossless signaling) is much stronger per bit on noise-like
content — 59-73 B at ~26-27 dB on the 256x256 textured frame where we spend kilobytes —
but its `--qp` scale is not comparable and it is far slower at fine settings; see
docs/encoder.md.

## FAQ

**How much of the AV2 v1.0.0 standard is implemented?**

The decoder handles everything the test streams exercise, and every output is
bit-exact with AVM v1.0.0 (hashes in `crates/av2-decoder/tests/data/reference.txt`):

- Formats: 8 and 10 bit; monochrome, 4:2:0, 4:2:2 and 4:4:4; any `profile_idc`.
- Frames and OBUs: closed- and open-loop key frames, intra-only, inter, switch,
  bridge, TIP and RAS frames, show-existing-frame, multi-frame headers,
  film-grain OBUs, tiles (tile rows, weighted tile corners).
- Coding tools: segmentation, delta-q, lossless, TCQ, deblocking, CDEF, CCSO,
  loop restoration (Wiener, per-channel Wiener, non-separable Wiener, switchable),
  film grain, palette, intra block copy, frame resizing and scaled references,
  64/128/256 superblocks, global and warped motion (local warp, warp deltas),
  optical-flow refined motion vectors, reference-frame motion vectors, and all
  compound prediction modes.
- All of the above reconstructs on the CPU or entirely on the GPU, bit-exact
  between the two.

Not yet:

- 12-bit streams (rejected with a clear error).
- User-defined quantizer matrices (rejected; `avmenc` cannot produce them, so
  no test covers them).
- The MSDO OBU type.
- Encoder RDO strength: `av2enc` is a deliberately simple RDO with key + inter frames,
  not AVM-level full RDO; see docs/encoder.md.
- Speed: still being optimized, with dav2d as the mark to beat.

**How is correctness verified?**

In three levels, all exact: `av2-dsp` against AVM golden hashes, `av2-decoder`
against AVM output hashes (`tests/data/reference.txt`), and `av2-gpu` against the
CPU decoder stage by stage. `cargo test --workspace` runs all of them (the GPU
tests need a Vulkan 1.3 device, for which lavapipe is enough, or a Mac).

**What do I need to run it?**

Rust for the CPU decoder, and on x86-64 a processor with AVX2 (see "Build and test").
For the GPU path, any Vulkan 1.3 device, or a Mac with Metal 3; `AV2_GPU=<text>` picks the device whose name
contains `<text>`.

**How does it compare to dav2d?**

dav2d decodes on the CPU (AVX2/NEON SIMD). There is no AV2 hardware decoder and no
AV2 profile in Vulkan Video, so compute shaders are the only GPU path today; this
project moves all sample work — inverse transforms, prediction, in-loop filters,
film grain — into Vulkan or Metal compute. Time a stream with
`cargo run --release -p av2-gpu --example thr -- clip.obu` and compare with dav2d on
the same machine.

**How can I test it and report a divergence?**

Encode a clip with AVM's `avmenc --obu`, decode it with
`cargo run --release --bin av2dec -- clip.obu out.yuv`, and compare the output
with `avmdec --rawvideo`. If they differ, the recipe in `tools/README.md` finds
the first divergence (per-stage plane dumps plus a symbol trace). Please file an
issue with the stream and the two hashes. There are no official AV2 conformance
streams yet; the synthetic test streams live in `crates/av2-decoder/tests/data`.

## License

BSD 2-Clause, see `LICENSE`, except for the third-party material below.

## Third-party material

The transform kernels come from the tables attached to the AV2 specification.
`tools/avm-v1.0.0-dump.patch` contains lines of the AVM reference software,
which is under the BSD 3-Clause Clear License (`third_party/avm/LICENSE`). That
license grants no patent rights; the Alliance for Open Media Patent License 1.0
is in `PATENTS`.
