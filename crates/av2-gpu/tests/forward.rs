//! Compares the GPU forward transform and quantization with a scalar reference that
//! mirrors the encoder's CPU path. Needs a Vulkan device; a software driver such as
//! lavapipe is enough.
use av2_dsp::{testing::Rng, transform::Tx1d};
use av2_gpu::{Context, ForwardBlock, ForwardPass, coded, dct_shift};

/// round2() of the specification.
fn round2(v: i64, shift: u32) -> i32 {
    ((v + (1 << (shift - 1))) >> shift) as i32
}

/// Forward 1D DCT with the kernel table, transposed relative to the inverse.
fn forward_1d(x: &[i32], kernel: &[i8], shift: u32) -> Vec<i32> {
    let n = x.len();
    (0..n)
        .map(|i| {
            let sum: i64 = (0..n).map(|j| i64::from(x[j]) * i64::from(kernel[i * n + j])).sum();
            round2(sum, shift)
        })
        .collect()
}

/// The levels the encoder's CPU path computes for one block of residuals.
fn reference_levels(residuals: &[i32], b: &ForwardBlock, out: &mut [i32]) {
    let n = 1usize << b.log2_n;
    let kernel = Tx1d::Dct.kernel(n).unwrap();
    let shift = dct_shift(b.log2_n);
    // Row pass, then column pass, like forward_dct() of the encoder.
    let rows: Vec<Vec<i32>> =
        residuals.chunks(n).map(|row| forward_1d(row, kernel, shift)).collect();
    for x in 0..n {
        let column: Vec<i32> = rows.iter().map(|row| row[x]).collect();
        let column = forward_1d(&column, kernel, shift);
        for (y, &c) in column.iter().enumerate() {
            let level = ((i64::from(c) << b.shift) + i64::from(b.q) / 2) / i64::from(b.q);
            out[y * n + x] = level.clamp(-i64::from(b.cap), i64::from(b.cap)) as i32;
        }
    }
}

#[test]
fn gpu_matches_scalar_model() {
    let context = Context::new().expect("this test needs a GPU");
    let mut pass = ForwardPass::new(&context).unwrap();

    let mut rng = Rng(11);
    // Blocks of residuals at every coded size, with various quantizers and caps.
    let mut residuals = Vec::new();
    let mut blocks = Vec::new();
    let mut expected = Vec::new();
    for (i, &log2_n) in [5u32, 4, 3, 5, 4].iter().enumerate() {
        let n = coded(log2_n);
        let src = residuals.len();
        residuals.extend((0..n).map(|_| (rng.next_u32() % 511) as i32 - 255));
        let b = ForwardBlock {
            src: src as u32,
            dst: expected.len() as u32,
            q: 40 + 37 * i as i32,
            shift: if i % 2 == 0 { 5 } else { 4 },
            cap: 1000 + 500 * i as i32,
            log2_n,
        };
        let mut levels = vec![0; n];
        reference_levels(&residuals[src..src + n], &b, &mut levels);
        expected.extend_from_slice(&levels);
        blocks.push(b);
    }

    let mut actual = vec![0i32; expected.len()];
    pass.run(&residuals, &blocks, &mut actual).unwrap();
    for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(a, e, "level {i}");
    }
    println!("{} blocks match on {}", blocks.len(), context.device_name());
    assert_eq!(context.validation_errors(), 0);
}
