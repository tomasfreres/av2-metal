//! Decodes whole frames on the GPU and compares them with the CPU decoder, which
//! is itself tested against the reference decoder on the same streams.
use av2_bitstream::ObuIter;
use av2_decoder::{Decoder as CpuDecoder, FrameStore, Stage};
use av2_gpu::{Context, Decoder, Downloader, Error, FramePass};
use common::{differences, frames, streams};

mod common;

#[test]
fn frames_match_the_cpu_decoder() {
    let context = Context::new().expect("this test needs a GPU");
    let mut pass = FramePass::new(&context, 1).unwrap();
    let mut wrong = Vec::new();
    let mut count = 0;
    for path in streams() {
        let mut frames = frames(&path).into_iter();
        let mut store = FrameStore::default();
        for obu in ObuIter::new(&std::fs::read(&path).unwrap()) {
            let decode = |coded: &_, refs: &[_]| {
                let expected = frames.next().unwrap();
                count += 1;
                let mut result = None;
                for (stage, planes) in &expected.stages {
                    if matches!(stage, Stage::Reconstruction | Stage::Restoration) {
                        let decoded = pass.run(coded, refs, *stage)?;
                        let found = differences(&decoded.picture.read()?, planes);
                        let name = &expected.name;
                        wrong.extend(found.iter().map(|d| format!("{name}: {stage:?} {d}")));
                        result = Some(decoded);
                    }
                }
                Ok::<_, Error>(result.unwrap())
            };
            store.decode(Some(&obu.unwrap()), decode).unwrap();
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
    println!("{count} frames match on {}", context.device_name());
}

/// A cut of `Wikipedia_1920x1080p30_screen` from the public AV2 sample streams, up to
/// its frame 19: the first of many inter frames with intra block copy. Until the input
/// of the prediction stage was planned with the motion of all blocks, the GPU decoder
/// copied from the wrong samples from that frame on. The output of the CPU decoder has
/// the FNV-1a hash below, which is also that of the output of AVM's decoder.
#[test]
fn copies_in_inter_frames_match_the_cpu_decoder() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/intrabc_inter.obu");
    let data = std::fs::read(path).unwrap();
    let mut model = CpuDecoder::default();
    let (mut shown, mut raw) = (Vec::new(), Vec::new());
    let mut keep = |frame: &std::sync::Arc<av2_decoder::Frame>| {
        frame.write_raw(frame.bit_depth > 8, &mut raw);
        shown.push(frame.clone());
    };
    for obu in ObuIter::new(&data) {
        for frame in model.decode(&obu.unwrap()).unwrap() {
            keep(&frame);
        }
    }
    for frame in model.finish().unwrap() {
        keep(&frame);
    }
    let hash = raw.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    });
    assert_eq!(
        hash,
        0x7d73_0fb5_721b_1029,
        "the CPU decoder changed on this stream ({hash:016x}, {} bytes)",
        raw.len()
    );

    let context = Context::new().expect("this test needs a GPU");
    let mut decoder = Decoder::new(&context).unwrap();
    let mut actual = Vec::new();
    for obu in ObuIter::new(&data) {
        actual.extend(decoder.decode(&obu.unwrap()).unwrap());
    }
    actual.extend(decoder.finish().unwrap());
    assert_eq!(actual.len(), shown.len());
    let mut wrong = Vec::new();
    for (i, (actual, expected)) in actual.iter().zip(&shown).enumerate() {
        let found = differences(&actual.read().unwrap(), &expected.planes);
        wrong.extend(found.iter().map(|d| format!("picture {i}: {d}")));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
}

/// The decoder with threads and several frames in flight shows the same pictures.
#[test]
fn shown_pictures_match_the_cpu_decoder() {
    let context = Context::new().expect("this test needs a GPU");
    let downloader = Downloader::new(&context);
    let mut wrong = Vec::new();
    for path in streams() {
        let data = std::fs::read(&path).unwrap();
        let mut model = CpuDecoder::default();
        let mut decoder = Decoder::new(&context).unwrap();
        let (mut expected, mut actual) = (Vec::new(), Vec::new());
        for obu in ObuIter::new(&data) {
            let obu = obu.unwrap();
            expected.extend(model.decode(&obu).unwrap());
            actual.extend(decoder.decode(&obu).unwrap());
        }
        expected.extend(model.finish().unwrap());
        actual.extend(decoder.finish().unwrap());
        assert_eq!(actual.len(), expected.len(), "{}", path.display());
        let copies: Vec<_> = actual.iter().map(|p| downloader.start(p).unwrap()).collect();
        for (i, (copy, expected)) in copies.iter().zip(&expected).enumerate() {
            for (plane, expected) in copy.planes().unwrap().iter().zip(&expected.planes) {
                assert_eq!((plane.width, plane.height), (expected.width, expected.height));
                let row = |y: usize| {
                    let row = &plane.data[y * plane.stride..];
                    let sample = |x: usize| match copy.bit_depth {
                        ..=8 => row[x].into(),
                        _ => u16::from_le_bytes([row[2 * x], row[2 * x + 1]]),
                    };
                    (0..plane.width).map(sample).collect::<Vec<_>>()
                };
                let y = (0..plane.height).find(|&y| row(y) != expected.row(y));
                wrong.extend(y.map(|y| format!("{} copy {i}, row {y}", path.display())));
            }
        }
        for (i, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            let found = differences(&actual.read().unwrap(), &expected.planes);
            wrong.extend(found.iter().map(|d| format!("{} picture {i}: {d}", path.display())));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
}
