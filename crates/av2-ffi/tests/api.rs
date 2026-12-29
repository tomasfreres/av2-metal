//! End-to-end tests of the C API: every test stream is fed in odd-sized chunks,
//! and the output must match the AVM v1.0.0 hashes in reference.txt.

use av2::{
    AV2_EAGAIN, AV2_ERROR, AV2_OK, Av2Decoder, Av2Picture, Av2Settings, av2_decoder_close,
    av2_decoder_open, av2_get_picture, av2_last_error, av2_picture_unref, av2_send_data,
    av2_version,
};
use std::ffi::CStr;
use std::path::Path;
use std::ptr;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../av2-decoder/tests/data");

fn open(use_gpu: i32) -> Result<*mut Av2Decoder, String> {
    let settings = Av2Settings { use_gpu, gpu_name: ptr::null() };
    let mut dec = ptr::null_mut();
    let r = unsafe { av2_decoder_open(&mut dec, &settings) };
    if r == AV2_OK { Ok(dec) } else { Err(format!("av2_decoder_open failed: {r}")) }
}

fn err(dec: *mut Av2Decoder) -> String {
    unsafe {
        let p = av2_last_error(dec);
        if p.is_null() {
            "unknown error".into()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

/// The bytes that av2dec would write for one picture, from its C fields.
unsafe fn raw_bytes(pic: &Av2Picture, out: &mut Vec<u8>) {
    let wide = pic.bpc > 8;
    for plane in 0..3 {
        let data = pic.data[plane];
        if data.is_null() {
            continue;
        }
        let (ss_x, ss_y) = match pic.layout {
            av2::AV2_PIXEL_LAYOUT_I420 => (1, 1),
            av2::AV2_PIXEL_LAYOUT_I422 => (1, 0),
            av2::AV2_PIXEL_LAYOUT_I444 => (0, 0),
            _ => (0, 0),
        };
        let (w, h) = if plane == 0 {
            (pic.width as u32, pic.height as u32)
        } else {
            ((pic.width as u32 + ss_x) >> ss_x, (pic.height as u32 + ss_y) >> ss_y)
        };
        let samples = data as *const u16;
        let stride = pic.stride[plane] as usize;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let s = unsafe { *samples.add(y * stride + x) };
                if wide {
                    out.extend(s.to_le_bytes());
                } else {
                    out.push(s as u8);
                }
            }
        }
    }
}

/// Feeds `data` in chunks of `chunk` bytes, draining pictures after each chunk,
/// and returns the concatenated raw bytes of all pictures.
fn decode(dec: *mut Av2Decoder, data: &[u8], chunk: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut offset = 0;
    while offset < data.len() {
        let end = (offset + chunk).min(data.len());
        let r = unsafe { av2_send_data(dec, data[offset..end].as_ptr(), end - offset) };
        assert_eq!(r, AV2_OK, "send: {}", err(dec));
        offset = end;
        drain(dec, &mut out);
    }
    let r = unsafe { av2_send_data(dec, ptr::null(), 0) };
    assert_eq!(r, AV2_OK, "flush: {}", err(dec));
    drain(dec, &mut out);
    Ok(out)
}

fn drain(dec: *mut Av2Decoder, out: &mut Vec<u8>) {
    loop {
        let mut pic = Av2Picture {
            data: [ptr::null_mut(); 3],
            stride: [0; 3],
            width: 0,
            height: 0,
            coded_width: 0,
            coded_height: 0,
            bpc: 0,
            layout: 0,
            order_hint: 0,
            internal: ptr::null_mut(),
        };
        let r = unsafe { av2_get_picture(dec, &mut pic) };
        if r == AV2_EAGAIN {
            break;
        }
        assert_eq!(r, AV2_OK, "get: {}", err(dec));
        assert!(pic.width > 0 && pic.height > 0 && (pic.bpc == 8 || pic.bpc == 10));
        unsafe {
            raw_bytes(&pic, out);
            av2_picture_unref(&mut pic);
        }
    }
}

fn fnv1a(data: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in data {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The reference streams: (file, expected FNV-1a of the rawvideo output).
fn reference(dir: &str) -> Vec<(String, String)> {
    let text = std::fs::read_to_string(Path::new(DATA).join(dir).join("reference.txt")).unwrap();
    text.lines()
        .filter_map(|line| {
            let (name, hash) = line.split_once(' ')?;
            Some((name.to_string(), hash.to_string()))
        })
        .collect()
}

fn check(use_gpu: i32, dir: &str, chunk: usize) -> Result<(), String> {
    for (name, expected) in reference(dir) {
        let path = Path::new(DATA).join(dir).join(format!("{name}.obu"));
        let data = std::fs::read(&path).unwrap();
        let dec = open(use_gpu)?;
        let out = decode(dec, &data, chunk)?;
        unsafe { av2_decoder_close(dec) };
        // reference.txt mixes zero-padded and bare hex, so compare numerically.
        let expected = u64::from_str_radix(&expected, 16).unwrap();
        assert_eq!(fnv1a(&out), expected, "{dir}/{name} (use_gpu={use_gpu}, chunk={chunk})");
    }
    Ok(())
}

#[test]
fn cpu_matches_avm() {
    check(0, ".", 4096).unwrap();
    // Odd chunk sizes exercise the OBU reassembly in av2_send_data.
    check(0, ".", 997).unwrap();
    check(0, "inter", 1024).unwrap();
    check(0, "inter", 13).unwrap();
}

#[test]
fn gpu_matches_avm_when_a_device_exists() {
    // use_gpu = 2 requires a Vulkan 1.3 device; without one, skip.
    if open(2).is_err() {
        eprintln!("no GPU, skipping the GPU test");
        return;
    }
    check(2, ".", 4096).unwrap();
    check(2, "inter", 2048).unwrap();
}

#[test]
fn version_string() {
    let v = unsafe { CStr::from_ptr(av2_version()) };
    assert!(v.to_string_lossy().starts_with("av2-vulkan "));
}

#[test]
fn errors_are_reported() {
    let dec = open(0).unwrap();
    // Garbage is not a length-delimited OBU stream.
    let garbage = [0xffu8; 64];
    let r = unsafe { av2_send_data(dec, garbage.as_ptr(), garbage.len()) };
    assert_eq!(r, AV2_ERROR);
    assert!(!err(dec).is_empty());
    let mut pic = Av2Picture {
        data: [ptr::null_mut(); 3],
        stride: [0; 3],
        width: 0,
        height: 0,
        coded_width: 0,
        coded_height: 0,
        bpc: 0,
        layout: 0,
        order_hint: 0,
        internal: ptr::null_mut(),
    };
    assert_eq!(unsafe { av2_get_picture(dec, &mut pic) }, AV2_ERROR);
    unsafe { av2_decoder_close(dec) };
}
