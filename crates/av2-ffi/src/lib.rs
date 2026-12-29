//! A C API for the av2-vulkan decoder, modeled on the dav1d API.
//!
//! The caller feeds a length-delimited AV2 stream (OBUs with leb128 size
//! prefixes) to [`av2_send_data`] in chunks of any size and takes decoded
//! pictures from [`av2_get_picture`], in output order. Sending `NULL` (or
//! zero bytes) flushes the decoder, as at the end of a stream.
//!
//! Pictures borrow the decoder's memory: [`av2_picture_unref`] releases them.
//! All functions must be called from the same thread; the decoder is not
//! thread-safe.
//!
//! The C declarations are in `include/av2.h`.
//!
//! # Example
//!
//! ```c
//! Av2Decoder *dec;
//! Av2Settings settings = { .use_gpu = 1, .gpu_name = NULL };
//! if (av2_decoder_open(&dec, &settings) == 0) {
//!     av2_send_data(dec, stream_bytes, stream_len);
//!     av2_send_data(dec, NULL, 0);  // flush
//!     Av2Picture pic;
//!     while (av2_get_picture(dec, &pic) == AV2_OK) {
//!         // use pic.data[0..2], pic.stride, pic.width, ...
//!         av2_picture_unref(&pic);
//!     }
//!     av2_decoder_close(dec);
//! }
//! ```

use av2_bitstream::{ChromaFormat, Error as StreamError, Obu, leb128};
use av2_decoder::{Decoder as CpuDecoder, Frame};
use std::{
    collections::VecDeque,
    ffi::{CStr, CString, c_char, c_int, c_void},
    marker::PhantomData,
    ptr,
    sync::Arc,
};

#[cfg(feature = "gpu")]
use av2_gpu::{Context, Decoder as GpuDecoder};

/// Pixel layouts, with the values dav1d uses for the same layouts.
pub const AV2_PIXEL_LAYOUT_I400: c_int = 1;
pub const AV2_PIXEL_LAYOUT_I420: c_int = 2;
pub const AV2_PIXEL_LAYOUT_I422: c_int = 3;
pub const AV2_PIXEL_LAYOUT_I444: c_int = 4;

/// Return code of [`av2_get_picture`]: a picture is ready.
pub const AV2_OK: c_int = 0;
/// Return code of [`av2_get_picture`]: no picture ready, send more data.
pub const AV2_EAGAIN: c_int = 1;
/// Return code of every function: an error, see [`av2_last_error`].
pub const AV2_ERROR: c_int = -1;

/// A decoded picture. Samples are 16-bit, one per array element of `data`,
/// even for 8-bit streams (the value then fits in a byte). `data[p]` points
/// into memory owned by the decoder until [`av2_picture_unref`].
#[repr(C)]
pub struct Av2Picture {
    /// Plane data, in samples (16-bit units). NULL for the chroma planes of a
    /// monochrome picture.
    pub data: [*mut c_void; 3],
    /// Row stride of each plane, in samples (16-bit units). Bytes = 2 * stride.
    pub stride: [isize; 3],
    /// Visible size in luma samples.
    pub width: c_int,
    pub height: c_int,
    /// Coded size of the luma plane; the planes are this large.
    pub coded_width: c_int,
    pub coded_height: c_int,
    /// Bits per sample: 8 or 10.
    pub bpc: c_int,
    /// One of `AV2_PIXEL_LAYOUT_*`.
    pub layout: c_int,
    /// Reserved, currently 0.
    pub order_hint: u64,
    /// Owned by the library.
    pub internal: *mut c_void,
}

/// Settings for [`av2_decoder_open`]. Pass NULL for the defaults.
#[repr(C)]
pub struct Av2Settings {
    /// 0: decode on the CPU. 1 (default): on the GPU when a Vulkan 1.3 device
    /// (macOS: Metal 3) is available, else on the CPU. 2: GPU only, fail when there is no device.
    pub use_gpu: c_int,
    /// Only use a GPU whose name contains this string. NULL accepts any device
    /// (equivalent to the `AV2_GPU` environment variable).
    pub gpu_name: *const c_char,
}

/// The decoder. Opaque to C callers.
pub struct Av2Decoder {
    /// Stream bytes that do not yet form a whole OBU.
    pending: Vec<u8>,
    /// Pictures that can be shown now, in output order.
    ready: VecDeque<Arc<Frame>>,
    backend: Backend,
    error: Option<CString>,
    /// The decoder is not thread-safe.
    _single_thread: PhantomData<*const ()>,
}

enum Backend {
    Cpu(Box<CpuDecoder>),
    #[cfg(feature = "gpu")]
    Gpu(Option<Box<GpuDecoder>>),
}

impl Backend {
    fn decode(&mut self, obu: &Obu, ready: &mut VecDeque<Arc<Frame>>) -> Result<(), String> {
        match self {
            Backend::Cpu(decoder) => {
                ready.extend(decoder.decode(obu).map_err(|e| e.to_string())?);
            }
            #[cfg(feature = "gpu")]
            Backend::Gpu(slot) => {
                let decoder = slot.as_mut().ok_or_else(|| "decoder was flushed".to_string())?;
                for picture in decoder.decode(obu).map_err(|e| e.to_string())? {
                    ready.push_back(Arc::new(host_frame(&picture)?));
                }
            }
        }
        Ok(())
    }

    fn flush(&mut self, ready: &mut VecDeque<Arc<Frame>>) -> Result<(), String> {
        match self {
            Backend::Cpu(decoder) => {
                ready.extend(decoder.finish().map_err(|e| e.to_string())?);
            }
            #[cfg(feature = "gpu")]
            Backend::Gpu(slot) => {
                if let Some(decoder) = slot.take() {
                    for picture in decoder.finish().map_err(|e| e.to_string())? {
                        ready.push_back(Arc::new(host_frame(&picture)?));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Copies a device picture to host memory, in the shape of a CPU-decoded frame.
#[cfg(feature = "gpu")]
fn host_frame(picture: &av2_gpu::Picture) -> Result<Frame, String> {
    Ok(Frame {
        width: picture.width,
        height: picture.height,
        bit_depth: picture.bit_depth,
        chroma_format: picture.chroma_format,
        planes: picture.read().map_err(|e| e.to_string())?,
    })
}

fn open_backend(use_gpu: c_int, _gpu_name: Option<String>) -> Result<Backend, String> {
    if use_gpu == 0 {
        return Ok(Backend::Cpu(Box::default()));
    }
    #[cfg(feature = "gpu")]
    {
        match Context::with_device_filter(_gpu_name) {
            Ok(context) => match GpuDecoder::new(&context) {
                Ok(decoder) => return Ok(Backend::Gpu(Some(Box::new(decoder)))),
                Err(e) if use_gpu == 2 => return Err(e.to_string()),
                Err(_) => {}
            },
            Err(e) if use_gpu == 2 => return Err(e.to_string()),
            Err(_) => {}
        }
    }
    Ok(Backend::Cpu(Box::default()))
}

fn set_error(decoder: &mut Av2Decoder, message: String) {
    decoder.error = CString::new(message).ok();
}

/// Opens a decoder. `settings` may be NULL for the defaults. Returns [`AV2_OK`]
/// and stores the decoder in `*out`, or [`AV2_ERROR`].
///
/// # Safety
/// `out` must be valid for writes and `settings`, if not NULL, must point to a
/// valid `Av2Settings` whose `gpu_name` is a valid C string or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_decoder_open(
    out: *mut *mut Av2Decoder,
    settings: *const Av2Settings,
) -> c_int {
    if out.is_null() {
        return AV2_ERROR;
    }
    let (use_gpu, gpu_name) = if settings.is_null() {
        (1, None)
    } else {
        let settings = unsafe { &*settings };
        let name = if settings.gpu_name.is_null() {
            None
        } else {
            Some(unsafe { CStr::from_ptr(settings.gpu_name) }.to_string_lossy().into_owned())
        };
        (settings.use_gpu, name)
    };
    let backend = match open_backend(use_gpu, gpu_name) {
        Ok(backend) => backend,
        Err(_) => return AV2_ERROR,
    };
    let decoder = Av2Decoder {
        pending: Vec::new(),
        ready: VecDeque::new(),
        backend,
        error: None,
        _single_thread: PhantomData,
    };
    unsafe { *out = Box::into_raw(Box::new(decoder)) };
    AV2_OK
}

/// Feeds stream bytes to the decoder: a length-delimited AV2 stream, in chunks
/// of any size. `data` NULL or `size` 0 flushes the decoder, as at the end of
/// the stream. Returns [`AV2_OK`] or [`AV2_ERROR`], see [`av2_last_error`].
///
/// # Safety
/// `dec` must come from [`av2_decoder_open`], and `data` must be readable for
/// `size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_send_data(
    dec: *mut Av2Decoder,
    data: *const u8,
    size: usize,
) -> c_int {
    let Some(decoder) = (unsafe { dec.as_mut() }) else { return AV2_ERROR };
    if data.is_null() || size == 0 {
        return match decoder.backend.flush(&mut decoder.ready) {
            Ok(()) => AV2_OK,
            Err(e) => {
                set_error(decoder, e);
                AV2_ERROR
            }
        };
    }
    decoder.pending.extend_from_slice(unsafe { std::slice::from_raw_parts(data, size) });
    loop {
        let (len, used) = match leb128(&decoder.pending) {
            Ok(value) => value,
            // Not enough bytes for the whole size prefix yet.
            Err(StreamError::UnexpectedEnd) => break,
            Err(e) => {
                set_error(decoder, e.to_string());
                return AV2_ERROR;
            }
        };
        let len = len as usize;
        if decoder.pending.len() < used + len {
            break;
        }
        let tail = decoder.pending.split_off(used + len);
        let obu_bytes = std::mem::replace(&mut decoder.pending, tail);
        let obu = match Obu::parse(&obu_bytes[used..]) {
            Ok(obu) => obu,
            Err(e) => {
                set_error(decoder, e.to_string());
                return AV2_ERROR;
            }
        };
        if let Err(e) = decoder.backend.decode(&obu, &mut decoder.ready) {
            set_error(decoder, e);
            return AV2_ERROR;
        }
    }
    AV2_OK
}

/// Takes the next picture in output order. Returns [`AV2_OK`] and fills `*out`
/// (which then owns `internal` and must be released with [`av2_picture_unref`]),
/// [`AV2_EAGAIN`] when more input is needed, or [`AV2_ERROR`].
///
/// # Safety
/// `dec` must come from [`av2_decoder_open`] and `out` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_get_picture(dec: *mut Av2Decoder, out: *mut Av2Picture) -> c_int {
    let Some(decoder) = (unsafe { dec.as_mut() }) else { return AV2_ERROR };
    let Some(out) = (unsafe { out.as_mut() }) else { return AV2_ERROR };
    match decoder.ready.pop_front() {
        Some(frame) => {
            fill_picture(out, &frame);
            out.internal = Box::into_raw(Box::new(frame)) as *mut c_void;
            AV2_OK
        }
        None => {
            if decoder.error.is_some() {
                AV2_ERROR
            } else {
                AV2_EAGAIN
            }
        }
    }
}

fn fill_picture(out: &mut Av2Picture, frame: &Frame) {
    out.data = [ptr::null_mut(); 3];
    out.stride = [0; 3];
    for (i, plane) in frame.planes.iter().enumerate() {
        out.data[i] = plane.data.as_ptr() as *mut c_void;
        out.stride[i] = plane.stride as isize;
    }
    out.width = frame.width as c_int;
    out.height = frame.height as c_int;
    let luma = frame.planes.first();
    out.coded_width = luma.map_or(0, |p| p.width as c_int);
    out.coded_height = luma.map_or(0, |p| p.height as c_int);
    out.bpc = frame.bit_depth as c_int;
    out.layout = match frame.chroma_format {
        ChromaFormat::Monochrome => AV2_PIXEL_LAYOUT_I400,
        ChromaFormat::Yuv420 => AV2_PIXEL_LAYOUT_I420,
        ChromaFormat::Yuv422 => AV2_PIXEL_LAYOUT_I422,
        ChromaFormat::Yuv444 => AV2_PIXEL_LAYOUT_I444,
    };
    out.order_hint = 0;
}

/// Releases a picture from [`av2_get_picture`].
///
/// # Safety
/// `pic` must come from a successful [`av2_get_picture`] and not be unref'd twice.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_picture_unref(pic: *mut Av2Picture) {
    if let Some(pic) = unsafe { pic.as_mut() }
        && !pic.internal.is_null()
    {
        drop(unsafe { Box::from_raw(pic.internal as *mut Arc<Frame>) });
        pic.internal = ptr::null_mut();
    }
}

/// Closes a decoder and frees it. Pictures that were taken stay valid until
/// [`av2_picture_unref`].
///
/// # Safety
/// `dec` must come from [`av2_decoder_open`] and must not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_decoder_close(dec: *mut Av2Decoder) {
    if !dec.is_null() {
        drop(unsafe { Box::from_raw(dec) });
    }
}

/// The error of the last failed call on this decoder, or NULL. The pointer is
/// valid until the next call on the decoder.
///
/// # Safety
/// `dec` must come from [`av2_decoder_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_last_error(dec: *mut Av2Decoder) -> *const c_char {
    unsafe { dec.as_ref() }.and_then(|d| d.error.as_ref()).map_or(ptr::null(), |e| e.as_ptr())
}

/// The library version string.
#[unsafe(no_mangle)]
pub extern "C" fn av2_version() -> *const c_char {
    // A string literal is 'static, so the pointer stays valid.
    concat!("av2-vulkan ", env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}
