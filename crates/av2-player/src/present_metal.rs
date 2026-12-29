//! Presents decoded frames in a winit window on macOS: a `CAMetalLayer` and one render
//! pipeline whose fragment shader converts the YUV planes to RGB.
//!
//! Like in present.rs, frames cross from the decoder through host memory.
use av2_bitstream::ChromaFormat;
use av2_decoder::Frame;
use objc2::{
    msg_send,
    rc::{Retained, autoreleasepool},
    runtime::{AnyObject, ProtocolObject},
};
use objc2_core_foundation::CGSize;
use objc2_foundation::NSString;
use objc2_metal::*;
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use std::{ffi::c_void, ptr::NonNull};
use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

// MTLCreateSystemDefaultDevice needs this framework.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

type Obj<T> = Retained<ProtocolObject<T>>;

/// `Params` of yuv.metal.
#[repr(C)]
struct Params {
    stride: [i32; 4],
    size: [i32; 2],
    misc: [i32; 2],
}

fn layout_code(format: ChromaFormat) -> i32 {
    match format {
        ChromaFormat::Monochrome => 1,
        ChromaFormat::Yuv420 => 2,
        ChromaFormat::Yuv422 => 3,
        ChromaFormat::Yuv444 => 4,
    }
}

pub struct Presenter {
    device: Obj<dyn MTLDevice>,
    queue: Obj<dyn MTLCommandQueue>,
    pipeline: Obj<dyn MTLRenderPipelineState>,
    layer: Retained<CAMetalLayer>,
    planes: [Option<Obj<dyn MTLBuffer>>; 3],
    /// The device may still read the planes.
    last: Option<Obj<dyn MTLCommandBuffer>>,
}

impl Presenter {
    pub fn new(window: &Window) -> Result<Self, String> {
        let handle = window.window_handle().map_err(|e| e.to_string())?;
        let RawWindowHandle::AppKit(handle) = handle.as_raw() else {
            return Err("the window has no NSView".into());
        };
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let queue = device.newCommandQueue().ok_or("no command queue")?;
        let source = NSString::from_str(include_str!("../shaders/yuv.metal"));
        let library = device
            .newLibraryWithSource_options_error(&source, None)
            .map_err(|e| e.localizedDescription().to_string())?;
        let format = MTLPixelFormat::BGRA8Unorm;
        let info = MTLRenderPipelineDescriptor::new();
        info.setVertexFunction(library.newFunctionWithName(&NSString::from_str("blit")).as_deref());
        info.setFragmentFunction(
            library.newFunctionWithName(&NSString::from_str("yuv")).as_deref(),
        );
        unsafe { info.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(format);
        let pipeline = device
            .newRenderPipelineStateWithDescriptor_error(&info)
            .map_err(|e| e.localizedDescription().to_string())?;

        let layer = CAMetalLayer::new();
        layer.setDevice(Some(&device));
        layer.setPixelFormat(format);
        layer.setFramebufferOnly(true);
        // winit keeps the view as long as the window, and this runs on the main thread.
        unsafe {
            let view: &AnyObject = handle.ns_view.cast().as_ref();
            let _: () = msg_send![view, setLayer: &*layer];
            let _: () = msg_send![view, setWantsLayer: true];
        }
        Ok(Self { device, queue, pipeline, layer, planes: [None, None, None], last: None })
    }

    fn upload(&mut self, index: usize, samples: &[u16]) -> Result<(), String> {
        let size = size_of_val(samples).max(4);
        let slot = &mut self.planes[index];
        if slot.as_ref().is_none_or(|buffer| buffer.length() < size) {
            let mode = MTLResourceOptions::StorageModeShared;
            *slot = self.device.newBufferWithLength_options(size, mode);
        }
        let buffer = slot.as_ref().ok_or("no memory for a plane")?;
        // show() waited until the device is done with it.
        unsafe {
            let to = buffer.contents().as_ptr().cast();
            std::ptr::copy_nonoverlapping(samples.as_ptr(), to, samples.len());
        }
        Ok(())
    }

    /// Uploads `frame` and presents it.
    pub fn show(&mut self, frame: &Frame, window: &Window) -> Result<(), String> {
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        if let Some(last) = self.last.take() {
            last.waitUntilCompleted();
        }
        for (i, plane) in frame.planes.iter().enumerate() {
            self.upload(i, &plane.data)?;
        }
        let stride = |i: usize| frame.planes.get(i).map_or(0, |plane| plane.stride as i32);
        let params = Params {
            stride: [stride(0), stride(1), stride(2), 0],
            size: [frame.width as i32, frame.height as i32],
            misc: [frame.bit_depth.into(), layout_code(frame.chroma_format)],
        };
        autoreleasepool(|_| {
            self.layer.setContentsScale(window.scale_factor());
            self.layer.setDrawableSize(CGSize::new(size.width.into(), size.height.into()));
            // None if the window is hidden, for example.
            let Some(drawable) = self.layer.nextDrawable() else { return Ok(()) };
            let pass = MTLRenderPassDescriptor::new();
            let target = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            target.setTexture(Some(&drawable.texture()));
            target.setLoadAction(MTLLoadAction::DontCare);
            target.setStoreAction(MTLStoreAction::Store);
            let commands = self.queue.commandBuffer().ok_or("no command buffer")?;
            let encoder =
                commands.renderCommandEncoderWithDescriptor(&pass).ok_or("no render encoder")?;
            encoder.setRenderPipelineState(&self.pipeline);
            // Monochrome frames only have the first plane, and the shader does not read others.
            for (i, buffer) in self.planes.iter().enumerate() {
                let buffer = buffer.as_ref().or(self.planes[0].as_ref());
                unsafe { encoder.setFragmentBuffer_offset_atIndex(buffer.map(|b| &**b), 0, i) };
            }
            unsafe {
                let data = NonNull::from(&params).cast::<c_void>();
                encoder.setFragmentBytes_length_atIndex(data, size_of::<Params>(), 3);
                encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            encoder.endEncoding();
            commands.presentDrawable(ProtocolObject::from_ref(&*drawable));
            commands.commit();
            self.last = Some(commands);
            Ok(())
        })
    }
}
