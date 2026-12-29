//! av2play: plays a length-delimited AV2 stream in a window.
//!
//!     av2play <input.obu> [--fps N] [--cpu]
//!
//! Decodes on the GPU (Vulkan compute, or Metal on macOS) when a device is available, else
//! on the CPU, and presents with a second Vulkan or Metal device. `--fps` sets the frame rate,
//! since raw OBU streams carry no timing (default 25).

#[cfg(not(target_os = "macos"))]
mod present;
#[cfg(target_os = "macos")]
#[path = "present_metal.rs"]
mod present;

use av2_bitstream::{Obu, leb128};
use av2_decoder::{Decoder as CpuDecoder, Frame};
use present::Presenter;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

#[cfg(feature = "gpu")]
use av2_gpu::{Context, Decoder as GpuDecoder};

enum Dec {
    Cpu(Box<CpuDecoder>),
    #[cfg(feature = "gpu")]
    Gpu(Option<Box<GpuDecoder>>),
}

impl Dec {
    fn open(use_gpu: bool) -> Result<(Self, &'static str), String> {
        #[cfg(feature = "gpu")]
        if use_gpu
            && let Ok(context) = Context::with_device_filter(None)
            && let Ok(decoder) = GpuDecoder::new(&context)
        {
            return Ok((Self::Gpu(Some(Box::new(decoder))), "GPU"));
        }
        Ok((Self::Cpu(Box::default()), "CPU"))
    }

    fn feed(&mut self, obu: &Obu, shown: &mut VecDeque<Arc<Frame>>) -> Result<(), String> {
        match self {
            Self::Cpu(decoder) => {
                shown.extend(decoder.decode(obu).map_err(|e| e.to_string())?);
            }
            #[cfg(feature = "gpu")]
            Self::Gpu(slot) => {
                let decoder = slot.as_mut().ok_or("decoder was flushed")?;
                for picture in decoder.decode(obu).map_err(|e| e.to_string())? {
                    shown.push_back(Arc::new(Frame {
                        width: picture.width,
                        height: picture.height,
                        bit_depth: picture.bit_depth,
                        chroma_format: picture.chroma_format,
                        planes: picture.read().map_err(|e| e.to_string())?,
                    }));
                }
            }
        }
        Ok(())
    }

    fn finish(&mut self, shown: &mut VecDeque<Arc<Frame>>) -> Result<(), String> {
        match self {
            Self::Cpu(decoder) => {
                shown.extend(decoder.finish().map_err(|e| e.to_string())?);
            }
            #[cfg(feature = "gpu")]
            Self::Gpu(slot) => {
                if let Some(decoder) = slot.take() {
                    for picture in decoder.finish().map_err(|e| e.to_string())? {
                        shown.push_back(Arc::new(Frame {
                            width: picture.width,
                            height: picture.height,
                            bit_depth: picture.bit_depth,
                            chroma_format: picture.chroma_format,
                            planes: picture.read().map_err(|e| e.to_string())?,
                        }));
                    }
                }
            }
        }
        Ok(())
    }
}

struct App {
    data: Vec<u8>,
    /// Byte ranges of the length-delimited OBUs: (after the size, end).
    obus: Vec<(usize, usize)>,
    index: usize,
    decoder: Dec,
    shown: VecDeque<Arc<Frame>>,
    eos: bool,
    window: Option<Arc<Window>>,
    presenter: Option<Presenter>,
    next_frame: Instant,
    frame_duration: Duration,
    sized: bool,
}

impl App {
    /// Decodes until a picture is ready to show or the stream ends.
    fn pump(&mut self) -> Result<(), String> {
        while self.shown.is_empty() && !self.eos {
            if self.index >= self.obus.len() {
                self.eos = true;
                self.decoder.finish(&mut self.shown)?;
                break;
            }
            let (start, end) = self.obus[self.index];
            self.index += 1;
            let obu = Obu::parse(&self.data[start..end]).map_err(|e| e.to_string())?;
            self.decoder.feed(&obu, &mut self.shown)?;
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // Poll, so about_to_wait runs continuously and frames are shown on time;
        // the default Wait mode would sleep until an OS event (e.g. mouse movement).
        event_loop.set_control_flow(ControlFlow::Poll);
        let window = event_loop
            .create_window(Window::default_attributes().with_title("av2play"))
            .expect("create window");
        let window = Arc::new(window);
        // A local, so that what it holds is dropped before the window in every edition.
        let presenter = Presenter::new(&window);
        match presenter {
            Ok(presenter) => {
                self.presenter = Some(presenter);
                self.window = Some(window);
            }
            Err(e) => {
                eprintln!("av2play: no device can present: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let WindowEvent::CloseRequested = event {
            event_loop.exit();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        if now < self.next_frame {
            return;
        }
        if self.pump().is_err() {
            event_loop.exit();
            return;
        }
        let Some(frame) = self.shown.pop_front() else {
            // The stream is over.
            event_loop.exit();
            return;
        };
        if !self.sized {
            self.sized = true;
            if let Some(window) = &self.window {
                let _ = window
                    .request_inner_size(winit::dpi::PhysicalSize::new(frame.width, frame.height));
            }
        }
        if let (Some(presenter), Some(window)) = (&mut self.presenter, &self.window)
            && let Err(e) = presenter.show(&frame, window)
        {
            eprintln!("av2play: present: {e}");
            event_loop.exit();
        }
        self.next_frame = now + self.frame_duration;
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = None;
    let mut fps = 25.0;
    let mut cpu = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--fps" => fps = args.next().ok_or("--fps needs a value")?.parse()?,
            "--cpu" => cpu = true,
            _ if input.is_none() => input = Some(arg),
            _ => return Err(format!("unexpected argument: {arg}").into()),
        }
    }
    let input = input.ok_or(
        "usage: av2play <input.obu> [--fps N] [--cpu]\n\
                             sample clips: clips/tears1080.obu, clips/tears4k.obu",
    )?;
    let data = std::fs::read(&input).map_err(|e| format!("cannot read {input}: {e}"))?;

    // Split the stream into OBU byte ranges.
    let mut obus = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        let (len, used) = leb128(&data[pos..])?;
        let len = len as usize;
        if pos + used + len > data.len() {
            break;
        }
        obus.push((pos + used, pos + used + len));
        pos += used + len;
    }

    let (decoder, backend) = Dec::open(!cpu)?;
    eprintln!("av2play: decoding {input} on the {backend} at {fps} fps");
    let mut app = App {
        data,
        obus,
        index: 0,
        decoder,
        shown: VecDeque::new(),
        eos: false,
        window: None,
        presenter: None,
        next_frame: Instant::now(),
        frame_duration: Duration::from_secs_f64(1.0 / fps),
        sized: false,
    };
    let event_loop = EventLoop::new()?;
    event_loop.run_app(&mut app)?;
    Ok(())
}
