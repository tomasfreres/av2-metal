//! Like av2dec, but decodes on the GPU: `gpu_dec <input.obu> <output.yuv>`.
//! 8-bit samples use one byte, others two bytes in little endian order.
use av2_bitstream::ObuIter;
use av2_decoder::Frame;
use av2_gpu::{Context, Decoder, Picture};
use std::{io::Write, sync::Arc};

fn write(
    output: &mut impl Write,
    pictures: &[Arc<Picture>],
) -> Result<(), Box<dyn std::error::Error>> {
    for picture in pictures {
        let frame = Frame {
            width: picture.width,
            height: picture.height,
            bit_depth: picture.bit_depth,
            chroma_format: picture.chroma_format,
            planes: picture.read()?,
        };
        let mut bytes = Vec::new();
        frame.write_raw(frame.bit_depth > 8, &mut bytes);
        output.write_all(&bytes)?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = &args[..] else {
        return Err("usage: gpu_dec <input.obu> <output.yuv>".into());
    };
    let data = std::fs::read(input)?;
    let mut output = std::fs::File::create(output)?;
    let context = Context::new()?;
    let mut decoder = Decoder::new(&context)?;
    for obu in ObuIter::new(&data) {
        write(&mut output, &decoder.decode(&obu?)?)?;
    }
    write(&mut output, &decoder.finish()?)?;
    Ok(())
}
