//! Pictures per second of the CPU decoder, to compare with the example `thr` of av2-gpu:
//! `thr_cpu <stream.obu> [seconds]`.
use av2_bitstream::ObuIter;
use av2_decoder::Decoder;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: thr_cpu <stream.obu> [seconds]")?;
    let seconds: f64 = args.next().map_or(Ok(2.0), |s| s.parse())?;
    let data = std::fs::read(path)?;
    let (start, mut count) = (Instant::now(), 0);
    while start.elapsed().as_secs_f64() < seconds {
        let mut decoder = Decoder::default();
        for obu in ObuIter::new(&data) {
            count += decoder.decode(&obu?)?.len();
        }
        count += decoder.finish()?.len();
    }
    println!("CPU: {:.1} pictures per second", count as f64 / start.elapsed().as_secs_f64());
    Ok(())
}
