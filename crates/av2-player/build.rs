//! Compiles the shaders with glslang (or $GLSLANG) when it is installed, and
//! otherwise uses the SPIR-V that is checked in next to the sources. Without a
//! compiler, a warning is printed only for shaders whose source is newer than
//! the checked-in SPIR-V, i.e. when the SPIR-V is stale.
use std::{env, fs, path::Path, process::Command};

const SHADERS: [(&str, &str); 2] = [("blit", "vert"), ("yuv", "frag")];

/// The first shader compiler on PATH: $GLSLANG, glslangValidator, or glslang
/// (glslang 15+ merged the validator into the main binary).
fn compiler() -> Option<String> {
    let mut candidates = Vec::new();
    if let Ok(c) = env::var("GLSLANG") {
        candidates.push(c);
    }
    candidates.push("glslangValidator".to_string());
    candidates.push("glslang".to_string());
    candidates.into_iter().find(|c| {
        Command::new(c).arg("--version").output().map(|o| o.status.success()).unwrap_or(false)
    })
}

/// Whether `source` is newer than `spv`, or `spv` is missing.
fn stale(source: &Path, spv: &Path) -> bool {
    let Ok(source_time) = fs::metadata(source).and_then(|m| m.modified()) else {
        return false;
    };
    match fs::metadata(spv).and_then(|m| m.modified()) {
        Ok(spv_time) => source_time > spv_time,
        Err(_) => true,
    }
}

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLANG");
    if env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos") {
        // present_metal.rs contains the source of its shader.
        return;
    }
    let out_dir_string = env::var("OUT_DIR").unwrap();
    let out_dir = Path::new(&out_dir_string);
    match compiler() {
        Some(compiler) => {
            for (name, kind) in SHADERS {
                let out = out_dir.join(format!("{name}.spv"));
                let source = format!("shaders/{name}.{kind}");
                let result = Command::new(&compiler)
                    .args(["-V", "--target-env", "vulkan1.3", &source, "-o"])
                    .arg(&out)
                    .output();
                match result {
                    Ok(o) if o.status.success() => {}
                    Ok(o) => panic!("{source}:\n{}", String::from_utf8_lossy(&o.stdout)),
                    Err(e) => panic!("{compiler}: {e}"),
                }
            }
        }
        None => {
            for (name, kind) in SHADERS {
                let source = Path::new(&format!("shaders/{name}.{kind}")).to_path_buf();
                let spv = Path::new(&format!("shaders/{name}.spv")).to_path_buf();
                if stale(&source, &spv) {
                    println!(
                        "cargo:warning=no glslang found and {name}.{kind} is newer than the checked-in {name}.spv; using the stale SPIR-V — regenerate it"
                    );
                }
                fs::copy(spv, out_dir.join(format!("{name}.spv"))).unwrap();
            }
        }
    }
}
