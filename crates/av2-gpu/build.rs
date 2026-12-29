//! Compiles the shaders with glslang (or $GLSLANG) when it is installed, and
//! otherwise uses the SPIR-V that is checked in next to the sources. Without a
//! compiler, a warning is printed only for shaders whose source is newer than
//! the checked-in SPIR-V, i.e. when the SPIR-V is stale.
use std::{env, fs, path::Path, process::Command};

const SHADERS: [&str; 14] = [
    "inverse_transform",
    "forward_transform",
    "me",
    "inter",
    "refine",
    "predict",
    "rasterize",
    "units",
    "deblock",
    "cdef",
    "ccso",
    "restoration",
    "grain",
    "download",
];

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

/// Copies a Metal shader with the files that it includes, because the library compiles it
/// from a string at run time.
fn resolve(path: &Path) -> String {
    let source = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut out = String::new();
    for line in source.lines() {
        match line.strip_prefix("#include \"").and_then(|rest| rest.strip_suffix('"')) {
            Some(name) => out += &resolve(&path.with_file_name(name)),
            None => out += &format!("{line}\n"),
        }
    }
    out
}

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rustc-check-cfg=cfg(metal)");
    let is_macos = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos");
    if is_macos && env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        println!("cargo:rustc-cfg=metal");
        let out_dir = env::var("OUT_DIR").unwrap();
        for name in SHADERS {
            let code = resolve(Path::new(&format!("shaders/metal/{name}.metal")));
            fs::write(Path::new(&out_dir).join(format!("{name}.metal")), code).unwrap();
        }
        return;
    }
    println!("cargo:rerun-if-env-changed=GLSLANG");
    let out_dir_string = env::var("OUT_DIR").unwrap();
    let out_dir = Path::new(&out_dir_string);
    match compiler() {
        Some(compiler) => {
            for name in SHADERS {
                let out = out_dir.join(format!("{name}.spv"));
                let source = format!("shaders/{name}.comp");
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
            for name in SHADERS {
                let source = Path::new(&format!("shaders/{name}.comp")).to_path_buf();
                let spv = Path::new(&format!("shaders/{name}.spv")).to_path_buf();
                if stale(&source, &spv) {
                    println!(
                        "cargo:warning=no glslang found and {name}.comp is newer than the checked-in {name}.spv; using the stale SPIR-V — regenerate it"
                    );
                }
                fs::copy(spv, out_dir.join(format!("{name}.spv"))).unwrap();
            }
        }
    }
}
