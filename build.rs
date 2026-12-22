//! Build script: compiles `kernels/*.metal` into `$OUT_DIR/silicon_infer.metallib` on macOS
//! using `xcrun -sdk macosx metal` + `metallib`. If the Xcode Metal CLI toolchain is not
//! installed (e.g. Command Line Tools only), emits a warning and lets `src/metal/device.rs`
//! fall back to runtime `newLibraryWithSource` seamlessly.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const KERNEL_FILES: &[&str] = &[
    "kernels/dequant.metal",
    "kernels/ops.metal",
    "kernels/moe.metal",
    "kernels/attention.metal",
    "kernels/prefill.metal",
    "kernels/llama.metal",
    "kernels/qwen35.metal",
];

fn main() {
    println!("cargo:rustc-check-cfg=cfg(silicon_coreai)");
    for f in KERNEL_FILES {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-changed=swift/CoreAIBridge.swift");
    println!("cargo:rerun-if-changed=swift/ImageLoad.swift");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let combined_metal = out_dir.join("silicon_infer_all.metal");
    let air_path = out_dir.join("silicon_infer.air");
    let metallib_path = out_dir.join("silicon_infer.metallib");

    // Concatenate all shader sources in dependency order so a single Metal library is built.
    let mut source = String::new();
    for f in KERNEL_FILES {
        if Path::new(f).exists() {
            source.push_str(&format!("\n// === {f} ===\n"));
            source.push_str(&fs::read_to_string(f).expect("failed to read .metal file"));
        }
    }
    fs::write(&combined_metal, &source).expect("failed to write combined .metal");

    // Try compiling with `xcrun -sdk macosx metal` -> `.air` -> `.metallib`.
    let metal_ok = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-O3",
            "-std=metal3.1",
            "-c",
            combined_metal.to_str().unwrap(),
            "-o",
            air_path.to_str().unwrap(),
        ])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if !metal_ok {
        println!("cargo:warning=xcrun metal unavailable; Metal backend will compile shaders at runtime via newLibraryWithSource");
        compile_coreai_bridge(&out_dir);
        return;
    }

    let lib_ok = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metallib",
            air_path.to_str().unwrap(),
            "-o",
            metallib_path.to_str().unwrap(),
        ])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if lib_ok {
        println!(
            "cargo:rustc-env=SILICON_INFER_METALLIB={}",
            metallib_path.display()
        );
    } else {
        println!("cargo:warning=xcrun metallib failed; falling back to runtime newLibraryWithSource");
    }

    compile_coreai_bridge(&out_dir);
}

fn compile_coreai_bridge(out_dir: &Path) {
    let src = Path::new("swift/CoreAIBridge.swift");
    if !src.exists() {
        return;
    }
    let dylib = out_dir.join("libsilicon_coreai.dylib");
    let status = Command::new("swiftc")
        .args([
            "-O",
            "-parse-as-library",
            "-emit-library",
            "-module-name",
            "SiliconCoreAI",
            "-framework",
            "CoreAI",
            src.to_str().unwrap(),
            "swift/ImageLoad.swift",
            "-framework",
            "ImageIO",
            "-framework",
            "CoreGraphics",
            "-o",
            dylib.to_str().unwrap(),
        ])
        .status();
    match status {
        Ok(s) if s.success() => {
            println!("cargo:rustc-cfg=silicon_coreai");
            println!("cargo:rustc-link-search=native={}", out_dir.display());
            println!("cargo:rustc-link-lib=dylib=silicon_coreai");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
            println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
            if let Some(profile_dir) = out_dir.parent().and_then(|p| p.parent()).and_then(|p| p.parent())
            {
                let _ = fs::copy(&dylib, profile_dir.join("libsilicon_coreai.dylib"));
            }
        }
        _ => {
            println!("cargo:warning=swiftc CoreAI bridge unavailable; .litertlm ANE decode will be disabled");
        }
    }
}
