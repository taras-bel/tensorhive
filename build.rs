// build.rs - compile the optional CUDA GEMV kernels to PTX.
//
// The crate must build everywhere (CI, phones, machines without CUDA), so a
// missing nvcc only means an empty PTX file: cuda.rs then uses the cuBLAS f16
// path or the CPU. The generated PTX is included in the binary.
//
// On Windows nvcc needs cl.exe from MSVC on PATH. We locate the newest MSVC
// toolchain through vswhere, prepend its bin directory and invoke nvcc
// directly, so the caller does not need a developer prompt.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn msvc_bin() -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    let vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe";
    if Path::new(vswhere).exists() {
        if let Ok(out) = Command::new(vswhere)
            .args([
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ])
            .output()
        {
            if out.status.success() {
                let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !p.is_empty() {
                    roots.push(PathBuf::from(p));
                }
            }
        }
    }
    roots.push(PathBuf::from(
        r"C:\Program Files\Microsoft Visual Studio\2022\Community",
    ));
    roots.push(PathBuf::from(
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools",
    ));
    for root in roots {
        let tools = root.join("VC").join("Tools").join("MSVC");
        let Ok(rd) = std::fs::read_dir(&tools) else {
            continue;
        };
        let mut versions: Vec<_> = rd.flatten().map(|e| e.path()).collect();
        versions.sort();
        versions.reverse();
        for v in versions {
            let bin = v.join("bin").join("Hostx64").join("x64");
            if bin.join("cl.exe").exists() {
                return Some(bin);
            }
        }
    }
    None
}

fn toolkit_nvcc() -> Option<PathBuf> {
    // Prefer the oldest installed toolkit: PTX is forward compatible, so a
    // PTX ISA emitted by an older nvcc loads on newer drivers, never vice versa.
    let roots = if cfg!(windows) {
        vec![PathBuf::from(
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
        )]
    } else {
        vec![PathBuf::from("/usr/local")]
    };
    let mut found: Vec<PathBuf> = Vec::new();
    for root in roots {
        let Ok(rd) = std::fs::read_dir(&root) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            let nvcc = if cfg!(windows) {
                p.join("bin").join("nvcc.exe")
            } else {
                p.join("bin").join("nvcc")
            };
            if nvcc.exists() {
                found.push(nvcc);
            }
        }
    }
    found.sort();
    found.into_iter().next()
}

fn main() {
    println!("cargo:rerun-if-changed=src/cuda/kernels.cu");
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let dst = out.join("kernels.ptx");
    let src = PathBuf::from("src/cuda/kernels.cu");
    let nvcc = env::var("NVCC")
        .map(PathBuf::from)
        .ok()
        .filter(|p| p.exists())
        .or_else(toolkit_nvcc)
        .unwrap_or_else(|| PathBuf::from("nvcc"));

    // compute_80 PTX JITs on Ampere, Ada, Hopper and Blackwell alike.
    let mut cmd = Command::new(&nvcc);
    cmd.args([
        "-ptx",
        "-arch=compute_80",
        "-O3",
        "--std=c++14",
        "-o",
        &dst.to_string_lossy(),
        &src.to_string_lossy(),
    ]);
    #[cfg(windows)]
    {
        if let Some(bin) = msvc_bin() {
            let cur = env::var("PATH").unwrap_or_default();
            cmd.env("PATH", format!("{};{cur}", bin.display()));
        }
    }

    let ok = match cmd.output() {
        Ok(o) => {
            if !o.status.success() {
                let mut msg = String::from_utf8_lossy(&o.stderr).to_string();
                msg.push_str(&String::from_utf8_lossy(&o.stdout));
                // error lines first: nvcc emits pages of unused-variable
                // warnings before the fatal lines, and a naive take(3) hides
                // the actual failure behind warning spam
                let lines: Vec<&str> = msg.lines().filter(|l| !l.trim().is_empty()).collect();
                let mut picked: Vec<&str> = lines
                    .iter()
                    .copied()
                    .filter(|l| l.contains("error"))
                    .take(3)
                    .collect();
                if picked.is_empty() {
                    picked = lines.iter().copied().take(3).collect();
                }
                let err: String = picked.join(" | ");
                println!("cargo:warning=nvcc failed; CUDA kernels disabled: {err}");
            }
            o.status.success()
        }
        Err(_) => false,
    };
    if !ok {
        // No nvcc at build time (CI runners, end-user machines): fall back to
        // the vendored PTX compiled at the last kernels.cu change. The compute_80
        // PTX JITs forward on every newer driver, so the shipped binary keeps
        // full GPU support. Staleness is impossible to miss: anyone touching
        // kernels.cu on a nvcc-equipped machine regenerates silently, and the
        // prebuilt copies only matter where nvcc is absent.
        let pre = PathBuf::from("src/cuda/prebuilt/kernels.ptx");
        if pre.exists() {
            std::fs::copy(&pre, &dst).expect("copying prebuilt ptx");
            println!("cargo:warning=nvcc unavailable; using vendored kernels.ptx");
        } else {
            std::fs::write(&dst, b"").expect("writing empty ptx");
        }
    }

    // kernels-base.ptx — the same sources at compute_61 (dp4a floor, Pascal
    // GP100-excluded). The sm_80-only tensor-core GEMM is guarded out by
    // __CUDA_ARCH__ in the source. cuda.rs picks this module on pre-Ampere
    // devices where the compute_80 PTX cannot JIT at all — turning "no
    // custom kernels" into "everything except the int8 tensor-core GEMM".
    println!("cargo:rerun-if-changed=src/cuda/kernels.cu");
    let base_dst = out.join("kernels-base.ptx");
    // The base-arch floor depends on the build toolkit: CUDA 12 can still
    // target compute_61 (Pascal), CUDA 13 dropped everything below Turing
    // (compute_75). Try candidates lowest-first and keep the first one the
    // nvcc at hand accepts — the binary then covers the widest device range
    // the toolchain allows, automatically.
    let mut bok = false;
    for cand in ["compute_61", "compute_70", "compute_75"] {
        let mut bcmd = Command::new(&nvcc);
        bcmd.args([
            "-ptx",
            &format!("-arch={cand}"),
            "-O3",
            "--std=c++17",
            "-I",
            "src",
            "-o",
            &base_dst.to_string_lossy(),
            &src.to_string_lossy(),
        ]);
        #[cfg(windows)]
        {
            if let Some(bin) = msvc_bin() {
                let cur = env::var("PATH").unwrap_or_default();
                bcmd.env("PATH", format!("{};{cur}", bin.display()));
            }
        }
        match bcmd.output() {
            Ok(o) if o.status.success() => {
                println!("cargo:warning=base-arch kernels compiled at {cand}");
                // Record the winning arch for the runtime module picker:
                // loading a compute_75 base on a Pascal sm_61 device would
                // fail the JIT anyway, but skipping it deliberately gives a
                // clean fallback instead of a wasted driver round-trip.
                let num = cand.trim_start_matches("compute_");
                std::fs::write(out.join("base_arch.txt"), num).expect("writing base_arch");
                bok = true;
                break;
            }
            Ok(o) => {
                let msg = String::from_utf8_lossy(&o.stderr).to_string();
                if !msg.contains("Unsupported gpu architecture") {
                    let err: String = msg
                        .lines()
                        .filter(|l| !l.trim().is_empty())
                        .take(3)
                        .collect::<Vec<_>>()
                        .join(" | ");
                    println!("cargo:warning=nvcc base-arch {cand} failed (trying next): {err}");
                }
            }
            Err(_) => break,
        }
    }
    if !bok {
        let pre = PathBuf::from("src/cuda/prebuilt/kernels-base.ptx");
        if pre.exists() {
            std::fs::copy(&pre, &base_dst).expect("copying prebuilt base ptx");
            let arch = std::fs::read_to_string("src/cuda/prebuilt/base_arch.txt")
                .unwrap_or_else(|_| "999".into());
            std::fs::write(out.join("base_arch.txt"), arch.trim()).expect("writing base_arch");
            println!("cargo:warning=nvcc unavailable; using vendored kernels-base.ptx");
        } else {
            std::fs::write(&base_dst, b"").expect("writing empty base ptx");
            std::fs::write(out.join("base_arch.txt"), b"999").expect("writing base_arch");
        }
    }

    // mmq.ptx - vendored llama.cpp q2_K tensor-core kernels (slim instantiation).
    // Needs c++17 and a separate module; empty file when nvcc is missing so
    // cuda.rs treats MMQ as unavailable and falls back to dp4a.
    println!("cargo:rerun-if-changed=src/cuda/mmq-slim.cu");
    let mmq_dst = out.join("mmq.ptx");
    let mmq_src = PathBuf::from("src/cuda/mmq-slim.cu");
    let mut mcmd = Command::new(&nvcc);
    mcmd.args([
        "-ptx",
        "-arch=compute_80",
        "-O3",
        "--std=c++17",
        "-I",
        "src",
        "-o",
        &mmq_dst.to_string_lossy(),
        &mmq_src.to_string_lossy(),
    ]);
    #[cfg(windows)]
    {
        if let Some(bin) = msvc_bin() {
            let cur = env::var("PATH").unwrap_or_default();
            mcmd.env("PATH", format!("{};{cur}", bin.display()));
        }
    }
    let mok = match mcmd.output() {
        Ok(o) => {
            if !o.status.success() {
                let mut msg = String::from_utf8_lossy(&o.stderr).to_string();
                msg.push_str(&String::from_utf8_lossy(&o.stdout));
                // error lines first: nvcc emits pages of unused-variable
                // warnings before the fatal lines, and a naive take(3) hides
                // the actual failure behind warning spam
                let lines: Vec<&str> = msg.lines().filter(|l| !l.trim().is_empty()).collect();
                let mut picked: Vec<&str> = lines
                    .iter()
                    .copied()
                    .filter(|l| l.contains("error"))
                    .take(3)
                    .collect();
                if picked.is_empty() {
                    picked = lines.iter().copied().take(3).collect();
                }
                let err: String = picked.join(" | ");
                println!("cargo:warning=nvcc mmq failed; MMQ kernels disabled: {err}");
            }
            o.status.success()
        }
        Err(_) => false,
    };
    if !mok {
        let pre = PathBuf::from("src/cuda/prebuilt/mmq.ptx");
        if pre.exists() {
            std::fs::copy(&pre, &mmq_dst).expect("copying prebuilt mmq ptx");
            println!("cargo:warning=nvcc unavailable; using vendored mmq.ptx");
        } else {
            std::fs::write(&mmq_dst, b"").expect("writing empty mmq ptx");
        }
    }
}
