// build.rs - compile the optional CUDA GEMV kernels to PTX.
//
// The crate must build everywhere (CI, phones, machines without CUDA), so a
// machine without nvcc falls back to the vendored PTX in src/cuda/prebuilt —
// but ONLY when that prebuilt is provably fresh: kernels-manifest.txt next to
// it records the SHA-256 of every CUDA source file, and a mismatch is a hard
// build error, never a silently stale kernel set. When nvcc IS present and
// the compilation itself fails, that is also a hard error: substituting older
// kernels for code the developer just edited is how the v0.2.0 release shipped
// 129 of 204 required kernels.
//
// On Windows nvcc needs cl.exe from MSVC on PATH. We locate the newest MSVC
// toolchain through vswhere, prepend its bin directory and invoke nvcc
// directly, so the caller does not need a developer prompt.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4) — build scripts cannot use external crates here.
// ---------------------------------------------------------------------------

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bitlen = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for v in h {
        out.push_str(&format!("{v:08x}"));
    }
    out
}

// ---------------------------------------------------------------------------
// CUDA source inventory + freshness manifest
// ---------------------------------------------------------------------------

fn collect_cuda_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().map(|n| n == "prebuilt").unwrap_or(false) {
                continue;
            }
            collect_cuda_sources(&p, out);
        } else if let Some(ext) = p.extension().and_then(|x| x.to_str()) {
            if matches!(ext, "cu" | "cuh" | "h" | "hpp") {
                out.push(p);
            }
        }
    }
}

/// (relative forward-slash path, sha256 hex) pairs for every CUDA source file.
fn source_hashes() -> Vec<(String, String)> {
    let mut files = Vec::new();
    collect_cuda_sources(Path::new("src/cuda"), &mut files);
    files.sort();
    files
        .iter()
        .map(|p| {
            // Line-ending normalization: .gitattributes pins LF, but a stray
            // CRLF-writing editor must not invalidate the freshness contract
            // on one platform only. The CI verify step strips trailing \r the
            // same way before hashing.
            let raw = std::fs::read(p).unwrap_or_default();
            let mut data = Vec::with_capacity(raw.len());
            let mut i = 0;
            while i < raw.len() {
                if raw[i] == b'\r' && i + 1 < raw.len() && raw[i + 1] == b'\n' {
                    // skip the \r only; the \n is emitted on the next iteration
                    i += 1;
                    continue;
                }
                data.push(raw[i]);
                i += 1;
            }
            let rel = p.to_string_lossy().replace('\\', "/");
            (rel, sha256_hex(&data))
        })
        .collect()
}

fn render_manifest(hashes: &[(String, String)], nvcc_desc: &str) -> String {
    let mut s = String::from(
        "# tensorhive prebuilt PTX freshness manifest\n\
         # Every line is <sha256 of file bytes>  <path>; the prebuilt PTX files in\n\
         # this directory are valid only while every hash matches the source tree.\n\
         # Regenerate on a CUDA machine with ONYXINE_PTX_REFRESH=1 in the\n\
         # environment of `cargo build` and commit the updated prebuilt/ contents.\n",
    );
    s.push_str(&format!("# generator: {nvcc_desc}\n"));
    for (rel, hex) in hashes {
        s.push_str(&format!("{hex}  {rel}\n"));
    }
    s
}

fn parse_manifest(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter(|l| !l.trim_start().starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| {
            let mut parts = l.split_whitespace();
            let hex = parts.next()?.to_string();
            let rel = parts.next()?.to_string();
            Some((rel, hex))
        })
        .collect()
}

/// Compare committed prebuilt manifest hashes against the live source tree.
/// Returns a human-readable list of mismatches (empty = fresh).
fn staleness_report(manifest_path: &Path) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(manifest_path) else {
        return vec![format!("{} is missing", manifest_path.display())];
    };
    let recorded = parse_manifest(&text);
    if recorded.is_empty() {
        return vec![format!("{} has no hash entries", manifest_path.display())];
    }
    let live: std::collections::HashMap<String, String> =
        source_hashes().into_iter().collect();
    let mut problems = Vec::new();
    for (rel, hex) in &recorded {
        match live.get(rel) {
            Some(cur) if cur == hex => {}
            Some(_) => problems.push(format!("{rel}: source changed since prebuilt was generated")),
            None => problems.push(format!("{rel}: listed in manifest but missing from source tree")),
        }
    }
    let recorded_set: std::collections::HashSet<&String> = recorded.iter().map(|(r, _)| r).collect();
    for rel in live.keys() {
        if !recorded_set.contains(rel) {
            problems.push(format!("{rel}: new CUDA source file not covered by prebuilt manifest"));
        }
    }
    problems
}

// ---------------------------------------------------------------------------
// nvcc discovery
// ---------------------------------------------------------------------------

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

fn nvcc_binary_in(dir: &Path) -> Option<PathBuf> {
    let nvcc = if cfg!(windows) {
        dir.join("bin").join("nvcc.exe")
    } else {
        dir.join("bin").join("nvcc")
    };
    if nvcc.exists() {
        Some(nvcc)
    } else {
        None
    }
}

/// All toolkit nvcc binaries found in the standard roots, newest first by
/// parsed version (lexical ordering breaks on v12 vs v13 comparisons once
/// minor versions differ in width).
fn toolkit_nvcc_all() -> Vec<PathBuf> {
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
            if let Some(nvcc) = nvcc_binary_in(&e.path()) {
                found.push(nvcc);
            }
        }
    }
    found.sort_by(|a, b| {
        nvcc_version(b)
            .cmp(&nvcc_version(a))
    });
    found
}

/// Parse "X.Y" following a marker in a version string.
fn parse_version_after(text: &str, marker: &str) -> Option<(u32, u32)> {
    let pos = text.find(marker)?;
    let rest = text[pos + marker.len()..].trim_start();
    let mut major = String::new();
    let mut minor = String::new();
    let mut chars = rest.chars().peekable();
    while let Some(c) = chars.peek() {
        if c.is_ascii_digit() {
            major.push(*c);
            chars.next();
        } else {
            break;
        }
    }
    if chars.peek() != Some(&'.') {
        return None;
    }
    chars.next();
    while let Some(c) = chars.peek() {
        if c.is_ascii_digit() {
            minor.push(*c);
            chars.next();
        } else {
            break;
        }
    }
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// (major, minor) of a nvcc binary, parsed from `nvcc --version`.
fn nvcc_version(nvcc: &Path) -> Option<(u32, u32)> {
    let o = Command::new(nvcc).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&o.stdout);
    text.lines()
        .find_map(|l| parse_version_after(l, "release "))
}

/// CUDA version the installed DRIVER supports (its JIT ceiling), parsed from
/// nvidia-smi — "CUDA UMD Version: X.Y" in the new format, "CUDA Version: X.Y"
/// in the classic one. None when no driver is present (CI build machines).
///
/// Why this matters: nvcc always stamps the embedded PTX with ITS OWN newest
/// ISA version (a CUDA 13.5 toolkit writes .version 9.5 even when targeting
/// compute_80), and the driver JIT refuses anything above its own CUDA level
/// with CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222). Picking "the newest
/// toolkit" blind is exactly how a perfectly healthy machine ends up with a
/// module that cannot load: toolkit 13.5 + driver UMD 13.3 = dead kernels.
fn driver_cuda_version() -> Option<(u32, u32)> {
    let exe = if cfg!(windows) { "nvidia-smi.exe" } else { "nvidia-smi" };
    let out = Command::new(exe).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if let Some(v) = parse_version_after(line, "CUDA UMD Version:") {
            return Some(v);
        }
        if let Some(v) = parse_version_after(line, "CUDA Version:") {
            return Some(v);
        }
    }
    None
}

fn nvcc_version_desc(nvcc: &Path) -> String {
    match Command::new(nvcc).arg("--version").output() {
        Ok(o) => {
            let text = String::from_utf8_lossy(&o.stdout);
            let release = text
                .lines()
                .find(|l| l.contains("release"))
                .map(|l| l.trim().to_string())
                .unwrap_or_else(|| "unknown version".to_string());
            format!("{} ({release})", nvcc.display())
        }
        Err(_) => format!("{} (unparseable version)", nvcc.display()),
    }
}

/// Branded build-time env resolution (T7-09): ONYXINE_<suffix> wins, legacy
/// TENSORHIVE_<suffix> is the fallback. Duplicate of the runtime envcfg
/// contract — the crate cannot depend on itself during its own build.
fn brand_var(suffix: &str) -> Option<String> {
    env::var(format!("ONYXINE_{suffix}"))
        .ok()
        .or_else(|| env::var(format!("TENSORHIVE_{suffix}")).ok())
}

fn brand_var_os(suffix: &str) -> Option<std::ffi::OsString> {
    env::var_os(format!("ONYXINE_{suffix}"))
        .or_else(|| env::var_os(format!("TENSORHIVE_{suffix}")))
}

/// Resolve the nvcc to use, most explicit first:
/// NVCC env (exact binary) -> CUDA_PATH -> CUDA_HOME -> newest toolkit scan ->
/// plain "nvcc" if it is actually runnable from PATH.
/// ONYXINE_NO_NVCC=1 forces the vendored path even on toolkit machines —
/// exists so the freshness contract itself is testable (and CI can exercise
/// exactly what a toolkit-less user machine will hit).
fn find_nvcc() -> Option<PathBuf> {
    if brand_var("NO_NVCC").map(|v| v == "1").unwrap_or(false) {
        return None;
    }
    // Candidates in priority order: explicit NVCC env, deliberate CUDA_HOME,
    // installer-set CUDA_PATH, the toolkit scan (newest first), bare PATH.
    // Every candidate is filtered against the DRIVER's CUDA level when one
    // is installed: a toolkit newer than the driver emits PTX the driver
    // JIT cannot load (CUDA_ERROR_UNSUPPORTED_PTX_VERSION), so "newest" is
    // only right when the driver agrees. An explicit user pin that violates
    // the ceiling is still honored — with a loud warning, because a broken
    // GPU path that was at least announced is a different beast entirely.
    let mut candidates: Vec<(PathBuf, String, bool)> = Vec::new();
    if let Ok(v) = env::var("NVCC") {
        let p = PathBuf::from(v);
        if p.exists() {
            candidates.push((p, "NVCC env (explicit pin)".to_string(), true));
        }
    }
    for (var, tag) in [("CUDA_HOME", "CUDA_HOME"), ("CUDA_PATH", "CUDA_PATH")] {
        if let Ok(v) = env::var(var) {
            if let Some(nvcc) = nvcc_binary_in(&PathBuf::from(v)) {
                // CUDA_HOME is a deliberate pin; CUDA_PATH is set system-wide by the
                // toolkit installer on Windows — ambient, not intent.
                let deliberate = var == "CUDA_HOME";
                candidates.push((nvcc, format!("{tag} env"), deliberate));
            }
        }
    }
    for nvcc in toolkit_nvcc_all() {
        candidates.push((nvcc, "toolkit scan".to_string(), false));
    }
    let bare = PathBuf::from(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
    if Command::new(&bare).arg("--version").output().is_ok() {
        candidates.push((bare, "PATH".to_string(), false));
    }
    if candidates.is_empty() {
        return None;
    }
    // Dedupe identical paths, keep first (highest-priority) occurrence.
    let mut seen = std::collections::HashSet::new();
    candidates.retain(|(p, _, _)| seen.insert(p.clone()));

    let driver = driver_cuda_version();
    if let Some((dmaj, dmin)) = driver {
        println!("cargo:warning=driver CUDA ceiling: {dmaj}.{dmin} (JIT refuses PTX from newer toolkits)");
    }
    let versioned: Vec<(PathBuf, String, bool, Option<(u32, u32)>)> = candidates
        .into_iter()
        .map(|(p, tag, explicit)| {
            let v = nvcc_version(&p);
            (p, tag, explicit, v)
        })
        .collect();
    let compatible = |(p, tag, explicit, v): &(PathBuf, String, bool, Option<(u32, u32)>)| -> bool {
        match (driver, v) {
            (Some(d), Some(tv)) if *tv > d => {
                if *explicit {
                    println!(
                        "cargo:warning=WARNING: explicit {} nvcc {} is CUDA {:?}, ABOVE the driver ceiling {:?} — honored because you pinned it, but the embedded PTX will JIT-fail on THIS machine (fine when deploying elsewhere)",
                        tag,
                        p.display(),
                        v,
                        driver
                    );
                    true
                } else {
                    println!(
                        "cargo:warning=skipping {} nvcc {} — CUDA {:?} emits PTX above the driver ceiling {:?}; it would JIT-fail at runtime",
                        tag,
                        p.display(),
                        v,
                        driver
                    );
                    false
                }
            }
            _ => true,
        }
    };
    if let Some((p, _, _, _)) = versioned.iter().find(|c| compatible(c)) {
        return Some(p.clone());
    }
    // Every candidate is newer than the driver: take the LOWEST-version one —
    // it has the best JIT odds — and shout about it, because the right fix is
    // a driver update or a CUDA_HOME pin, not silent agreement.
    if let Some((p, tag, _explicit, v)) = versioned
        .iter()
        .min_by(|a, b| a.3.cmp(&b.3))
    {
        println!(
            "cargo:warning=all nvcc candidates exceed the driver CUDA ceiling {:?}; using lowest-version {} ({:?} via {}) — embedded PTX may still be too new, update the driver or pin CUDA_HOME",
            driver,
            p.display(),
            v,
            tag
        );
        return Some(p.clone());
    }
    None
}

fn prep_msvc(cmd: &mut Command) {
    #[cfg(windows)]
    {
        if let Some(bin) = msvc_bin() {
            let cur = env::var("PATH").unwrap_or_default();
            cmd.env("PATH", format!("{};{cur}", bin.display()));
        }
    }
    let _ = cmd;
}

fn error_tail(output: &std::process::Output) -> String {
    let mut msg = String::from_utf8_lossy(&output.stderr).to_string();
    msg.push_str(&String::from_utf8_lossy(&output.stdout));
    // error lines first: nvcc emits pages of unused-variable warnings before
    // the fatal lines, and a naive take(3) hides the failure behind warning spam
    let lines: Vec<&str> = msg.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut picked: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|l| l.contains("error"))
        .take(5)
        .collect();
    if picked.is_empty() {
        picked = lines.iter().copied().skip(lines.len().saturating_sub(5)).collect();
    }
    picked.join(" | ")
}

const STALE_PANIC_ADVICE: &str =
    "The vendored prebuilt PTX is stale relative to src/cuda sources and no nvcc \
     is available to rebuild it. Either install a CUDA toolkit, or regenerate on \
     a CUDA machine with ONYXINE_PTX_REFRESH=1 in the environment of \
     `cargo build` and commit the updated src/cuda/prebuilt/ files. Shipping \
     stale kernels is not an option: v0.2.0 silently shipped 129 of 204 \
     required kernels this way.";

fn main() {
    println!("cargo:rerun-if-changed=src/cuda/kernels.cu");
    println!("cargo:rerun-if-changed=src/cuda/mmq-slim.cu");
    println!("cargo:rerun-if-changed=src/cuda/mmq");
    println!("cargo:rerun-if-changed=src/cuda/prebuilt/kernels-manifest.txt");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    // branded switches: cargo must re-run the build script when EITHER the
    // canonical or the legacy spelling changes (T7-09 transition contract)
    for suffix in ["PTX_REFRESH", "NO_NVCC"] {
        println!("cargo:rerun-if-env-changed=ONYXINE_{suffix}");
        println!("cargo:rerun-if-env-changed=TENSORHIVE_{suffix}");
    }
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let hashes = source_hashes();
    let nvcc = find_nvcc();
    if let Some(n) = &nvcc {
        println!("cargo:warning=nvcc selected: {}", nvcc_version_desc(n));
    }
    let refresh = brand_var_os("PTX_REFRESH").is_some();

    // -- main kernels ---------------------------------------------------------
    let dst = out.join("kernels.ptx");
    let src = PathBuf::from("src/cuda/kernels.cu");
    let mut nvcc_ok = false;
    if let Some(nvcc) = &nvcc {
        // compute_80 PTX JITs on Ampere, Ada, Hopper and Blackwell alike.
        let mut cmd = Command::new(nvcc);
        cmd.args([
            "-ptx",
            "-arch=compute_80",
            "-O3",
            "--std=c++14",
            "-o",
            &dst.to_string_lossy(),
            &src.to_string_lossy(),
        ]);
        prep_msvc(&mut cmd);
        match cmd.output() {
            Ok(o) if o.status.success() => nvcc_ok = true,
            Ok(o) => panic!(
                "nvcc failed compiling kernels.cu — refusing to substitute stale vendored PTX. \
                 Fix the kernel source or the toolkit. nvcc said: {}",
                error_tail(&o)
            ),
            Err(e) => panic!(
                "nvcc at {} could not be executed ({e}) — refusing to substitute stale vendored PTX. \
                 Point NVCC/CUDA_PATH at a working toolkit or remove the broken one.",
                nvcc.display()
            ),
        }
    }
    if nvcc_ok {
        let manifest = render_manifest(&hashes, &nvcc_version_desc(nvcc.as_ref().unwrap()));
        std::fs::write(out.join("kernels-manifest.txt"), &manifest).expect("writing manifest");
    } else {
        // No nvcc on this machine: vendored fallback, but ONLY if provably fresh.
        let problems = staleness_report(Path::new("src/cuda/prebuilt/kernels-manifest.txt"));
        if !problems.is_empty() {
            panic!(
                "{STALE_PANIC_ADVICE}\n\nmanifest mismatches:\n  {}",
                problems.join("\n  ")
            );
        }
        let pre = PathBuf::from("src/cuda/prebuilt/kernels.ptx");
        if pre.exists() {
            std::fs::copy(&pre, &dst).expect("copying prebuilt ptx");
            println!("cargo:warning=nvcc unavailable; using vendored kernels.ptx (verified fresh)");
        } else {
            // The freshness manifest validated but the payload is gone — the
            // checkout is broken. An empty main module would silently disable
            // every custom kernel at runtime; that is how v0.2.0 shipped broken.
            panic!(
                "src/cuda/prebuilt/kernels.ptx is missing while its manifest is fresh. \
                 Restore the committed prebuilt files (git checkout -- src/cuda/prebuilt) \
                 or regenerate with ONYXINE_PTX_REFRESH=1 on a CUDA machine."
            );
        }
        let manifest = std::fs::read_to_string("src/cuda/prebuilt/kernels-manifest.txt")
            .unwrap_or_default();
        std::fs::write(out.join("kernels-manifest.txt"), manifest).expect("writing manifest");
    }

    // -- base-arch kernels ----------------------------------------------------
    // kernels-base.ptx — the same sources at the lowest arch the toolkit still
    // targets (dp4a floor). The sm_80-only tensor-core GEMM is guarded out by
    // __CUDA_ARCH__ in the source. cuda.rs picks this module on pre-Ampere
    // devices where the compute_80 PTX cannot JIT at all — turning "no
    // custom kernels" into "everything except the int8 tensor-core GEMM".
    let base_dst = out.join("kernels-base.ptx");
    let mut bok = false;
    let mut bok_empty_graceful = false;
    if nvcc_ok {
        // The base-arch floor depends on the build toolkit: CUDA 12 can still
        // target compute_61 (Pascal), CUDA 13 dropped everything below Turing
        // (compute_75). Try candidates lowest-first and keep the first one the
        // nvcc at hand accepts — the binary then covers the widest device range
        // the toolchain allows, automatically.
        let mut last_err = String::new();
        let mut arch_probe_attempts = 0usize;
        let mut arch_probe_unsupported_count = 0usize;
        for cand in ["compute_61", "compute_70", "compute_75"] {
            arch_probe_attempts += 1;
            let mut bcmd = Command::new(nvcc.as_ref().unwrap());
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
            prep_msvc(&mut bcmd);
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
                    last_err = error_tail(&o);
                    let msg = String::from_utf8_lossy(&o.stderr).to_string();
                    if msg.contains("Unsupported gpu architecture") {
                        arch_probe_unsupported_count += 1;
                    } else {
                        println!("cargo:warning=nvcc base-arch {cand} failed (trying next): {last_err}");
                    }
                }
                Err(e) => panic!("nvcc could not be executed for base-arch compile: {e}"),
            }
        }
        if !bok {
            // Distinguish "this toolkit no longer offers any pre-Ampere arch"
            // (CUDA keeps dropping old compute_XX — a graceful empty base module
            // is correct there, the device range simply does not exist for this
            // binary) from a real compile failure in arch-guarded kernel code,
            // which must stay a hard error.
            if arch_probe_unsupported_count == arch_probe_attempts {
                println!("cargo:warning=no pre-Ampere base arch supported by this toolkit; base module empty");
                std::fs::write(&base_dst, b"").expect("writing empty base ptx");
                std::fs::write(out.join("base_arch.txt"), b"999").expect("writing base_arch");
                bok_empty_graceful = true;
            } else {
                panic!(
                    "nvcc failed compiling kernels-base at every candidate arch (compute_61/70/75). \
                     Last error: {last_err}"
                );
            }
        }
    }
    if !bok && !bok_empty_graceful {
        let pre = PathBuf::from("src/cuda/prebuilt/kernels-base.ptx");
        if pre.exists() {
            std::fs::copy(&pre, &base_dst).expect("copying prebuilt base ptx");
            let arch = std::fs::read_to_string("src/cuda/prebuilt/base_arch.txt")
                .unwrap_or_else(|_| "999".into());
            std::fs::write(out.join("base_arch.txt"), arch.trim()).expect("writing base_arch");
            println!("cargo:warning=nvcc unavailable; using vendored kernels-base.ptx");
        } else {
            panic!(
                "src/cuda/prebuilt/kernels-base.ptx is missing while its manifest is fresh. \
                 Restore the committed prebuilt files (git checkout -- src/cuda/prebuilt) \
                 or regenerate with ONYXINE_PTX_REFRESH=1 on a CUDA machine."
            );
        }
    }

    // -- mmq kernels ----------------------------------------------------------
    // mmq.ptx - vendored llama.cpp q2_K tensor-core kernels (slim instantiation).
    // Needs c++17 and a separate module; empty file when unavailable so
    // cuda.rs treats MMQ as unavailable and falls back to dp4a.
    println!("cargo:rerun-if-changed=src/cuda/mmq-slim.cu");
    let mmq_dst = out.join("mmq.ptx");
    let mmq_src = PathBuf::from("src/cuda/mmq-slim.cu");
    let mut mok = false;
    if nvcc_ok {
        let mut mcmd = Command::new(nvcc.as_ref().unwrap());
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
        prep_msvc(&mut mcmd);
        match mcmd.output() {
            Ok(o) if o.status.success() => mok = true,
            Ok(o) => panic!(
                "nvcc failed compiling mmq-slim.cu — refusing to substitute stale vendored PTX: {}",
                error_tail(&o)
            ),
            Err(e) => panic!("nvcc could not be executed for mmq compile: {e}"),
        }
    }
    if !mok {
        let pre = PathBuf::from("src/cuda/prebuilt/mmq.ptx");
        if pre.exists() {
            std::fs::copy(&pre, &mmq_dst).expect("copying prebuilt mmq ptx");
            println!("cargo:warning=nvcc unavailable; using vendored mmq.ptx");
        } else {
            panic!(
                "src/cuda/prebuilt/mmq.ptx is missing while its manifest is fresh. \
                 Restore the committed prebuilt files (git checkout -- src/cuda/prebuilt) \
                 or regenerate with ONYXINE_PTX_REFRESH=1 on a CUDA machine."
            );
        }
    }

    // -- optional write-back into the source tree ------------------------------
    // With nvcc present the freshly compiled artifacts are by definition newer
    // than any committed prebuilt. ONYXINE_PTX_REFRESH=1 copies them (plus a
    // regenerated manifest) into src/cuda/prebuilt/ so the freshness contract
    // travels with the commit. Opt-in because writing into the source tree from
    // a build script must never be a surprise side effect.
    if nvcc_ok && refresh {
        let pre_dir = PathBuf::from("src/cuda/prebuilt");
        std::fs::create_dir_all(&pre_dir).expect("creating prebuilt dir");
        std::fs::copy(&dst, pre_dir.join("kernels.ptx")).expect("refreshing kernels.ptx");
        std::fs::copy(&base_dst, pre_dir.join("kernels-base.ptx")).expect("refreshing kernels-base.ptx");
        std::fs::copy(&mmq_dst, pre_dir.join("mmq.ptx")).expect("refreshing mmq.ptx");
        let arch = std::fs::read_to_string(out.join("base_arch.txt")).unwrap_or_else(|_| "999".into());
        std::fs::write(pre_dir.join("base_arch.txt"), arch.trim()).expect("refreshing base_arch.txt");
        let manifest = std::fs::read_to_string(out.join("kernels-manifest.txt"))
            .expect("reading freshly written manifest");
        std::fs::write(pre_dir.join("kernels-manifest.txt"), manifest).expect("refreshing manifest");
        println!("cargo:warning=ONYXINE_PTX_REFRESH: prebuilt PTX files + manifest updated in src/cuda/prebuilt/");
    }

    // -- provenance for --version ------------------------------------------------
    let git_sha = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    // compile-time branding (T7-09): internal rustc-env channels carry the
    // canonical prefix only — these never cross a process boundary as user
    // input, so no legacy fallback is needed on either side
    println!("cargo:rustc-env=ONYXINE_GIT_SHA={git_sha}");
    let manifest_text = std::fs::read_to_string(out.join("kernels-manifest.txt")).unwrap_or_default();
    println!("cargo:rustc-env=ONYXINE_PTX_MANIFEST_SHA256={}", sha256_hex(manifest_text.as_bytes()));
}
