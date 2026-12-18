//! Model management for the TensorHive shell: local GGUF scanning, a curated
//! HuggingFace catalog of architectures the engine is validated against, and
//! background downloads with progress events. Everything runs in plain
//! threads — the shell has no async runtime.

use serde::Serialize;
use std::path::{Path, PathBuf};

/// Curated catalog of GGUF repos whose architectures tensorhive is validated
/// against (llama/mistral/mixtral/qwen2/qwen2moe/qwen3/gemma3). File lists are
/// fetched live from the HF API; this only decides which repos are worth
/// showing and how to describe them.
pub struct CatalogEntry {
    pub name: &'static str,
    pub repo: &'static str,
    pub arch: &'static str,
    pub params_b: f32,
    pub note: &'static str,
    pub moe: bool,
}

pub const CATALOG: &[CatalogEntry] = &[
    CatalogEntry { name: "Qwen3 0.6B", repo: "Qwen/Qwen3-0.6B-GGUF", arch: "qwen3", params_b: 0.6, note: "tiny, fast sanity check", moe: false },
    CatalogEntry { name: "Qwen3 1.7B", repo: "Qwen/Qwen3-1.7B-GGUF", arch: "qwen3", params_b: 1.7, note: "small dense", moe: false },
    CatalogEntry { name: "Qwen3 4B", repo: "Qwen/Qwen3-4B-GGUF", arch: "qwen3", params_b: 4.0, note: "strong small dense", moe: false },
    CatalogEntry { name: "Qwen3 8B", repo: "Qwen/Qwen3-8B-GGUF", arch: "qwen3", params_b: 8.0, note: "solid general purpose", moe: false },
    CatalogEntry { name: "Qwen3 14B", repo: "Qwen/Qwen3-14B-GGUF", arch: "qwen3", params_b: 14.0, note: "large dense", moe: false },
    CatalogEntry { name: "Qwen3 32B", repo: "Qwen/Qwen3-32B-GGUF", arch: "qwen3", params_b: 32.0, note: "flagship dense", moe: false },
    CatalogEntry { name: "Qwen3 30B-A3B (MoE)", repo: "Qwen/Qwen3-30B-A3B-GGUF", arch: "qwen3moe", params_b: 30.0, note: "MoE flagship — tensorhive target use-case: 3B active params, fast decode even disk-tiered", moe: true },
    CatalogEntry { name: "Qwen1.5-MoE A2.7B Chat", repo: "qwp4w3hyb/Qwen1.5-MoE-A2.7B-Chat-iMat-GGUF", arch: "qwen2moe", params_b: 14.3, note: "MoE — 2.7B active params; community imatrix conversion (no official GGUF exists)", moe: true },
    CatalogEntry { name: "Qwen2.5 1.5B Instruct", repo: "Qwen/Qwen2.5-1.5B-Instruct-GGUF", arch: "qwen2", params_b: 1.5, note: "small dense", moe: false },
    CatalogEntry { name: "Qwen2.5 7B Instruct", repo: "Qwen/Qwen2.5-7B-Instruct-GGUF", arch: "qwen2", params_b: 7.0, note: "solid dense", moe: false },
    CatalogEntry { name: "Qwen2.5 32B Instruct", repo: "Qwen/Qwen2.5-32B-Instruct-GGUF", arch: "qwen2", params_b: 32.0, note: "large dense", moe: false },
    CatalogEntry { name: "Gemma 3 1B it", repo: "bartowski/google_gemma-3-1b-it-GGUF", arch: "gemma3", params_b: 1.0, note: "validated gemma3", moe: false },
    CatalogEntry { name: "Gemma 3 4B it", repo: "bartowski/google_gemma-3-4b-it-GGUF", arch: "gemma3", params_b: 4.0, note: "strong small", moe: false },
    CatalogEntry { name: "Gemma 3 12B it", repo: "bartowski/google_gemma-3-12b-it-GGUF", arch: "gemma3", params_b: 12.0, note: "solid mid", moe: false },
    CatalogEntry { name: "Gemma 3 27B it", repo: "bartowski/google_gemma-3-27b-it-GGUF", arch: "gemma3", params_b: 27.0, note: "large", moe: false },
    CatalogEntry { name: "Llama 3.2 1B Instruct", repo: "bartowski/Llama-3.2-1B-Instruct-GGUF", arch: "llama", params_b: 1.0, note: "tiny llama", moe: false },
    CatalogEntry { name: "Llama 3.2 3B Instruct", repo: "bartowski/Llama-3.2-3B-Instruct-GGUF", arch: "llama", params_b: 3.0, note: "small llama", moe: false },
    CatalogEntry { name: "Llama 3.1 8B Instruct", repo: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", arch: "llama", params_b: 8.0, note: "solid llama", moe: false },
    CatalogEntry { name: "Mistral 7B Instruct v0.3", repo: "bartowski/Mistral-7B-Instruct-v0.3-GGUF", arch: "mistral", params_b: 7.0, note: "classic dense", moe: false },
    CatalogEntry { name: "Mixtral 8x7B Instruct", repo: "TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF", arch: "mixtral", params_b: 46.7, note: "MoE — tensorhive-tiered", moe: true },
    CatalogEntry { name: "Dolphin Mixtral 8x22B", repo: "bartowski/dolphin-2.9.2-mixtral-8x22b-GGUF", arch: "mixtral", params_b: 141.0, note: "huge MoE — the tensorhive dev target, disk-tiered by design", moe: true },
];

#[derive(Clone, Serialize)]
pub struct LocalModel {
    pub path: String,
    pub name: String,
    pub size_bytes: u64,
    pub arch: String,
    /// Chat template family detected from the embedded jinja (falling back
    /// to arch/filename heuristics): chatml | llama3 | gemma | mistral | plain
    pub template: String,
}

/// Detect the chat-template family. The GGUF `tokenizer.chat_template` jinja
/// is authoritative — every family carries distinctive markers.
pub fn template_hint(jinja: Option<&str>, arch: &str, filename: &str) -> String {
    if let Some(j) = jinja {
        if j.contains("<|im_start|>") {
            return "chatml".into();
        }
        if j.contains("<start_of_turn>") {
            return "gemma".into();
        }
        if j.contains("start_header_id") {
            return "llama3".into();
        }
        if j.contains("[INST]") {
            return "mistral".into();
        }
    }
    let f = filename.to_lowercase();
    if f.contains("mixtral") || f.contains("mistral") {
        return "mistral".into();
    }
    if arch.starts_with("qwen") {
        return "chatml".into();
    }
    if arch.starts_with("gemma") {
        return "gemma".into();
    }
    if arch == "llama" {
        return "llama3".into();
    }
    "plain".into()
}

#[derive(Clone, Serialize)]
pub struct CatalogModel {
    pub name: String,
    pub repo: String,
    pub arch: String,
    pub params_b: f32,
    pub note: String,
    pub moe: bool,
    pub files: Vec<String>,
    pub est_q4_gb: f64,
    pub fit: String,
}

#[derive(Clone, Serialize)]
pub struct DownloadProgress {
    pub id: String,
    pub file: String,
    pub downloaded: u64,
    pub total: u64,
    pub status: String,
    pub dest: String,
    pub error: Option<String>,
}

/// Directories scanned for local models. Same convention as the engine:
/// TENSORHIVE_MODEL_DIRS (semicolon-separated), then common locations.
pub fn model_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("TENSORHIVE_MODEL_DIRS") {
        for d in v.split(';').filter(|s| !s.is_empty()) {
            dirs.push(PathBuf::from(d));
        }
    }
    for cand in ["D:\\models", "C:\\models", "./models", "/sdcard/Download"] {
        let p = PathBuf::from(cand);
        if p.is_dir() && !dirs.iter().any(|x| x == &p) {
            dirs.push(p);
        }
    }
    if dirs.is_empty() {
        if let Some(tmp) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            dirs.push(PathBuf::from(tmp).join("tensorhive-models"));
        }
    }
    dirs
}

pub fn download_dir() -> PathBuf {
    let d = model_dirs().into_iter().next().unwrap_or_else(|| PathBuf::from("."));
    let _ = std::fs::create_dir_all(&d);
    d
}

/// Minimal GGUF header parse for `general.architecture` — reads only the
/// metadata section, never tensor payload. Returns None for non-GGUF or
/// corrupt headers instead of erroring the whole scan.
/// Metadata keys extracted in one pass of the header.
pub struct GgufMeta {
    pub arch: Option<String>,
    pub chat_template: Option<String>,
}

pub fn gguf_meta(path: &Path) -> GgufMeta {
    let mut arch = None;
    let mut chat_template = None;
    read_gguf_kv(path, &mut |k, v| {
        if k == "general.architecture" {
            arch = Some(v.to_string());
        } else if k == "tokenizer.chat_template" {
            chat_template = Some(v.to_string());
        }
    });
    GgufMeta { arch, chat_template }
}

pub fn gguf_arch(path: &Path) -> Option<String> {
    gguf_meta(path).arch
}

/// Single-pass scan of the metadata key-values, reporting only string values
/// (the keys we care about are all strings). Reads at most 16MB — the metadata
/// section of even the largest models is far below that.
fn read_gguf_kv<'a>(path: &Path, on_str: &mut dyn FnMut(&str, &str)) {
    use std::io::Read;
    let buf = (|| {
        let mut f = std::fs::File::open(path).ok()?;
        let mut buf = vec![0u8; 16 << 20];
        let n = f.read(&mut buf).ok()?;
        buf.truncate(n);
        Some(buf)
    })()
    .unwrap_or_default();
    read_gguf_kv_buf(&buf, on_str);
}

fn read_gguf_kv_buf(buf: &[u8], on_str: &mut dyn FnMut(&str, &str)) {
    let mut parse = || -> Option<()> {
    if buf.len() < 24 || &buf[0..4] != b"GGUF" {
        return None;
    }
    let u32v = |o: usize| -> Option<usize> {
        buf.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
    };
    let u64v = |o: usize| -> Option<usize> {
        buf.get(o..o + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize)
    };
    let nkv = u64v(16)?;
    let mut pos = 24usize;
    let read_str = |pos: &mut usize| -> Option<String> {
        let len = u64v(*pos)?;
        *pos += 8;
        let s = String::from_utf8_lossy(buf.get(*pos..*pos + len)?).to_string();
        *pos += len;
        Some(s)
    };
    for _ in 0..nkv {
        let key = read_str(&mut pos)?;
        let ty = u32v(pos)?;
        pos += 4;
        if ty == 8 {
            if let Some(v) = read_str(&mut pos) {
                on_str(&key, &v);
            }
            continue;
        }
        // Skip the value by type.
        let fixed = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4 | 5 | 6 => 4,
            10 | 11 | 12 => 8,
            _ => 0,
        };
        if fixed > 0 {
            pos += fixed;
        } else if ty == 9 {
            let et = u32v(pos)?;
            pos += 4;
            let cnt = u64v(pos)?;
            pos += 8;
            if et == 8 {
                for _ in 0..cnt {
                    let _ = read_str(&mut pos)?;
                }
            } else {
                let esz = match et {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4 | 5 | 6 => 4,
                    _ => 8,
                };
                pos += esz * cnt;
            }
        }
    }
    Some(())
    };
    let _ = parse();
}

pub fn scan_local() -> Vec<LocalModel> {
    let mut out = Vec::new();
    for dir in model_dirs() {
        scan_dir(&dir, 0, &mut out);
    }
    out.sort_by(|a, b| b.size_bytes.cmp(&a.size_bytes));
    out
}

/// True for continuation shards of split GGUFs ("<base>-00002-of-00003" etc):
/// only part 00001 is a loadable entry point.
fn is_nonfirst_part(name: &str) -> bool {
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    let Some(pos) = stem.rfind("-of-") else { return false };
    let before = &stem[..pos];
    let Some(dash) = before.rfind('-') else { return false };
    let num = &before[dash + 1..];
    num.len() == 5 && num != "00001" && num.bytes().all(|b| b.is_ascii_digit())
}

fn scan_dir(dir: &Path, depth: usize, out: &mut Vec<LocalModel>) {
    if depth > 1 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            scan_dir(&p, depth + 1, out);
            continue;
        }
        let name = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        if !name.ends_with(".gguf") {
            continue;
        }
        // Multi-part GGUFs: only the first part is a loadable entry point —
        // the rest are continuation shards the engine finds automatically.
        if is_nonfirst_part(&name) {
            continue;
        }
        let size = ent.metadata().map(|m| m.len()).unwrap_or(0);
        let meta = gguf_meta(&p);
        out.push(LocalModel {
            path: p.display().to_string(),
            name: p.file_name().unwrap_or_default().to_string_lossy().to_string(),
            size_bytes: size,
            arch: meta.arch.clone().unwrap_or_else(|| "?".to_string()),
            template: template_hint(meta.chat_template.as_deref(), meta.arch.as_deref().unwrap_or(""), &name),
        });
    }
}

fn hf_files(agent: &ureq::Agent, repo: &str) -> Vec<String> {
    let url = format!("https://huggingface.co/api/models/{repo}");
    let Ok(resp) = agent.get(&url).call() else { return vec![] };
    let Ok(j) = resp.into_json::<serde_json::Value>() else { return vec![] };
    j["siblings"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter_map(|s| s["rfilename"].as_str().map(|s| s.to_string()))
        .filter(|n| n.ends_with(".gguf"))
        .collect()
}

pub fn catalog(ram_total_gb: f64) -> Vec<CatalogModel> {
    let agent = ureq::AgentBuilder::new()
        .user_agent("tensorhive-shell/0.1")
        .timeout(std::time::Duration::from_secs(20))
        .build();
    let rank = |n: &str| -> i32 {
        if n.contains("Q4_K_M") && !n.contains("-0000") { 0 }
        else if n.contains("Q4_K_M") { 1 }
        else if n.contains("Q5_K_M") { 2 }
        else if n.contains("Q8_0") { 3 }
        else if n.contains("Q6_K") { 4 }
        else { 5 }
    };
    CATALOG
        .iter()
        .map(|e| {
            let mut files = hf_files(&agent, e.repo);
            files.sort_by_key(|n| rank(n));
            files.truncate(8);
            let est_q4_gb = e.params_b as f64 * 0.62;
            let fit = if est_q4_gb < ram_total_gb * 0.5 {
                "comfortable"
            } else if est_q4_gb < ram_total_gb * 0.9 {
                "tight"
            } else if e.moe {
                "disk-tiered (tensorhive specialty)"
            } else {
                "exceeds RAM — heavy disk tiering"
            };
            CatalogModel {
                name: e.name.to_string(),
                repo: e.repo.to_string(),
                arch: e.arch.to_string(),
                params_b: e.params_b,
                note: e.note.to_string(),
                moe: e.moe,
                files,
                est_q4_gb,
                fit: fit.to_string(),
            }
        })
        .collect()
}

/// Streaming download with resume over a `.part` file. Progress is reported
/// through the callback (the caller emits Tauri events); returns the final
/// path. Runs on the calling thread — spawn it.
pub fn download(
    repo: &str,
    file: &str,
    dest_dir: &Path,
    mut progress: impl FnMut(DownloadProgress),
) -> Result<PathBuf, String> {
    use std::io::Read;
    let id = format!("{repo}::{file}");
    let dest = dest_dir.join(file);
    if dest.is_file() {
        progress(DownloadProgress {
            id, file: file.to_string(), downloaded: 0, total: 0,
            status: "done".into(), dest: dest.display().to_string(), error: None,
        });
        return Ok(dest);
    }
    let part = dest_dir.join(format!("{file}.part"));
    let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
    let agent = ureq::AgentBuilder::new()
        .user_agent("tensorhive-shell/0.1")
        .timeout_read(std::time::Duration::from_secs(120))
        .build();
    let mut req = agent.get(&url);
    if have > 0 {
        req = req.set("Range", &format!("bytes={have}-"));
    }
    let resp = req.call().map_err(|e| format!("download start: {e}"))?;
    if have > 0 && resp.status() != 206 {
        // Server ignored the Range header — appending would corrupt. Restart.
        let _ = std::fs::remove_file(&part);
        return download(repo, file, dest_dir, progress);
    }
    let total = resp
        .header("Content-Length")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0)
        + have;
    let mut reader = resp.into_reader();
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&part)
        .map_err(|e| format!("open .part: {e}"))?;
    let mut buf = vec![0u8; 1 << 20];
    let mut downloaded = have;
    let mut emit = |downloaded: u64, total: u64, status: &str, err: Option<String>| {
        progress(DownloadProgress {
            id: format!("{repo}::{file}"),
            file: file.to_string(),
            downloaded,
            total,
            status: status.to_string(),
            dest: dest.display().to_string(),
            error: err,
        })
    };
    emit(downloaded, total, "downloading", None);
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) => {
                emit(downloaded, total, "error", Some(format!("read: {e}")));
                return Err(format!("read: {e}"));
            }
        };
        use std::io::Write;
        if let Err(e) = f.write_all(&buf[..n]) {
            emit(downloaded, total, "error", Some(format!("write: {e}")));
            return Err(format!("write: {e}"));
        }
        downloaded += n as u64;
        emit(downloaded, total, "downloading", None);
    }
    drop(f);
    if total > 0 && downloaded < total {
        // Connection dropped early — keep the .part for resume.
        emit(downloaded, total, "error", Some(format!("incomplete {downloaded}/{total} — retry resumes")));
        return Err("incomplete download".into());
    }
    std::fs::rename(&part, &dest).map_err(|e| format!("finalize: {e}"))?;
    emit(downloaded, total, "done", None);
    Ok(dest)
}
