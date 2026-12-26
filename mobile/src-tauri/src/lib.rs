//! TensorHive mobile shell: launches the engine and streams output.

pub mod engine;
pub mod models;

use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, State};

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobConfig {
    pub model: String,
    pub action: String,
    pub prompt: String,
    pub max_tokens: usize,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub ctx: usize,
    pub cache_mb: usize,
    pub threads: usize,
    pub kv_int8: bool,
    pub no_bos: bool,
    pub speculative: bool,
    pub prefetch: usize,
    #[serde(default)]
    pub device: String,
}

#[derive(Clone, Serialize)]
pub struct LineEvent {
    pub line: String,
    pub kind: String,
}

#[derive(Default)]
pub struct JobState {
    child: Arc<Mutex<Option<Child>>>,
    running: Arc<AtomicBool>,
}

fn engine_path(app: &AppHandle) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("ONYXINE_BIN").or_else(|_| std::env::var("TENSORHIVE_BIN")) {
        return Some(std::path::PathBuf::from(p));
    }
    // T7-09: prefer the onyxine binary in every location, fall back to a
    // legacy tensorhive sibling install so old layouts keep working.
    let exe_names: &[&str] = if cfg!(windows) {
        &["onyxine.exe", "tensorhive.exe"]
    } else {
        &["onyxine", "tensorhive"]
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in exe_names {
                for cand in [dir.join(name), dir.join("resources").join(name)] {
                    if cand.exists() {
                        return Some(cand);
                    }
                }
            }
        }
    }
    if let Ok(res) = app.path().resource_dir() {
        for name in exe_names {
            let cand = res.join(name);
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

fn build_args(cfg: &JobConfig) -> Vec<String> {
    let mut a = vec![cfg.action.clone(), "--model".into(), cfg.model.clone()];
    match cfg.action.as_str() {
        "generate" => {
            a.push("--prompt".into());
            a.push(cfg.prompt.clone());
            a.push("--max-tokens".into());
            a.push(cfg.max_tokens.max(1).to_string());
            a.push("--temp".into());
            a.push(cfg.temp.to_string());
            a.push("--top-k".into());
            a.push(cfg.top_k.to_string());
            a.push("--top-p".into());
            a.push(cfg.top_p.to_string());
            a.push("--ctx".into());
            a.push(cfg.ctx.max(16).to_string());
            a.push("--expert-cache-mb".into());
            a.push(cfg.cache_mb.to_string());
            a.push("--threads".into());
            a.push(cfg.threads.to_string());
            if cfg.kv_int8 {
                a.push("--kv-int8".into());
            }
            if cfg.no_bos {
                a.push("--no-bos".into());
            }
            if cfg.speculative {
                a.push("--speculative".into());
            }
            a.push("--prefetch".into());
            a.push(cfg.prefetch.to_string());
            if !cfg.device.is_empty() {
                a.push("--device".into());
                a.push(cfg.device.clone());
            }
        }
        "bench" => {
            a.push("--prompt".into());
            a.push(cfg.prompt.clone());
            a.push("--tokens".into());
            a.push(cfg.max_tokens.max(1).to_string());
            a.push("--ctx".into());
            a.push(cfg.ctx.max(16).to_string());
            a.push("--threads".into());
            a.push(cfg.threads.to_string());
            a.push("--expert-cache-mb".into());
            a.push(cfg.cache_mb.to_string());
            if cfg.kv_int8 {
                a.push("--kv-int8".into());
            }
            if !cfg.device.is_empty() {
                a.push("--device".into());
                a.push(cfg.device.clone());
            }
        }
        _ => {}
    }
    a
}

fn spawn_engine(app: &AppHandle, cfg: &JobConfig) -> Result<Child, String> {
    let bin = engine_path(app)
        .ok_or_else(|| "TensorHive engine not found (set TENSORHIVE_BIN or bundle it)".to_string())?;
    let dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    Command::new(&bin)
        .args(build_args(cfg))
        .current_dir(&dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start {}: {e}", bin.display()))
}

fn spawn_reader<R: std::io::Read + Send + 'static>(app: AppHandle, stream: R, kind: &'static str) {
    std::thread::spawn(move || {
        let reader = BufReader::new(stream);
        for line in reader.lines().map_while(Result::ok) {
            let _ = app.emit("job-line", LineEvent { line, kind: kind.to_string() });
        }
    });
}

#[tauri::command]
async fn start_job(app: AppHandle, state: State<'_, JobState>, cfg: JobConfig) -> Result<(), String> {
    if state.running.swap(true, Ordering::SeqCst) {
        return Err("a job is already running".to_string());
    }
    let mut child = match spawn_engine(&app, &cfg) {
        Ok(c) => c,
        Err(e) => {
            state.running.store(false, Ordering::SeqCst);
            return Err(e);
        }
    };
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let child_slot = state.child.clone();
    if let Ok(mut slot) = child_slot.lock() {
        *slot = Some(child);
    }
    if let Some(out) = stdout {
        spawn_reader(app.clone(), out, "out");
    }
    if let Some(err) = stderr {
        spawn_reader(app.clone(), err, "err");
    }

    let running = state.running.clone();
    let waiter_slot = state.child.clone();
    let app2 = app.clone();
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_millis(200));
        let mut guard = match waiter_slot.lock() {
            Ok(g) => g,
            Err(_) => break,
        };
        match guard.as_mut() {
            Some(c) => match c.try_wait() {
                Ok(Some(status)) => {
                    *guard = None;
                    running.store(false, Ordering::SeqCst);
                    let msg = if status.success() {
                        String::new()
                    } else {
                        format!("exit code {:?}", status.code())
                    };
                    let _ = app2.emit("job-finished", msg);
                    break;
                }
                Ok(None) => {}
                Err(_) => {
                    *guard = None;
                    running.store(false, Ordering::SeqCst);
                    break;
                }
            },
            None => break,
        }
    });
    Ok(())
}

#[tauri::command]
fn stop_job(state: State<'_, JobState>) -> Result<(), String> {
    if let Ok(mut guard) = state.child.lock() {
        if let Some(child) = guard.as_mut() {
            let _ = child.kill();
        }
    }
    Ok(())
}

#[tauri::command]
fn scan_models() -> Vec<models::LocalModel> {
    models::scan_local()
}

#[tauri::command]
fn hf_catalog() -> Result<Vec<models::CatalogModel>, String> {
    // RAM total drives the fit labels; env override wins when set.
    let ram_gb = probe_ram_gb().unwrap_or(16.0);
    Ok(models::catalog(ram_gb))
}

fn probe_ram_gb() -> Option<f64> {
    if let Ok(v) = std::env::var("ONYXINE_RAM_GB").or_else(|_| std::env::var("TENSORHIVE_RAM_GB")) {
        return v.parse().ok();
    }
    #[cfg(unix)]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
            for line in s.lines() {
                if line.starts_with("MemTotal:") {
                    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
                    return Some(kb / 1e6);
                }
            }
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStat {
            len: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page: u64,
            avail_page: u64,
            total_virt: u64,
            avail_virt: u64,
            avail_ext: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(buf: *mut MemStat) -> i32;
        }
        unsafe {
            let mut st: MemStat = std::mem::zeroed();
            st.len = std::mem::size_of::<MemStat>() as u32;
            if GlobalMemoryStatusEx(&mut st) != 0 {
                return Some(st.total_phys as f64 / 1e9);
            }
        }
    }
    None
}

#[tauri::command]
fn download_model(app: AppHandle, repo: String, file: String) -> Result<(), String> {
    if repo.contains("..") || file.contains("..") || repo.is_empty() || file.is_empty() {
        return Err("bad repo/file".into());
    }
    let dir = models::download_dir();
    std::thread::spawn(move || {
        let app2 = app.clone();
        let emit = move |p: models::DownloadProgress| {
            let _ = app2.emit("download-progress", p);
        };
        let _ = models::download_set(&repo, &file, &dir, emit);
    });
    Ok(())
}

#[tauri::command]
fn model_dirs() -> Vec<String> {
    models::model_dirs()
        .iter()
        .map(|d| d.display().to_string())
        .collect()
}

#[tauri::command]
fn load_engine_model(
    app: AppHandle,
    state: State<'_, std::sync::Arc<engine::EngineState>>,
    path: String,
    arch: String,
) -> Result<(), String> {
    let bin = engine_path(&app)
        .ok_or_else(|| "TensorHive engine not found (set TENSORHIVE_BIN)".to_string())?;
    engine::load(app, state.inner().clone(), bin, path, arch)
}

#[tauri::command]
fn unload_engine(
    app: AppHandle,
    state: State<'_, std::sync::Arc<engine::EngineState>>,
) -> Result<(), String> {
    state.stop(&app);
    Ok(())
}

#[tauri::command]
fn engine_status(
    state: State<'_, std::sync::Arc<engine::EngineState>>,
) -> engine::EngineStatus {
    state.current()
}

#[tauri::command]
fn export_log(app: AppHandle, text: String) -> Result<String, String> {
    let dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let path = dir.join(format!("onyxine-log-{}.txt", ts));
    std::fs::write(&path, text).map_err(|e| e.to_string())?;
    Ok(path.display().to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let result = tauri::Builder::default()
        .manage(JobState::default())
        .manage(std::sync::Arc::new(engine::EngineState::default()))
        .invoke_handler(tauri::generate_handler![start_job, stop_job, export_log, scan_models, hf_catalog, download_model, model_dirs, load_engine_model, unload_engine, engine_status])
        .build(tauri::generate_context!());
    match result {
        Ok(app) => app.run(|app_handle, event| {
            if let tauri::RunEvent::Exit = event {
                // Orphaned serve children hold their model in RAM and their
                // port — kill ours when the shell exits. Crashes still leak,
                // but free_port() scanning keeps later runs unaffected.
                let arc = app_handle
                    .state::<std::sync::Arc<engine::EngineState>>()
                    .inner()
                    .clone();
                arc.kill_child();
            }
        }),
        Err(e) => {
            eprintln!("onyxine-mobile: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> JobConfig {
        JobConfig {
            model: "/models/stories15M-q4_0.gguf".into(),
            action: "generate".into(),
            prompt: "Once upon a time".into(),
            max_tokens: 32,
            temp: 0.7,
            top_k: 40,
            top_p: 0.9,
            ctx: 256,
            cache_mb: 128,
            threads: 4,
            kv_int8: true,
            no_bos: true,
            speculative: false,
            prefetch: 1,
            device: "auto".into(),
        }
    }

    #[test]
    fn generate_args() {
        assert_eq!(
            build_args(&base()).join(" "),
            "generate --model /models/stories15M-q4_0.gguf --prompt Once upon a time --max-tokens 32 --temp 0.7 --top-k 40 --top-p 0.9 --ctx 256 --expert-cache-mb 128 --threads 4 --kv-int8 --no-bos --prefetch 1 --device auto"
        );
    }

    #[test]
    fn bench_and_info() {
        let mut cfg = base();
        cfg.action = "bench".into();
        cfg.kv_int8 = false;
        let a = build_args(&cfg).join(" ");
        assert!(a.starts_with("bench --model"));
        assert!(a.contains("--tokens 32"));
        assert!(!a.contains("--kv-int8"));

        cfg.action = "info".into();
        assert_eq!(build_args(&cfg).join(" "), "info --model /models/stories15M-q4_0.gguf");
    }
}
