//! Engine lifecycle management: spawns `tensorhive serve` as a child process,
//! watches its stdout/stderr, polls /health until the model is loaded, and
//! reports status transitions to the frontend as `engine-status` events.
//! The frontend then talks OpenAI-protocol HTTP directly to the child.

use serde::Serialize;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::{AppHandle, Emitter};

pub const SERVE_PORT_BASE: u16 = 8489;

/// First port in [8489, 8509] nobody is listening on. Orphaned serve children
/// of crashed app instances keep their port — scanning lets later instances
/// start cleanly regardless.
pub fn free_port() -> u16 {
    for p in SERVE_PORT_BASE..SERVE_PORT_BASE + 20 {
        if std::net::TcpListener::bind(("127.0.0.1", p)).is_ok() {
            return p;
        }
    }
    SERVE_PORT_BASE
}

#[derive(Clone, Serialize)]
pub struct EngineStatus {
    /// idle | loading | ready | error
    pub state: String,
    pub model: Option<String>,
    pub arch: Option<String>,
    pub port: u16,
    pub detail: String,
}

pub struct EngineState {
    child: Mutex<Option<Child>>,
    status: Mutex<EngineStatus>,
}

impl Default for EngineState {
    fn default() -> Self {
        Self {
            child: Mutex::new(None),
            status: Mutex::new(EngineStatus {
                state: "idle".into(),
                model: None,
                arch: None,
                port: SERVE_PORT_BASE,
                detail: String::new(),
            }),
        }
    }
}

impl EngineState {
    /// Kill the engine child without touching status — app-exit cleanup.
    pub fn kill_child(&self) {
        if let Ok(mut slot) = self.child.lock() {
            if let Some(mut c) = slot.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }

    pub fn current(&self) -> EngineStatus {
        self.status.lock().map(|s| s.clone()).unwrap_or(EngineStatus {
            state: "error".into(),
            model: None,
            arch: None,
            port: SERVE_PORT_BASE,
            detail: "state lock poisoned".into(),
        })
    }

    fn set(&self, app: &AppHandle, state: &str, detail: String) {
        if let Ok(mut s) = self.status.lock() {
            s.state = state.to_string();
            s.detail = detail;
            let _ = app.emit("engine-status", s.clone());
        }
    }

    fn set_model(&self, model: Option<String>, arch: Option<String>) {
        if let Ok(mut s) = self.status.lock() {
            s.model = model;
            s.arch = arch;
        }
    }

    pub fn stop(&self, app: &AppHandle) {
        if let Ok(mut slot) = self.child.lock() {
            if let Some(mut c) = slot.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
        self.set_model(None, None);
        self.set(app, "idle", String::new());
    }
}

/// Spawn the engine and drive the loading lifecycle in a background thread.
/// The binary path resolution mirrors the job-runner's logic.
pub fn load(
    app: AppHandle,
    state: std::sync::Arc<EngineState>,
    bin: std::path::PathBuf,
    model: String,
    arch: String,
) -> Result<(), String> {
    // Replace any running engine first.
    state.stop(&app);
    state.set_model(Some(model.clone()), Some(arch.clone()));
    let port = free_port();
    if let Ok(mut s) = state.status.lock() {
        s.port = port;
    }
    state.set(&app, "loading", "starting engine…".into());

    let mut child = Command::new(&bin)
        .args([
            "serve",
            "--model",
            &model,
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--ctx",
            "4096",
            // Templates render client-side; the server passes prompts through.
            "--chat-template",
            "plain",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start {}: {e}", bin.display()))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    if let Ok(mut slot) = state.child.lock() {
        *slot = Some(child);
    }

    // stderr ring — surfaces engine errors in the UI.
    let err_lines = std::sync::Arc::new(Mutex::new(Vec::<String>::new()));
    if let Some(err) = stderr {
        let ring = err_lines.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                if let Ok(mut r) = ring.lock() {
                    r.push(line);
                    if r.len() > 40 {
                        r.remove(0);
                    }
                }
            }
        });
    }
    if let Some(out) = stdout {
        // stdout carries progress; keep it drained so the pipe never stalls.
        std::thread::spawn(move || {
            for _ in BufReader::new(out).lines().map_while(Result::ok) {}
        });
    }

    // Lifecycle thread: health-poll until ready, detect early death.
    let state2 = state.clone();
    std::thread::spawn(move || {
        let agent = ureq::AgentBuilder::new()
            .timeout(std::time::Duration::from_millis(500))
            .build();
        let url = format!("http://127.0.0.1:{port}/health");
        let started = std::time::Instant::now();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(400));
            // Process died?
            let dead = {
                let mut slot = match state2.child.lock() {
                    Ok(s) => s,
                    Err(_) => return,
                };
                match slot.as_mut() {
                    Some(c) => match c.try_wait() {
                        Ok(Some(_)) => {
                            *slot = None;
                            true
                        }
                        _ => false,
                    },
                    None => return, // replaced or unloaded — stop watching
                }
            };
            if dead {
                let tail = err_lines
                    .lock()
                    .map(|r| r.join("\n"))
                    .unwrap_or_default();
                state2.set_model(None, None);
                state2.set(
                    &app,
                    "error",
                    if tail.is_empty() {
                        "engine exited during load".into()
                    } else {
                        tail
                    },
                );
                return;
            }
            // Healthy?
            if agent.get(&url).call().is_ok() {
                state2.set(&app, "ready", String::new());
                return;
            }
            let el = started.elapsed().as_secs();
            if el % 5 == 0 {
                state2.set(&app, "loading", format!("loading model… {el}s"));
            }
            if el > 600 {
                state2.set(&app, "error", "load timed out after 10 minutes".into());
                return;
            }
        }
    });
    Ok(())
}
