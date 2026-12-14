// npu.rs — Intel NPU (AI Boost) / OpenVINO device support.
//
// The OpenVINO GenAI 2026.5 C++ DLL exports no stable C ABI, so the honest way
// to talk to an Intel NPU from Rust without shipping Intel headers is the
// supported Python runtime: `pip install openvino-genai`. We spawn it with a
// bundled script and stream its stdout, which keeps this binary dependency-free
// on machines without OpenVINO and still gives real NPU execution on ones that
// have it. `TensorHive` itself never pretends to have NPU kernels.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

const BRIDGE: &str = include_str!("npu_bridge.py");

fn python_candidates() -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("TENSORHIVE_PYTHON") {
        out.push((p, vec![]));
    }
    #[cfg(windows)]
    {
        out.push(("python".into(), vec![]));
        out.push(("py".into(), vec!["-3".into()]));
    }
    #[cfg(not(windows))]
    {
        out.push(("python3".into(), vec![]));
        out.push(("python".into(), vec![]));
    }
    out
}

fn bridge_script() -> Result<PathBuf> {
    let dir = std::env::temp_dir().join("tensorhive-npu");
    std::fs::create_dir_all(&dir).ok();
    let path = dir.join("npu_bridge.py");
    std::fs::write(&path, BRIDGE).context("writing NPU bridge script")?;
    Ok(path)
}

fn base_command() -> Result<(PathBuf, Vec<String>, PathBuf)> {
    let script = bridge_script()?;
    for (exe, prefix) in python_candidates() {
        let ok = Command::new(&exe)
            .args(&prefix)
            .args(["-c", "import openvino_genai"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok {
            return Ok((PathBuf::from(exe), prefix, script));
        }
    }
    bail!("python with openvino-genai not found (pip install openvino-genai, or set TENSORHIVE_PYTHON)")
}

/// Human-readable backend probe used by `tensorhive devices`.
pub fn probe() -> String {
    let script = match bridge_script() {
        Ok(s) => s,
        Err(e) => return format!("unavailable ({e})"),
    };
    for (exe, prefix) in python_candidates() {
        let out = Command::new(&exe)
            .args(&prefix)
            .arg("-c")
            .arg(
                "import openvino as ov; c=ov.Core(); print(','.join(c.available_devices))",
            )
            .output();
        if let Ok(o) = out {
            if o.status.success() {
                let devs = String::from_utf8_lossy(&o.stdout).trim().to_string();
                let has_npu = devs.split(',').any(|d| d.trim() == "NPU");
                let _ = script;
                return if has_npu {
                    format!("openvino ready (devices {devs})")
                } else {
                    format!("openvino present, no NPU device (devices {devs})")
                };
            }
        }
    }
    "unavailable (pip install openvino-genai)".to_string()
}

/// Run an OpenVINO model on CPU/GPU/NPU and stream generated text to stdout.
#[allow(clippy::too_many_arguments)]
pub fn generate(
    model_dir: &Path,
    prompt: &str,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    device: &str,
    max_prompt_len: usize,
    quiet: bool,
) -> Result<()> {
    let (py, prefix, script) = base_command()?;
    let prompt_file = std::env::temp_dir().join("tensorhive-npu").join("prompt.txt");
    std::fs::write(&prompt_file, prompt).context("writing prompt file")?;
    let mut cmd = Command::new(py);
    cmd.args(&prefix)
        .arg(script)
        .arg("--model")
        .arg(model_dir)
        .arg("--device")
        .arg(device)
        .arg("--prompt-file")
        .arg(&prompt_file)
        .arg("--max-tokens")
        .arg(max_tokens.to_string())
        .arg("--temp")
        .arg(format!("{temp}"))
        .arg("--top-p")
        .arg(format!("{top_p}"))
        .arg("--max-prompt-len")
        .arg(max_prompt_len.to_string());
    if quiet {
        cmd.arg("--quiet");
    }
    let status = cmd.status().context("running OpenVINO bridge")?;
    if !status.success() {
        bail!("OpenVINO bridge exited with {status}");
    }
    Ok(())
}
