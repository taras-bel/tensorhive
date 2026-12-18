// hub.rs — Hugging Face Hub metadata client (C09).
//
// Metadata ONLY: repo listing, revision pinning, small config.json probes.
// Weight files are never downloaded here. Range-probing of safetensors
// headers is C09-later work; this module deliberately stops at listing +
// config so that a hostile or broken endpoint can never start a multi-GB
// transfer — every GET body is size-capped.

use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::io::Read;

use crate::passport::FileEntry;

const HF_API: &str = "https://huggingface.co";
/// Hard cap for any metadata body we will read (config.json, api responses).
/// The api listing for the largest repos is well under 8 MiB.
const META_CAP: u64 = 8 * 1024 * 1024;

pub struct HubRepo {
    pub id: String,
    pub revision: String,
    pub files: Vec<FileEntry>,
    pub config_model_type: Option<String>,
    pub config_architectures: Vec<String>,
    pub gguf_arch: Option<String>,
    pub license: Option<String>,
    pub gated: bool,
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .user_agent("tensorhive-passport/0.1")
        .timeout(std::time::Duration::from_secs(25))
        .build()
}

fn read_capped(resp: ureq::Response) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    resp.into_reader()
        .take(META_CAP + 1)
        .read_to_end(&mut buf)?;
    if buf.len() as u64 > META_CAP {
        bail!("metadata response exceeds {} byte cap — refusing to read further", META_CAP);
    }
    Ok(buf)
}

pub fn offline() -> bool {
    std::env::var("TENSORHIVE_OFFLINE").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false)
}

/// Fetch repo listing with blob sizes. Network errors are propagated as
/// inspection blockers by callers, never retried into a download.
pub fn fetch_repo(repo: &str) -> Result<HubRepo> {
    if offline() {
        bail!("network disabled (TENSORHIVE_OFFLINE) — local inspection only");
    }
    if repo.contains("..") || repo.split('/').count() != 2 {
        bail!("invalid repo id {repo:?} — expected org/name");
    }
    let url = format!("{HF_API}/api/models/{repo}?blobs=true");
    let resp = agent().get(&url).call().with_context(|| format!("fetching {url}"))?;
    let body = read_capped(resp)?;
    let j: Value = serde_json::from_slice(&body).context("parsing hub api response")?;

    let revision = j["sha"].as_str().unwrap_or("").to_string();
    let mut files = Vec::new();
    if let Some(sibs) = j["siblings"].as_array() {
        for s in sibs {
            let name = match s["rfilename"].as_str() {
                Some(n) => n,
                None => continue,
            };
            let size = s["size"].as_u64().unwrap_or(0);
            let sha = s["lfs"]["oid"].as_str().map(|x| x.to_string());
            files.push(FileEntry { name: name.to_string(), size, sha256: sha });
        }
    }
    let config_model_type = j["config"]["model_type"].as_str().map(|s| s.to_string());
    let mut config_architectures = Vec::new();
    if let Some(arr) = j["config"]["architectures"].as_array() {
        for a in arr {
            if let Some(s) = a.as_str() {
                config_architectures.push(s.to_string());
            }
        }
    }
    let gguf_arch = j["gguf"]["architecture"].as_str().map(|s| s.to_string());
    let license = j["cardData"]["license"].as_str().map(|s| s.to_string());
    let gated = j["gated"].as_bool().unwrap_or(false);
    Ok(HubRepo {
        id: repo.to_string(),
        revision,
        files,
        config_model_type,
        config_architectures,
        gguf_arch,
        license,
        gated,
    })
}

/// Size-capped read of a small text file at the pinned revision.
/// Returns None when missing; errors on oversized responses.
pub fn fetch_small_file(repo: &str, revision: &str, name: &str, cap: u64) -> Result<Option<String>> {
    if offline() {
        bail!("network disabled (TENSORHIVE_OFFLINE)");
    }
    if cap > META_CAP {
        bail!("cap {cap} exceeds hard metadata cap");
    }
    let url = format!("{HF_API}/{repo}/raw/{revision}/{name}");
    let resp = match agent().get(&url).call() {
        Ok(r) => r,
        Err(ureq::Error::Status(404, _)) => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("fetching {url}")),
    };
    let mut buf = Vec::new();
    resp.into_reader().take(cap + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > cap {
        bail!("{name} exceeds {cap} byte cap at pinned revision");
    }
    Ok(Some(String::from_utf8_lossy(&buf).to_string()))
}
