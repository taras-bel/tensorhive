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

/// HTTP Range GET with a hard rule: the server MUST answer 206 Partial
/// Content. A 200 means the endpoint ignored the range and is about to
/// stream the entire multi-GB weight file — we drop the connection after
/// the first capped chunk instead.
fn range_get(url: &str, start: u64, end_incl: u64, cap: u64) -> Result<Vec<u8>> {
    let resp = agent()
        .get(url)
        .set("Range", &format!("bytes={start}-{end_incl}"))
        .call()
        .with_context(|| format!("range fetch {url}"))?;
    if resp.status() != 206 {
        bail!(
            "endpoint answered {} to a Range request — refusing to risk a full-file transfer",
            resp.status()
        );
    }
    let mut buf = Vec::new();
    resp.into_reader().take(cap + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > cap {
        bail!("range response exceeds {cap} byte cap");
    }
    Ok(buf)
}

/// Probe a safetensors shard header at the pinned revision using two small
/// range reads (8-byte length prefix, then the JSON header). Weight data is
/// never fetched.
pub fn probe_safetensors_head(
    repo: &str,
    revision: &str,
    name: &str,
) -> Result<crate::passport::StHead> {
    if offline() {
        bail!("network disabled (TENSORHIVE_OFFLINE)");
    }
    let url = format!("{HF_API}/{repo}/resolve/{revision}/{name}");
    let head = range_get(&url, 0, 7, 8)?;
    if head.len() < 8 {
        bail!("safetensors length prefix truncated");
    }
    let hlen = u64::from_le_bytes(head[..8].try_into().unwrap());
    // MoE shard headers run to a few hundred KB; 64 MiB is a generous cap
    // that still makes a hostile length field harmless.
    const ST_CAP: u64 = 64 * 1024 * 1024;
    if hlen > ST_CAP {
        bail!("safetensors header length {hlen} implausible");
    }
    let json = range_get(&url, 8, 8 + hlen - 1, hlen)?;
    crate::passport::parse_safetensors_header(&json)
}

/// Validate a safetensors kit at the pinned revision: full weight-map
/// coverage from the index json plus a one-shard range-probe spot check.
/// Returns check lines — empty means consistent.
pub fn validate_safetensors_kit(
    repo: &str,
    revision: &str,
    files: &[FileEntry],
) -> Vec<String> {
    let mut checks = Vec::new();
    let index = files.iter().find(|f| f.name.ends_with(".index.json"));
    let Some(index) = index else {
        return checks;
    };
    let body = match fetch_small_file(repo, revision, &index.name, META_CAP) {
        Ok(Some(b)) => b,
        Ok(None) => {
            checks.push(format!("{} listed but unreadable at pinned revision", index.name));
            return checks;
        }
        Err(e) => {
            checks.push(format!("{}: {e}", index.name));
            return checks;
        }
    };
    let parsed: Result<Value, _> = serde_json::from_str(&body);
    let wm = match parsed {
        Ok(v) => v["weight_map"].as_object().cloned(),
        Err(_) => None,
    };
    let Some(wm) = wm else {
        checks.push(format!("{}: no weight_map object — corrupt or stale index", index.name));
        return checks;
    };
    let map: std::collections::BTreeMap<String, String> = wm
        .iter()
        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
        .collect();
    checks.extend(crate::passport::validate_weight_map(&map, files));
    // Spot-check the first referenced shard: header must be readable and its
    // tensors must be a subset of what the index assigns to that shard.
    let mut shards: Vec<&String> = map.values().collect();
    shards.sort();
    shards.dedup();
    if let Some(first) = shards.first() {
        match probe_safetensors_head(repo, revision, first) {
            Ok(head) => {
                let assigned = map.iter().filter(|(_, s)| s.as_str() == first.as_str()).count();
                checks.push(format!(
                    "probe {first}: {} tensors in header, {} assigned by index, dtypes [{}]",
                    head.tensor_count,
                    assigned,
                    head.dtypes.join(",")
                ));
                if head.tensor_count != assigned {
                    checks.push(format!(
                        "probe {first}: header tensor count {} != index assignment {} — conversion artifact mismatch",
                        head.tensor_count, assigned
                    ));
                }
            }
            Err(e) => checks.push(format!("probe {first}: {e}")),
        }
    }
    checks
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
