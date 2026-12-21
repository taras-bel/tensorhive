// autotune.rs — C04 first-run machine profiling: quick microbenchmarks whose
// results drive worker-count and io-depth defaults, cached per machine so
// steady-state startup cost is zero. The probe never writes test files: the
// disk measurement reads the model file itself (same device, same cache
// behavior).
//
// Precedence rule everywhere: explicit env override > tuned value > legacy
// hardcoded default. TENSORHIVE_TUNER_OFF=1 disables tuning entirely (legacy
// constants), TENSORHIVE_REPROBE=1 forces re-measurement.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineProfile {
    /// Schema version — bump when measurements change meaning.
    pub v: u32,
    /// Identity the cache is keyed on: host/os/arch/cores/ram/simd.
    pub machine_key: String,
    /// Sequential positioned-read speed of the model file's device, MB/s.
    pub disk_seq_mbps: u32,
    /// Scattered small-read speed of the same device, MB/s.
    pub disk_rand_mbps: u32,
    /// Pinned host-to-device copy speed, MB/s (0 when unmeasured/no GPU).
    pub h2d_mbps: u32,
    pub logical_cores: usize,
    pub ram_total_mb: u64,
    pub gpu: bool,
}

/// Derived configuration — the only thing the engine consumes.
#[derive(Debug, Clone, Copy)]
pub struct Tuned {
    pub upload_workers: usize,
    pub read_workers: usize,
    pub cpu_miss_workers: usize,
    pub disk_seq_mbps: u32,
    pub probed: bool,
}

/// Legacy constants the dev machine was tuned on — fallback when the probe
/// never ran or is disabled.
const LEGACY: Tuned = Tuned {
    upload_workers: 10,
    read_workers: 6,
    cpu_miss_workers: 8,
    disk_seq_mbps: 0,
    probed: false,
};

static mut TUNED: Option<Tuned> = None;
static TUNED_ONCE: std::sync::Once = std::sync::Once::new();

fn machine_key() -> String {
    let hw = crate::hwprobe::probe();
    let host = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "host".into());
    format!(
        "{}|{}|{}c|{}gb|{}|{}",
        host,
        hw.os,
        hw.logical_cores,
        hw.ram_total.unwrap_or(0) >> 30,
        hw.arch,
        hw.simd
    )
}

fn cache_path() -> Option<std::path::PathBuf> {
    #[cfg(windows)]
    let base = std::env::var("LOCALAPPDATA").ok().map(std::path::PathBuf::from);
    #[cfg(not(windows))]
    let base = std::env::var("XDG_CACHE_HOME")
        .ok()
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| std::path::PathBuf::from(h).join(".cache"))
        });
    let dir = base?.join("tensorhive");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join("hwprobe-v1.json"))
}

fn load_cache() -> Option<MachineProfile> {
    let p = cache_path()?;
    let txt = std::fs::read_to_string(p).ok()?;
    let prof: MachineProfile = serde_json::from_str(&txt).ok()?;
    if prof.v == 1 && prof.machine_key == machine_key() {
        Some(prof)
    } else {
        None
    }
}

fn save_cache(prof: &MachineProfile) {
    if let Some(p) = cache_path() {
        if let Ok(txt) = serde_json::to_string_pretty(prof) {
            let _ = std::fs::write(p, txt);
        }
    }
}

/// Reads of up to 4 spread 16MiB regions of the model file, one thread per
/// region. The point is the device characteristic, not the file — reading
/// the model itself avoids creating test files and measures the exact media
/// that will serve inference.
fn probe_disk(model_path: &str, seq: bool) -> u32 {
    let meta = match std::fs::metadata(model_path) {
        Ok(m) => m,
        Err(_) => return 0,
    };
    let flen = meta.len() as usize;
    let slice = 16usize << 20;
    let nthreads = 4usize;
    if flen < slice * 2 {
        return 0;
    }
    let path = std::sync::Arc::new(model_path.to_string());
    let t0 = std::time::Instant::now();
    let mut handles = Vec::new();
    for i in 0..nthreads {
        let path = path.clone();
        // Sequential: contiguous stretch per thread near the file start.
        // Scattered: strides across the whole file so head/queue effects
        // and media geometry (if any) show up.
        let maxoff = flen.saturating_sub(slice).max(1);
        let off = if seq {
            (i * slice).min(maxoff)
        } else {
            ((i * maxoff) / nthreads + maxoff / 8) % maxoff
        };
        handles.push(std::thread::spawn(move || -> usize {
            let mut f = match std::fs::File::open(&*path) {
                Ok(f) => f,
                Err(_) => return 0,
            };
            use std::io::{Read, Seek, SeekFrom};
            if f.seek(SeekFrom::Start(off as u64)).is_err() {
                return 0;
            }
            let mut buf = vec![0u8; 1 << 20];
            let mut got = 0usize;
            while got < slice {
                let want = (slice - got).min(buf.len());
                match f.read(&mut buf[..want]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => got += n,
                }
            }
            got
        }));
    }
    let total: usize = handles.into_iter().filter_map(|h| h.join().ok()).sum();
    let secs = t0.elapsed().as_secs_f64();
    if secs < 1e-6 || total == 0 {
        return 0;
    }
    (total as f64 / secs / (1u64 << 20) as f64) as u32
}

fn derive(prof: &MachineProfile) -> Tuned {
    let d = prof.disk_seq_mbps;
    // Upload workers feed pinned-staging DMA from disk reads. AGENTS.md:
    // 10 workers saturate a 9.7 GB/s NVMe on the 24-core dev machine; fewer
    // are needed when the media itself is slow — extra threads then only add
    // seek contention (positively harmful on rotating rust and slow SATA).
    let uw = if d == 0 {
        6 // unknown media: middle ground
    } else if d < 400 {
        3
    } else if d < 1200 {
        4
    } else if d < 3000 {
        6
    } else if d < 6000 {
        8
    } else {
        10
    };
    let rw = if d == 0 {
        4
    } else if d < 400 {
        2
    } else if d < 1200 {
        3
    } else if d < 3000 {
        4
    } else {
        6
    };
    // CPU-miss workers run quantized expert math on host cores; leave cores
    // for the decode critical path and the OS. Scale with what the machine
    // actually has rather than the dev box's 24.
    let cores = prof.logical_cores;
    let cw = if cores >= 20 {
        8
    } else if cores >= 12 {
        6
    } else if cores >= 8 {
        4
    } else {
        2
    };
    // Never let the io+compute thread footprint swamp small machines.
    let cap = cores.max(4);
    Tuned {
        upload_workers: uw.min(cap / 2).max(2),
        read_workers: rw.min(cap / 3).max(2),
        cpu_miss_workers: cw,
        disk_seq_mbps: d,
        probed: true,
    }
}

/// Run or load the profile, publish the tuned config. Idempotent; the second
/// and later calls are free. `model_path` is used for the disk measurement;
/// pass the primary shard.
pub fn init(model_path: &str) {
    TUNED_ONCE.call_once(|| {
        let tuned = if std::env::var_os("TENSORHIVE_TUNER_OFF").is_some() {
            LEGACY
        } else {
            let cached = if std::env::var_os("TENSORHIVE_REPROBE").is_some() {
                None
            } else {
                load_cache()
            };
            let prof = match cached {
                Some(p) => Some(p),
                None => {
                    let hw = crate::hwprobe::probe();
                    let t0 = std::time::Instant::now();
                    let disk_seq = probe_disk(model_path, true);
                    let disk_rand = probe_disk(model_path, false);
                    let p = MachineProfile {
                        v: 1,
                        machine_key: machine_key(),
                        disk_seq_mbps: disk_seq,
                        disk_rand_mbps: disk_rand,
                        h2d_mbps: 0,
                        logical_cores: hw.logical_cores,
                        ram_total_mb: hw.ram_total.unwrap_or(0) >> 20,
                        gpu: false,
                    };
                    eprintln!(
                        "[autotune] first-run probe: disk seq {} MB/s, scattered {} MB/s ({:.0} ms)",
                        disk_seq,
                        disk_rand,
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                    save_cache(&p);
                    Some(p)
                }
            };
            match prof {
                Some(p) => {
                    let t = derive(&p);
                    eprintln!(
                        "[autotune] workers: upload {} read {} cpu-miss {} (disk {} MB/s)",
                        t.upload_workers, t.read_workers, t.cpu_miss_workers, p.disk_seq_mbps
                    );
                    t
                }
                None => LEGACY,
            }
        };
        unsafe {
            TUNED = Some(tuned);
        }
    });
}

/// Effective tuned config; LEGACY when init never ran (tests, odd entry
/// points) so behavior never regresses below the pre-autotune baseline.
pub fn tuned() -> Tuned {
    unsafe {
        #[allow(static_mut_refs)]
        TUNED.unwrap_or(LEGACY)
    }
}

/// Env-first resolution helper: explicit user setting wins, tuned value
/// second, legacy constant last.
pub fn pick(env: &str, tuned_val: usize, legacy: usize) -> usize {
    if let Ok(v) = std::env::var(env) {
        if let Ok(n) = v.parse::<usize>() {
            return n;
        }
    }
    if tuned().probed {
        tuned_val
    } else {
        legacy
    }
}
