// hwprobe.rs — one-time hardware inventory that drives every auto-configuration
// decision in the engine. The probe is OS-level only: it never initializes a
// GPU driver context (that stays in cuda.rs/opencl.rs), so it is cheap enough
// to run at every startup and safe to run on machines with no GPU at all.
//
// Design rule: every default that used to be a hardcoded constant tuned on the
// development machine (64 GB RAM / 24 GB VRAM) becomes a function of this
// inventory, with the env overrides unchanged for users who know better.

/// Static CPU/RAM inventory, probed once per process.
#[derive(Debug, Clone)]
pub struct HwProbe {
    pub logical_cores: usize,
    pub simd: &'static str,
    /// Total physical RAM in bytes, when the OS reports it.
    pub ram_total: Option<u64>,
    /// Currently available physical RAM in bytes.
    pub ram_free: Option<u64>,
    pub os: &'static str,
    pub arch: &'static str,
}

static mut PROBE_CACHE: Option<HwProbe> = None;
static PROBE_ONCE: std::sync::Once = std::sync::Once::new();

pub fn probe() -> &'static HwProbe {
    unsafe {
        PROBE_ONCE.call_once(|| {
            PROBE_CACHE = Some(probe_impl());
        });
        #[allow(static_mut_refs)]
        PROBE_CACHE.as_ref().unwrap()
    }
}

fn probe_impl() -> HwProbe {
    HwProbe {
        logical_cores: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        simd: simd_lanes(),
        ram_total: total_ram_bytes(),
        ram_free: free_ram_bytes(),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
    }
}

pub fn simd_lanes() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        return "neon";
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avxvnni") {
            return "avxvnni";
        }
        if std::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
        return "scalar";
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "scalar"
    }
}

/// Total physical RAM. Windows reports it exactly; on Linux sysinfo totalram
/// is the kernel-visible memory (slightly below DIMM capacity, still the right
/// number to budget against).
pub fn total_ram_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut st = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..unsafe { std::mem::zeroed() }
        };
        if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 {
            return Some(st.ullTotalPhys as u64);
        }
        return None;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let mut info: libc::sysinfo = unsafe { std::mem::zeroed() };
        if unsafe { libc::sysinfo(&mut info) } == 0 {
            return Some(info.totalram as u64 * info.mem_unit as u64);
        }
        return None;
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        // Darwin has no sysinfo; hw.memsize is the physical total.
        return darwin_sysctl_u64("hw.memsize");
    }
    #[cfg(not(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios"
    )))]
    {
        None
    }
}

/// Darwin sysctlbyname for u64-valued keys (macOS/iOS memory sizes).
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn darwin_sysctl_u64(name: &str) -> Option<u64> {
    let cname = std::ffi::CString::new(name).ok()?;
    let mut val: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            &mut val as *mut u64 as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { Some(val) } else { None }
}

/// Linux MemAvailable — what the kernel will actually hand out without
/// swapping, unlike sysinfo freeram which counts clean page cache as used.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn meminfo_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

/// Container memory budget still available (cgroup v2 then v1), or None when
/// unconstrained. A cgroup limit below host RAM means MemAvailable overstates
/// what this process may use — the roadmap's container-aware rule (A05).
#[cfg(any(target_os = "linux", target_os = "android"))]
fn cgroup_available_bytes() -> Option<u64> {
    let read_u64 = |p: &str| -> Option<u64> {
        let t = std::fs::read_to_string(p).ok()?;
        let t = t.trim();
        if t == "max" { return None; }
        t.parse().ok()
    };
    // v2: memory.max / memory.current
    if let (Some(max), Some(cur)) = (
        read_u64("/sys/fs/cgroup/memory.max"),
        read_u64("/sys/fs/cgroup/memory.current"),
    ) {
        return Some(max.saturating_sub(cur));
    }
    // v1: memory.limit_in_bytes / memory.usage_in_bytes — a limit at or above
    // the host total is the kernel's "unlimited" sentinel, not a real budget.
    if let (Some(max), Some(cur)) = (
        read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ) {
        if max < (1u64 << 60) {
            return Some(max.saturating_sub(cur));
        }
    }
    None
}

/// Currently free physical RAM (cheap enough to re-query at sizing time —
/// the probe struct caches the startup value, call this for a fresh one).
pub fn free_ram_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut st = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..unsafe { std::mem::zeroed() }
        };
        if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 {
            return Some(st.ullAvailPhys as u64);
        }
        return None;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // MemAvailable minus nothing is the honest host figure; a container
        // budget smaller than that wins when present (A05).
        let host = meminfo_available_bytes().or_else(|| {
            let mut info: libc::sysinfo = unsafe { std::mem::zeroed() };
            if unsafe { libc::sysinfo(&mut info) } == 0 {
                Some(info.freeram as u64 * info.mem_unit as u64)
            } else {
                None
            }
        });
        return match (host, cgroup_available_bytes()) {
            (Some(h), Some(c)) => Some(h.min(c)),
            (Some(h), None) => Some(h),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        // Darwin "free" memory is meaningless under unified memory pressure
        // and requires mach host_statistics; reporting None makes callers
        // fall back to their own conservative budgets instead of trusting
        // a wrong number.
        return None;
    }
    #[cfg(not(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios"
    )))]
    {
        None
    }
}

/// How many bytes the OS + user session need to keep free. Proportional with
/// an absolute floor: small machines cannot afford an 8 GB reservation, large
/// ones genuinely need more headroom than a flat constant (browser + IDE scale
/// with what the machine has, empirically).
pub fn os_reserve_bytes() -> u64 {
    let total = total_ram_bytes().unwrap_or(16u64 << 30);
    let proportional = total / 8; // 12.5%
    let floor = 3u64 << 30; // even a minimal Windows/Linux desktop needs ~3 GB
    let ceiling = 10u64 << 30; // reserve stops growing past 80 GB hosts
    proportional.clamp(floor, ceiling)
}

/// Default RAM budget for the expert tier when the user did not override it.
/// On the 64 GB development machine this reproduces the historical ~28 GiB
/// behavior; on a 16 GB laptop it yields a few GiB instead of saturating the
/// machine; on a 256 GB server it scales up automatically.
pub fn auto_ram_tier_bytes() -> u64 {
    let free = free_ram_bytes().unwrap_or(0);
    free.saturating_sub(os_reserve_bytes())
}

/// Human-readable one-line summary for startup logs.
pub fn summary_line() -> String {
    let p = probe();
    let total_gb = p.ram_total.map(|b| b as f64 / (1u64 << 30) as f64);
    let free_gb = p.ram_free.map(|b| b as f64 / (1u64 << 30) as f64);
    match (total_gb, free_gb) {
        (Some(t), Some(f)) => format!(
            "{} cores {} ram {:.0}/{:.0} GB free ({}/{})",
            p.logical_cores, p.simd, f, t, p.os, p.arch
        ),
        _ => format!(
            "{} cores {} ram unknown ({}/{})",
            p.logical_cores, p.simd, p.os, p.arch
        ),
    }
}
