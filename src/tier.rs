// tier.rs — expert hot-cache with SSD-backed cold weights and a routing
// predictor.
//
// The GGUF file is mmap'd, so untouched expert tensors live in the page cache
// or on disk. This cache keeps experts in their packed GGML form in RAM up to a
// budget, asks the OS to read ahead (madvise WILLNEED) before a miss, evicts by
// a combined recency/frequency score (CRF, as in llama.cpp's MoE cache) instead
// of plain LRU, and learns expert-to-expert transitions to prefetch what the
// router is likely to pick next (the idea Strata implements in its
// RoutePredictor).

use crate::model::Model;
use crate::quant;
use anyhow::Result;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

/// CRF half-life in tokens: an expert unused for this many tokens of its layer
/// loses half of its accumulated score.
const CRF_HALF_LIFE: f32 = 512.0;
/// How many LRU candidates are scanned when choosing a victim.
const VICTIM_SCAN: usize = 64;

/// Aligned, recycled expert-matrix storage.
///
/// Two hard requirements led here, both measured (examples/copybench.rs,
/// examples/hprobe.rs):
///
/// 1. Unbuffered overlapped reads — the only way to keep the NVMe queue deep
///    for the 1-2 experts a layer typically misses — demand 4 KiB-aligned
///    target addresses. A `Vec<u8>` cannot provide that, so the disk read
///    used to end in a memcpy. But the copy is not cosmetic: it triples the
///    memory traffic per streamed byte (DMA write + copy read + copy write ≈
///    45 GB/s of memory bandwidth at the disk's 15 GB/s, over what the team
///    of cores sustains) and it is entirely serial time in the IO pipeline.
///    Reading directly into the final storage is the only zero-waste shape.
/// 2. Fresh anonymous memory pays first-touch page faults of ~30 ms per
///    109 MB expert triple (copy speed 2.75 GB/s into fresh pages vs 12.5
///    GB/s into recycled) — dwarfing the 7 ms the disk read itself takes.
///    Freed matrices therefore return to a size-classed pool instead of the
///    OS; a size class is faulted in once per process lifetime.
///
/// Layout inside one allocation: the allocation base is 4096-aligned. The
/// disk reader writes chunk-aligned file ranges to the base onward, so a
/// matrix whose file offset is misaligned lands `skip` bytes into the
/// allocation; `skip` is recorded and the public slice starts there. Slop
/// of 8 KiB covers the maximum misalignment plus sector rounding.
pub struct AlignedBytes {
    base: *mut u8,
    skip: usize,
    len: usize,
    total: usize,
    /// Present when this is a carve-out of a shared [`Arena`]: the memory
    /// is owned by the arena and freed only when its last reference drops.
    arena: Option<std::sync::Arc<ArenaInner>>,
}

/// One contiguous backing allocation shared by many carved matrices.
/// Contiguity matters beyond convenience: streaming bandwidth on the
/// calibration host decays with the cycling working set's fragmentation
/// (28 vs 24 GB/s for separate vs contiguous 30 GB, bigfootprobe), and a
/// single large allocation is the only shape that can additionally use
/// large pages — the measured cure for the small-page bandwidth decay.
pub struct ArenaInner {
    base: *mut u8,
    pub(crate) total: usize,
}

impl ArenaInner {
    /// Base address of the contiguous allocation (for direct byte access by
    /// consumers that hold the arena alive, e.g. the qwen4exp cpu-miss arena).
    pub fn base_ptr(&self) -> usize {
        self.base as usize
    }
}

/// Convenience free-function form of [`ArenaInner::base_ptr`].
pub fn arena_base(ar: &std::sync::Arc<ArenaInner>) -> usize {
    ar.base_ptr()
}


/// Spans of every tier arena ever carved, recorded so the decode path can
/// test whether expert bytes are DMA-able straight out of the tier (each
/// arena is registered with CUDA once for copy-engine streaming). Multiple
/// spans arise because the large-page pool of an aged Windows host is
/// fragmented: one contiguous 30+ GB large allocation fails (err 1450) while
/// several smaller chunks succeed — measured 16 GB single-alloc ceiling vs
/// 23.6 GB cumulative in 4 GB chunks on the calibration host.
static ARENA_SPANS: std::sync::OnceLock<Mutex<Vec<(usize, usize)>>> = std::sync::OnceLock::new();

fn arena_spans_reg() -> &'static Mutex<Vec<(usize, usize)>> {
    ARENA_SPANS.get_or_init(|| Mutex::new(Vec::new()))
}

/// (base, total) of every tier arena allocated so far.
pub fn arena_spans() -> Vec<(usize, usize)> {
    arena_spans_reg().lock().map(|v| v.clone()).unwrap_or_default()
}

/// Is `[ptr, ptr+len)` inside one of the registered tier arenas?
pub fn arena_contains_range(ptr: usize, len: usize) -> bool {
    if let Ok(spans) = arena_spans_reg().lock() {
        spans.iter().any(|&(base, total)| ptr >= base && ptr + len <= base + total)
    } else {
        false
    }
}

/// Backwards-compatible first-span accessor.
pub fn arena_span() -> Option<(usize, usize)> {
    arena_spans_reg().lock().ok().and_then(|v| v.first().copied())
}

fn arena_span_record(base: usize, total: usize) {
    if let Ok(mut v) = arena_spans_reg().lock() {
        v.push((base, total));
    }
}

// SAFETY: the arena memory is plain bytes; carves hand out disjoint regions.
unsafe impl Send for ArenaInner {}
unsafe impl Sync for ArenaInner {}

impl Drop for ArenaInner {
    fn drop(&mut self) {
        ab_os_free(self.base, self.total);
    }
}

// SAFETY: the allocation is owned exclusively, never aliased mutably, and
// the memory is plain bytes.
unsafe impl Send for AlignedBytes {}
unsafe impl Sync for AlignedBytes {}

fn ab_pool() -> &'static Mutex<HashMap<usize, Vec<usize>>> {
    static POOL: std::sync::OnceLock<Mutex<HashMap<usize, Vec<usize>>>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

static AB_POOL_BYTES: AtomicU64 = AtomicU64::new(0);

fn ab_pool_cap() -> u64 {
    let mb: u64 = crate::envcfg::var("VEC_POOL_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    mb << 20
}

/// A granted SeLockMemoryPrivilege still arrives DISABLED in the process
/// token — enabling it is the caller's job (SQL Server does exactly this
/// at startup). Without this step every large allocation fails with
/// ERROR_PRIVILEGE_NOT_HELD even when the user did everything right.
#[cfg(windows)]
pub fn enable_lock_memory_privilege() {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, LUID};
    use windows_sys::Win32::Security::{
        AdjustTokenPrivileges, LookupPrivilegeValueW, SE_PRIVILEGE_ENABLED,
        TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES, TOKEN_QUERY,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
    unsafe {
        let mut token: HANDLE = std::ptr::null_mut();
        if OpenProcessToken(
            GetCurrentProcess(),
            TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
            &mut token,
        ) == 0
        {
            return;
        }
        let mut luid = LUID { LowPart: 0, HighPart: 0 };
        let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
        if LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut luid) != 0 {
            let mut tp = TOKEN_PRIVILEGES {
                PrivilegeCount: 1,
                Privileges: [windows_sys::Win32::Security::LUID_AND_ATTRIBUTES {
                    Luid: luid,
                    Attributes: SE_PRIVILEGE_ENABLED,
                }],
            };
            AdjustTokenPrivileges(token, 0, &mut tp, 0, std::ptr::null_mut(), std::ptr::null_mut());
        }
        CloseHandle(token);
    }
}

/// Probe: can this process allocate large pages right now? Decides the
/// default RAM-tier policy once at startup — holders of the privilege get
/// the deterministic tier, everyone else the mmap zero-copy path.
#[cfg(windows)]
pub fn large_pages_available() -> bool {
    use windows_sys::Win32::System::Memory::{
        GetLargePageMinimum, VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RELEASE,
        MEM_RESERVE, PAGE_READWRITE,
    };
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        if crate::envcfg::var("LARGE_PAGES").map(|v| v == "0").unwrap_or(false) {
            return false;
        }
        enable_lock_memory_privilege();
        unsafe {
            let sz = GetLargePageMinimum() as usize;
            if sz == 0 {
                return false;
            }
            let p = VirtualAlloc(
                std::ptr::null(),
                sz,
                MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                PAGE_READWRITE,
            );
            if p.is_null() {
                false
            } else {
                VirtualFree(p, 0, MEM_RELEASE);
                true
            }
        }
    })
}

#[cfg(not(windows))]
pub fn large_pages_available() -> bool {
    false
}

// ---- user-facing large-pages setup (Windows) --------------------------------
//
// The runtime probe above silently falls back when SeLockMemoryPrivilege is
// missing; the functions below implement the active path: report the precise
// state and perform the one-time elevated grant flow on request. The PowerShell
// grant script is embedded into the binary so installed end users do not need
// the repo checkout.

#[cfg(windows)]
const GRANT_SCRIPT: &str = include_str!("../tools/grant-large-pages.ps1");

/// Where onyxine keeps per-machine state files (the grant marker and the
/// extracted script). Not user configuration — safe to delete.
#[cfg(windows)]
pub fn state_dir() -> std::path::PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    // T7-09: resolves to <base>/onyxine, migrating <base>/tensorhive once
    crate::appdata::brand_state_dir(&base)
}

#[cfg(windows)]
fn grant_marker_path() -> std::path::PathBuf {
    state_dir().join("large-pages-granted.txt")
}

/// Coarse large-pages state for user-facing reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LargePagesStatus {
    /// Probe succeeded — large pages are usable right now.
    Active,
    /// Probe failed and no grant was ever launched from this machine.
    NotGranted,
    /// The elevated grant flow was launched earlier but the privilege is
    /// still absent from the token — the logon-time right only enters the
    /// token at the next sign-in, so a reboot/sign-out is the missing step
    /// (or the user cancelled the UAC prompt; `--force` re-runs the flow).
    GrantLaunchedRebootPending,
    /// Not a Windows host — this flow does not apply.
    Unsupported,
}

pub fn large_pages_status() -> LargePagesStatus {
    #[cfg(not(windows))]
    {
        return LargePagesStatus::Unsupported;
    }
    #[cfg(windows)]
    {
        if large_pages_available() {
            return LargePagesStatus::Active;
        }
        if grant_marker_path().exists() {
            return LargePagesStatus::GrantLaunchedRebootPending;
        }
        LargePagesStatus::NotGranted
    }
}

/// One-line stderr hint, printed at most once per process, when the probe
/// fails. This replaces the silent fallback: users should learn that a
/// one-time administrator action buys up to 2x memory bandwidth.
#[cfg(windows)]
pub fn hint_if_unavailable() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        if crate::envcfg::var("LARGE_PAGES").map(|v| v == "0").unwrap_or(false) {
            return;
        }
        match large_pages_status() {
            LargePagesStatus::Active | LargePagesStatus::Unsupported => {}
            LargePagesStatus::NotGranted => eprintln!(
                "[tier] large pages unavailable — run `onyxine setup-large-pages` once                  (asks for administrator rights) then reboot: up to 2x memory bandwidth"
            ),
            LargePagesStatus::GrantLaunchedRebootPending => eprintln!(
                "[tier] large pages grant already applied — reboot (or sign out/in) to activate"
            ),
        }
    });
}

#[cfg(not(windows))]
pub fn hint_if_unavailable() {}

/// Extract the embedded grant script, launch it elevated through the UAC
/// consent prompt, and record that the flow was started. Returns a
/// human-readable description of what happened and what the user must do
/// next. The elevation is asynchronous by design: ShellExecuteW returns once
/// the process is launched; the grant itself completes inside the elevated
/// PowerShell window.
#[cfg(windows)]
pub fn setup_large_pages_elevated() -> Result<String> {
    use windows_sys::Win32::UI::Shell::ShellExecuteW;
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    let dir = state_dir();
    std::fs::create_dir_all(&dir)?;
    let script_path = dir.join("grant-large-pages.ps1");
    let log_path = dir.join("grant-large-pages.log");
    // Wrap the embedded script: transcript for support diagnostics and a
    // final Read-Host so the elevated window stays open with the result.
    let wrapped = format!(
        "Start-Transcript -Path '{}' -Force | Out-Null
{}
Stop-Transcript | Out-Null
Write-Host ''
Write-Host 'Press Enter to close this window'
Read-Host | Out-Null
",
        log_path.display(),
        GRANT_SCRIPT
    );
    std::fs::write(&script_path, wrapped)?;

    let lp_file: Vec<u16> = "powershell.exe".encode_utf16().chain(std::iter::once(0u16)).collect();
    let verb: Vec<u16> = "runas".encode_utf16().chain(std::iter::once(0u16)).collect();
    let params = format!("-NoProfile -ExecutionPolicy Bypass -File \"{}\"", script_path.display());
    let lp_params: Vec<u16> = params.encode_utf16().chain(std::iter::once(0u16)).collect();
    let rc = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            verb.as_ptr(),
            lp_file.as_ptr(),
            lp_params.as_ptr(),
            std::ptr::null(),
            SW_SHOWNORMAL as i32,
        )
    };
    // ShellExecuteW returns a value > 32 on success; anything <= 32 is an
    // error code (notably 5 = access denied when the user cancels UAC).
    if (rc as usize) <= 32 {
        anyhow::bail!(
            "elevation launch failed (ShellExecuteW code {}) — the UAC prompt was              cancelled or powershell.exe is unavailable; no changes were made",
            rc as usize
        );
    }
    let stamp = format!(
        "elevation launched; script: {}; log: {}
",
        script_path.display(),
        log_path.display()
    );
    std::fs::write(grant_marker_path(), &stamp).ok();
    Ok(format!(
        "UAC prompt accepted — the elevated window is applying the 'Lock pages in memory'          right to your account. When it finishes: REBOOT (or sign out and back in), the          right only enters the token at logon. Verify afterwards with          `onyxine setup-large-pages --check`."
    ))
}

#[cfg(not(windows))]
pub fn setup_large_pages_elevated() -> Result<String> {
    anyhow::bail!("large-pages auto-setup is Windows-only; on Linux configure hugepages/vm.nr_hugepages instead")
}

impl AlignedBytes {
    /// Total allocation size for a matrix of `len` bytes.
    pub fn alloc_total(len: usize) -> usize {
        ((len + 4095) & !4095) + 8192
    }

    /// Acquire storage for `len` bytes whose file range starts at a
    /// `skip`-misaligned offset (0 for non-direct paths). Contents arbitrary.
    pub fn new(len: usize, skip: usize) -> AlignedBytes {
        let total = Self::alloc_total(len);
        let base = if total >= (1 << 20) {
            let mut reused = None;
            if let Ok(mut p) = ab_pool().lock() {
                if let Some(a) = p.get_mut(&total).and_then(|v| v.pop()) {
                    reused = Some(a);
                }
            }
            match reused {
                Some(a) => {
                    AB_POOL_BYTES.fetch_sub(total as u64, Ordering::Relaxed);
                    a as *mut u8
                }
                None => ab_os_alloc(total),
            }
        } else {
            ab_os_alloc(total)
        };
        debug_assert!(skip < 4096);
        debug_assert!(skip + len + 4096 <= total);
        AlignedBytes { base, skip, len, total, arena: None }
    }

    /// Allocate one contiguous arena of `total` bytes. Tries large pages
    /// first (2 MiB pages on Windows need SeLockMemoryPrivilege; when the
    /// right is granted, TLB/page-walk pressure of a 30 GB tier drops 512x
    /// and the memory is non-pageable by construction — it can never land
    /// in the pagefile). Falls back to regular pages silently.
    pub fn arena(total: usize) -> std::sync::Arc<ArenaInner> {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{
                VirtualAlloc, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE,
            };
            if crate::envcfg::var("LARGE_PAGES").map(|v| v != "0").unwrap_or(true) {
                enable_lock_memory_privilege();
                // MEM_LARGE_PAGES rejects sizes that are not exact multiples
                // of the large-page minimum with ERROR_INVALID_PARAMETER —
                // round the span up; the tail slop is commit-only virtual.
                let lpmin = unsafe { windows_sys::Win32::System::Memory::GetLargePageMinimum() } as usize;
                let total = if lpmin > 0 { (total + lpmin - 1) / lpmin * lpmin } else { total };
                let p = unsafe {
                    VirtualAlloc(
                        std::ptr::null(),
                        total,
                        MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                        PAGE_READWRITE,
                    )
                };
                if !p.is_null() {
                    eprintln!("[tier] arena allocated with large pages ({:.1} GB)", total as f64 / 1e9);
                    arena_span_record(p as usize, total);
                    return std::sync::Arc::new(ArenaInner { base: p as *mut u8, total });
                }
                let err = unsafe { windows_sys::Win32::Foundation::GetLastError() };
                eprintln!("[tier] large-page arena unavailable (err {err}), using regular pages");
            }
        }
        let base = ab_os_alloc(total);
        arena_span_record(base as usize, total);
        std::sync::Arc::new(ArenaInner { base, total })
    }

    /// Allocate the tier backing for `n_experts` experts of `stride` bytes
    /// each as MULTIPLE arenas: greedy large-page chunks first (sized in
    /// descending order so an aged, fragmented host contributes whatever
    /// its large-page pool can supply — measured 23.6 GB available in 4 GB
    /// chunks when a single 24 GB alloc already failed), then one exact
    /// regular-page arena for the remainder. Every large chunk holds an
    /// exact count of strides (the large-page alignment slop is under
    /// 2 MB per chunk), so bin-packing capacity is exact: every expert is
    /// guaranteed a slot, and experts never straddle arenas.
    pub fn arena_multi(n_experts: usize, stride: usize) -> Vec<std::sync::Arc<ArenaInner>> {
        let mut arenas: Vec<std::sync::Arc<ArenaInner>> = Vec::new();
        let mut fit = 0usize;
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{
                VirtualAlloc, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE,
            };
            let large_ok = crate::envcfg::var("LARGE_PAGES").map(|v| v != "0").unwrap_or(true)
                && large_pages_available();
            if large_ok && stride > 0 {
                enable_lock_memory_privilege();
                let lpmin = unsafe { windows_sys::Win32::System::Memory::GetLargePageMinimum() } as usize;
                let lpmin = lpmin.max(1);
                let mut large_bytes = 0usize;
                // Descending chunk targets: big chunks while the pool is
                // contiguous, small ones once fragmentation bites.
                for target in [8usize << 30, 4 << 30, 2 << 30, 1 << 30, 512 << 20, 256 << 20, 128 << 20, 64 << 20] {
                    while fit < n_experts {
                        let per = (target / stride).max(1);
                        let k = per.min(n_experts - fit);
                        // round up to the large-page minimum; the tail slop
                        // is commit-only virtual and under 2 MB.
                        let size = (k * stride + lpmin - 1) / lpmin * lpmin;
                        let p = unsafe {
                            VirtualAlloc(
                                std::ptr::null(),
                                size,
                                MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                                PAGE_READWRITE,
                            )
                        };
                        if p.is_null() {
                            break;
                        }
                        large_bytes += size;
                        fit += k;
                        arena_span_record(p as usize, size);
                        arenas.push(std::sync::Arc::new(ArenaInner { base: p as *mut u8, total: size }));
                    }
                    if fit >= n_experts {
                        break;
                    }
                }
                if large_bytes > 0 {
                    eprintln!(
                        "[tier] large-page arenas: {:.1} GB in {} chunks covering {}/{} experts{}",
                        large_bytes as f64 / 1e9,
                        arenas.len(),
                        fit,
                        n_experts,
                        if fit < n_experts { ", remainder regular pages" } else { "" },
                    );
                }
            }
        }
        if fit < n_experts {
            let bytes = (n_experts - fit) * stride;
            let base = ab_os_alloc(bytes);
            arena_span_record(base as usize, bytes);
            arenas.push(std::sync::Arc::new(ArenaInner { base, total: bytes }));
        }
        arenas
    }

    /// Carve storage for `len` bytes out of `arena` at byte offset `off`
    /// (must be 4096-aligned against the arena base). `skip` has the same
    /// meaning as in [`AlignedBytes::new`]: the allocation must have room
    /// for the io region layout, and the caller guarantees the carved
    /// extent fits inside the arena.
    pub fn carve(arena: &std::sync::Arc<ArenaInner>, off: usize, len: usize, skip: usize) -> AlignedBytes {
        let total = Self::alloc_total(len);
        debug_assert!(off + total <= arena.total);
        debug_assert_eq!((arena.base as usize + off) & 4095, 0);
        debug_assert!(skip < 4096);
        AlignedBytes {
            base: unsafe { arena.base.add(off) },
            skip,
            len,
            total,
            arena: Some(arena.clone()),
        }
    }

    /// Copying construction from existing bytes (mmap fallback paths).
    pub fn from_slice(data: &[u8]) -> AlignedBytes {
        let mut out = AlignedBytes::new(data.len(), 0);
        out.as_mut_slice().copy_from_slice(data);
        out
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.base.add(self.skip), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.base.add(self.skip), self.len) }
    }

    /// Aligned allocation base and total writable extent for the direct IO
    /// engine: chunk-aligned file content is written contiguously from the
    /// base, and the matrix itself sits `skip` bytes in.
    pub fn io_region(&self) -> (*mut u8, usize) {
        (self.base, self.total)
    }
}

impl std::ops::Deref for AlignedBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for AlignedBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Clone for AlignedBytes {
    fn clone(&self) -> Self {
        AlignedBytes::from_slice(self.as_slice())
    }
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        if self.arena.is_some() {
            // Carve-outs own nothing: dropping the Arc reference is the
            // whole teardown. The memory must never enter the size-class
            // pool — it belongs to the arena's contiguous span.
            return;
        }
        if self.total >= (1 << 20)
            && AB_POOL_BYTES.load(Ordering::Relaxed) + self.total as u64 <= ab_pool_cap()
        {
            if let Ok(mut p) = ab_pool().lock() {
                AB_POOL_BYTES.fetch_add(self.total as u64, Ordering::Relaxed);
                p.entry(self.total).or_default().push(self.base as usize);
                return;
            }
        }
        ab_os_free(self.base, self.total);
    }
}

/// OS-level large allocation with deterministic release. The Rust system
/// allocator on Windows (HeapAlloc) retains freed segments inside the
/// process — measured 2024-12-17: the onyxine process held 49.5 GB of
/// private commit for a ~35 GB live working set, because the transient
/// static-fill allocations never returned to the OS. VirtualAlloc/free
/// pairs return memory immediately and exactly, which on a host where the
/// model nearly fits RAM is the difference between the anonymous tier
/// staying resident and the pagefile taking it.
#[cfg(windows)]
fn ab_os_alloc(total: usize) -> *mut u8 {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
    let p = unsafe { VirtualAlloc(std::ptr::null(), total, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    if p.is_null() {
        panic!("aligned expert allocation of {total} bytes failed");
    }
    p as *mut u8
}

#[cfg(windows)]
fn ab_os_free(base: *mut u8, _total: usize) {
    use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
    unsafe { VirtualFree(base as *mut std::ffi::c_void, 0, MEM_RELEASE) };
}

#[cfg(unix)]
fn ab_os_alloc(total: usize) -> *mut u8 {
    let layout = std::alloc::Layout::from_size_align(total, 4096).expect("aligned layout");
    let p = unsafe { std::alloc::alloc(layout) };
    if p.is_null() {
        panic!("aligned expert allocation of {total} bytes failed");
    }
    p
}

#[cfg(unix)]
fn ab_os_free(base: *mut u8, total: usize) {
    let layout = std::alloc::Layout::from_size_align(total, 4096).expect("aligned layout");
    unsafe { std::alloc::dealloc(base, layout) };
}

/// Drain every pooled allocation back to the OS. Static mode has no
/// steady-state allocation churn — the pool is pure dead weight after
/// startup, and on a nearly-full host every pooled gigabyte is taken out
/// of the anonymous tier's residency. Called once after startup placement.
pub fn drain_pool() {
    if let Ok(mut p) = ab_pool().lock() {
        for (total, v) in p.iter_mut() {
            for a in v.drain(..) {
                ab_os_free(a as *mut u8, *total);
            }
        }
        p.clear();
    }
    AB_POOL_BYTES.store(0, Ordering::Relaxed);
}

/// One expert projection kept in its packed GGML form.
///
/// A Q4 expert is ~0.5 bytes/value; dequantizing it to f32 before caching made
/// the RAM tier 8x larger than the weights it holds, so the hot set was much
/// smaller than the budget suggested. The dot product dequantizes on the fly
/// (integer path where available).
pub struct QuantMatrix {
    pub dtype: u32,
    pub rows: usize,
    pub cols: usize,
    pub data: AlignedBytes,
}

impl QuantMatrix {
    /// y = M x, using the Q8 activation path when the type supports it.
    ///
    /// Errors are propagated: an inference engine must never return zeros for
    /// a corrupt or truncated weight slice.
    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>> {
        let bs = quant::block_size(self.dtype).unwrap_or(1).max(1);
        if x.len() != self.cols {
            anyhow::bail!(
                "expert matvec: expected {} inputs, got {}",
                self.cols,
                x.len()
            );
        }
        let rb = quant::nbytes(self.dtype, self.cols)?;
        if self.dtype == quant::GGML_TYPE_Q2_K && x.len() % 256 == 0 {
            let act = quant::quantize_act_k256(x);
            let out: Vec<f32> = (0..self.rows)
                .into_par_iter()
                .map(|r| quant::dot_q2k_q8k(&self.data[r * rb..(r + 1) * rb], &act))
                .collect();
            return Ok(out);
        }
        if self.dtype == quant::GGML_TYPE_Q3_K && x.len() % 256 == 0 {
            let act = quant::quantize_act_k256(x);
            let out: Vec<f32> = (0..self.rows)
                .into_par_iter()
                .map(|r| quant::dot_q3k_q8k(&self.data[r * rb..(r + 1) * rb], &act))
                .collect();
            return Ok(out);
        }
        let int_act = if quant::has_int_path(self.dtype) && x.len() % 32 == 0 {
            Some(quant::quantize_act(x))
        } else {
            None
        };
        let out: Result<Vec<f32>> = (0..self.rows)
            .into_par_iter()
            .map_init(
                || vec![0f32; bs],
                |buf, r| {
                    let row = &self.data[r * rb..(r + 1) * rb];
                    match &int_act {
                        Some(act) => quant::dot_q8(self.dtype, row, act),
                        None => quant::dot_buf(self.dtype, row, x, buf),
                    }
                },
            )
            .collect();
        out
    }
    /// y_t = M x_t for several activations at once. Each weight row is
    /// decoded once and dotted against every activation, so an expert shared
    /// by k tokens reads its bytes from RAM once instead of k times.
    pub fn matvec_multi(&self, xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let bs = quant::block_size(self.dtype).unwrap_or(1).max(1);
        for x in xs {
            if x.len() != self.cols {
                anyhow::bail!(
                    "expert matvec: expected {} inputs, got {}",
                    self.cols,
                    x.len()
                );
            }
        }
        let rb = quant::nbytes(self.dtype, self.cols)?;
        let int_acts: Vec<Option<quant::Q8Act>> = xs
            .iter()
            .map(|x| {
                if quant::has_int_path(self.dtype) && x.len() % 32 == 0 {
                    Some(quant::quantize_act(x))
                } else {
                    None
                }
            })
            .collect();
        let ntok = xs.len();
        let per_row: Result<Vec<Vec<f32>>> = (0..self.rows)
            .into_par_iter()
            .map(|r| {
                let row = &self.data[r * rb..(r + 1) * rb];
                let mut vals = Vec::with_capacity(ntok);
                let mut buf = vec![0f32; bs];
                for t in 0..ntok {
                    vals.push(match &int_acts[t] {
                        Some(act) => quant::dot_q8(self.dtype, row, act)?,
                        None => quant::dot_buf(self.dtype, row, xs[t], &mut buf)?,
                    });
                }
                Ok(vals)
            })
            .collect();
        let per_row = per_row?;
        // Transpose [row][token] -> [token][row].
        let mut out = vec![vec![0f32; self.rows]; ntok];
        for (r, vals) in per_row.iter().enumerate() {
            for t in 0..ntok {
                out[t][r] = vals[t];
            }
        }
        Ok(out)
    }
}

pub struct ExpertWeights {
    pub gate: QuantMatrix, // [expert_ff x n_embd]
    pub up: QuantMatrix,   // [expert_ff x n_embd]
    pub down: QuantMatrix, // [n_embd x expert_ff]
    pub bytes: usize,
}

/// Zero-copy expert matrix: a typed view straight into the GGUF mmap.
///
/// The copy-cache duplicated every hot expert in anonymous memory while the
/// same pages also sat in the OS page cache, halving the effective capacity
/// of a 64 GB host tier for an 82 GB model. The mapping is immutable for the
/// lifetime of the process and the engine never drops the model before its
/// experts, so the raw pointer is sound here; `model` inside
/// [`ExpertWeightsZc`] additionally pins the mapping in the type system.
pub struct QuantMatrixZc {
    pub dtype: u32,
    pub rows: usize,
    pub cols: usize,
    ptr: *const u8,
    pub len: usize,
}

// SAFETY: the pointer refers to an immutable memory mapping shared read-only.
unsafe impl Send for QuantMatrixZc {}
unsafe impl Sync for QuantMatrixZc {}

impl QuantMatrixZc {
    pub fn from_slice(dtype: u32, rows: usize, cols: usize, data: &[u8]) -> Self {
        Self { dtype, rows, cols, ptr: data.as_ptr(), len: data.len() }
    }
    /// Public read-only view of the mapped matrix bytes (for the flat
    /// expert compute, which indexes rows directly).
    pub fn data_slice(&self) -> &[u8] {
        self.data()
    }
    fn data(&self) -> &[u8] {
        // SAFETY: ptr/len come from a live immutable mmap slice (see type docs).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    /// y = M x — same math as [`QuantMatrix::matvec`], reading the mapping
    /// in place. Pages stream straight from the page cache/SSD into the
    /// compute kernel without an intermediate copy.
    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>> {
        let bs = quant::block_size(self.dtype).unwrap_or(1).max(1);
        if x.len() != self.cols {
            anyhow::bail!(
                "expert matvec: expected {} inputs, got {}",
                self.cols,
                x.len()
            );
        }
        let rb = quant::nbytes(self.dtype, self.cols)?;
        let data = self.data();
        if self.dtype == quant::GGML_TYPE_Q2_K && x.len() % 256 == 0 {
            let act = quant::quantize_act_k256(x);
            let out: Vec<f32> = (0..self.rows)
                .into_par_iter()
                .map(|r| quant::dot_q2k_q8k(&data[r * rb..(r + 1) * rb], &act))
                .collect();
            return Ok(out);
        }
        if self.dtype == quant::GGML_TYPE_Q3_K && x.len() % 256 == 0 {
            let act = quant::quantize_act_k256(x);
            let out: Vec<f32> = (0..self.rows)
                .into_par_iter()
                .map(|r| quant::dot_q3k_q8k(&data[r * rb..(r + 1) * rb], &act))
                .collect();
            return Ok(out);
        }
        let int_act = if quant::has_int_path(self.dtype) && x.len() % 32 == 0 {
            Some(quant::quantize_act(x))
        } else {
            None
        };
        let out: Result<Vec<f32>> = (0..self.rows)
            .into_par_iter()
            .map_init(
                || vec![0f32; bs],
                |buf, r| {
                    let row = &data[r * rb..(r + 1) * rb];
                    match &int_act {
                        Some(act) => quant::dot_q8(self.dtype, row, act),
                        None => quant::dot_buf(self.dtype, row, x, buf),
                    }
                },
            )
            .collect();
        out
    }

    /// Batched variant sharing the weight-stream across activations: rows are
    /// a few KB, so after the first activation's pass they are cache-resident
    /// and the remaining activations cost compute only - the RAM bandwidth of
    /// the expert bytes is spent once instead of k times.
    pub fn matvec_multi(&self, xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let bs = quant::block_size(self.dtype).unwrap_or(1).max(1);
        let rb = quant::nbytes(self.dtype, self.cols)?;
        let data = self.data();
        let int_acts: Vec<Option<quant::Q8Act>> = xs
            .iter()
            .map(|x| {
                if quant::has_int_path(self.dtype) && x.len() % 32 == 0 {
                    Some(quant::quantize_act(x))
                } else {
                    None
                }
            })
            .collect();
        let ntok = xs.len();
        let per_row: Result<Vec<Vec<f32>>> = (0..self.rows)
            .into_par_iter()
            .map(|r| {
                let row = &data[r * rb..(r + 1) * rb];
                let mut vals = Vec::with_capacity(ntok);
                let mut buf = vec![0f32; bs];
                for t in 0..ntok {
                    vals.push(match &int_acts[t] {
                        Some(act) => quant::dot_q8(self.dtype, row, act)?,
                        None => quant::dot_buf(self.dtype, row, xs[t], &mut buf)?,
                    });
                }
                Ok(vals)
            })
            .collect();
        let per_row = per_row?;
        let mut out = vec![vec![0f32; self.rows]; ntok];
        for (r, vals) in per_row.iter().enumerate() {
            for t in 0..ntok {
                out[t][r] = vals[t];
            }
        }
        Ok(out)
    }
}

/// Zero-copy expert triple backed directly by the GGUF mmap.
pub struct ExpertWeightsZc {
    pub gate: QuantMatrixZc,
    pub up: QuantMatrixZc,
    pub down: QuantMatrixZc,
    pub bytes: usize,
    /// Keeps the mapping alive as long as any compute uses these views.
    #[allow(dead_code)]
    model: Arc<Model>,
}

impl ExpertWeightsZc {
    pub fn load(model: &Arc<Model>, layer: usize, expert: usize) -> Result<Self> {
        let (gd, gc, gr, gb) =
            model.expert_matrix_raw(&format!("blk.{layer}.ffn_gate_exps.weight"), expert)?;
        let (ud, uc, ur, ub) =
            model.expert_matrix_raw(&format!("blk.{layer}.ffn_up_exps.weight"), expert)?;
        let (dd, dc, dr, db) =
            model.expert_matrix_raw(&format!("blk.{layer}.ffn_down_exps.weight"), expert)?;
        let bytes = gb.len() + ub.len() + db.len();
        let (gate, up, down) = unsafe {
            // SAFETY: extending the slice lifetimes to the struct is sound
            // because `model` is stored inside the struct and the mapping is
            // immutable; no slice can outlive the Arc that pins it.
            (
                QuantMatrixZc::from_slice(gd, gr, gc, std::mem::transmute::<&[u8], &'static [u8]>(gb)),
                QuantMatrixZc::from_slice(ud, ur, uc, std::mem::transmute::<&[u8], &'static [u8]>(ub)),
                QuantMatrixZc::from_slice(dd, dr, dc, std::mem::transmute::<&[u8], &'static [u8]>(db)),
            )
        };
        Ok(Self { gate, up, down, bytes, model: model.clone() })
    }
}


/// Expert bytes copied out of the mmap by the prefetch worker, ready to be
/// turned into `ExpertWeights` without touching the mapping again.
pub struct RawExpert {
    gate: (u32, usize, usize, AlignedBytes),
    up: (u32, usize, usize, AlignedBytes),
    down: (u32, usize, usize, AlignedBytes),
}

impl RawExpert {
    fn byte_len(&self) -> usize {
        self.gate.3.len() + self.up.3.len() + self.down.3.len()
    }

    fn into_weights(self) -> ExpertWeights {
        let gate = QuantMatrix {
            dtype: self.gate.0,
            rows: self.gate.1,
            cols: self.gate.2,
            data: self.gate.3,
        };
        let up = QuantMatrix {
            dtype: self.up.0,
            rows: self.up.1,
            cols: self.up.2,
            data: self.up.3,
        };
        let down = QuantMatrix {
            dtype: self.down.0,
            rows: self.down.1,
            cols: self.down.2,
            data: self.down.3,
        };
        let bytes = gate.data.len() + up.data.len() + down.data.len();
        ExpertWeights {
            gate,
            up,
            down,
            bytes,
        }
    }
}

/// Owned RAM copy of one expert's three matrices (used by the engine's
/// frequency-admission cache).
pub fn load_expert_copy(model: &Model, layer: usize, expert: usize) -> Result<ExpertWeights> {
    Ok(load_raw(model, layer, expert)?.into_weights())
}

/// Direct-read expert copy: bypasses the mmap fault path for cold reads.
pub fn load_expert_copy_direct(model: &Model, layer: usize, expert: usize) -> Result<ExpertWeights> {
    Ok(load_raw_direct(model, layer, expert)?.into_weights())
}

/// Direct-read expert copy carved out of a shared arena: `offs[mi]` is the
/// byte offset of matrix `mi`'s region inside the arena.
pub fn load_expert_copy_direct_arena(
    model: &Model,
    layer: usize,
    expert: usize,
    arena: &std::sync::Arc<ArenaInner>,
    offs: [usize; 3],
) -> Result<ExpertWeights> {
    let raw = load_raw_direct_with(model, layer, expert, &|mi, len, skip| {
        AlignedBytes::carve(arena, offs[mi], len, skip)
    })?;
    Ok(raw.into_weights())
}

fn load_raw(model: &Model, layer: usize, expert: usize) -> Result<RawExpert> {
    let (gd, gc, gr, gb) =
        model.expert_matrix_raw(&format!("blk.{layer}.ffn_gate_exps.weight"), expert)?;
    let (ud, uc, ur, ub) =
        model.expert_matrix_raw(&format!("blk.{layer}.ffn_up_exps.weight"), expert)?;
    let (dd, dc, dr, db) =
        model.expert_matrix_raw(&format!("blk.{layer}.ffn_down_exps.weight"), expert)?;
    Ok(RawExpert {
        gate: (gd, gr, gc, AlignedBytes::from_slice(gb)),
        up: (ud, ur, uc, AlignedBytes::from_slice(ub)),
        down: (dd, dr, dc, AlignedBytes::from_slice(db)),
    })
}

/// Overlapped-IO segment reader: streams several byte ranges of one file as a
/// single continuous deep-queue pipeline, copying each completed chunk out of
/// its aligned staging slot while the remaining requests are still in flight.
///
/// Measured on the time-aged model file (examples/overlapped_probe.rs): the
/// sync-per-thread pattern plateaus at ~8 GB/s because each thread carries
/// queue depth 1, while overlapped IO with depth 4-8 per stream sustains
/// 13.4 GB/s on the same NAND. Production misses arrive one or two experts
/// per layer, so thread-count scaling is unavailable — the depth has to come
/// from async requests, which is exactly what llama.cpp's direct-io loader
/// and the infernix/weaver streamers do. Returns false on any failure so the
/// caller can fall back to buffered reads.
///
/// `segs` is a list of (file_offset, len, dst_addr) triples; every byte of
/// every dst region is written before this returns true.
#[cfg(windows)]
fn overlapped_read_segments(path: &std::path::Path, segs: &[(u64, u64, usize, usize)]) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_IO_PENDING, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, ReadFile, FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_GENERIC_READ,
        FILE_SHARE_READ, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Threading::CreateEventW;

    const SECTOR: u64 = 4096;
    // 16 MiB requests at depth 3 measured the knee of the per-request cost
    // curve (examples/ovlbench.rs sweep): 10.8 GB/s vs 6.5 at 2 MiB depth 8;
    // kernel page-locking overhead dominates smaller requests.
    let chunk: u64 = crate::envcfg::var("IO_CHUNK_KB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(16384)
        << 10;
    let chunk = chunk.max(SECTOR) & !(SECTOR - 1);
    let depth: usize = crate::envcfg::var("IO_DEPTH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(3)
        .max(1)
        .min(64);

    // Flatten segments into a chunk work list. segs carry (start, len,
    // alloc_base, skip): file range [start, start+len) is sector-rounded out
    // to [astart, aend), and chunk content is written contiguously from
    // alloc_base — so the matrix itself lands skip bytes in, exactly where
    // AlignedBytes expects it. No staging, no copies: the DMA writes the
    // final resting memory directly (measured 15.6-18.5 GB/s single stream
    // in examples/hprobe.rs; the copy design capped at ~6).
    struct Job {
        seg: usize,
        coff: u64,
        clen: u64,
    }
    let mut jobs: Vec<Job> = Vec::new();
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(segs.len()); // (astart, aend) per segment
    for (si, &(start, len, _, _)) in segs.iter().enumerate() {
        if len == 0 {
            spans.push((start, start));
            continue;
        }
        let astart = start & !(SECTOR - 1);
        let aend = (start + len + SECTOR - 1) & !(SECTOR - 1);
        spans.push((astart, aend));
        let mut coff = astart;
        while coff < aend {
            let clen = chunk.min(aend - coff);
            jobs.push(Job { seg: si, coff, clen });
            coff += clen;
        }
    }
    if jobs.is_empty() {
        return true;
    }

    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let h = unsafe {
        CreateFileW(
            wide.as_ptr(),
            FILE_GENERIC_READ,
            FILE_SHARE_READ,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
            std::ptr::null_mut(),
        )
    };
    if h == INVALID_HANDLE_VALUE {
        return false;
    }
    struct HandleGuard(windows_sys::Win32::Foundation::HANDLE);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) };
        }
    }
    let _hg = HandleGuard(h);

    // Slots own their OVERLAPPED on the heap so the address is stable while
    // the kernel holds a pointer to it.
    // Per-operation events are NOT optional: with several requests in flight
    // on one handle and hEvent NULL, the waiter wakes on the file handle's
    // signal — which any completing operation sets — so GetOverlappedResult
    // can report a slot complete while its DMA is still writing. Measured
    // effect before this fix: intermittent tail corruption in the last
    // segment, exactly at chunk boundaries, only under memory reuse.
    struct Slot {
        ov: Box<OVERLAPPED>,
        ev: windows_sys::Win32::Foundation::HANDLE,
        job: usize,
        active: bool,
    }
    let mut slots: Vec<Slot> = Vec::with_capacity(depth);
    for _ in 0..depth {
        let ev = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if ev.is_null() {
            for s in &slots {
                unsafe { CloseHandle(s.ev) };
            }
            return false;
        }
        slots.push(Slot { ov: Box::new(unsafe { std::mem::zeroed() }), ev, job: 0, active: false });
    }
    struct EventGuards(Vec<Slot>);
    // events close when the slots vec drops at scope end
    impl Drop for Slot {
        fn drop(&mut self) {
            if !self.ev.is_null() {
                unsafe { CloseHandle(self.ev) };
            }
        }
    }

    let mut failed = false;
    let mut next_job = 0usize;
    let mut harvested = 0usize;

    // SAFETY for both helpers: destination memory is caller-owned aligned
    // storage that outlives this call, and chunk target regions are disjoint
    // within and across segments.
    unsafe fn issue(
        h: windows_sys::Win32::Foundation::HANDLE,
        slot: &mut Slot,
        jobs: &[Job],
        segs: &[(u64, u64, usize, usize)],
        spans: &[(u64, u64)],
        job_idx: usize,
    ) -> bool {
        let j = &jobs[job_idx];
        let (astart, _) = spans[j.seg];
        let (_, _, base, _) = segs[j.seg];
        *slot.ov = std::mem::zeroed();
        slot.ov.hEvent = slot.ev;
        slot.ov.Anonymous.Anonymous.Offset = (j.coff & 0xFFFF_FFFF) as u32;
        slot.ov.Anonymous.Anonymous.OffsetHigh = (j.coff >> 32) as u32;
        let dst = (base as *mut u8).add((j.coff - astart) as usize);
        // Aligned lengths come for free: both the file range and the chunk
        // size are sector multiples, so the tail chunk needs no rounding.
        let ok = ReadFile(h, dst, j.clen as u32, std::ptr::null_mut(), &mut *slot.ov);
        let err = GetLastError();
        if ok == 0 && err != ERROR_IO_PENDING {
            return false;
        }
        slot.job = job_idx;
        slot.active = true;
        true
    }

    // Prime the pipeline.
    for s in 0..depth.min(jobs.len()) {
        if !unsafe { issue(h, &mut slots[s], &jobs, segs, &spans, next_job) } {
            failed = true;
            break;
        }
        next_job += 1;
    }
    // Round-robin harvest: no copies, just completion bookkeeping — chunks
    // land in their final memory by DMA.
    while !failed && harvested < jobs.len() {
        let mut progressed = false;
        for s in 0..depth.min(jobs.len()) {
            if !slots[s].active {
                continue;
            }
            let mut done: u32 = 0;
            let r = unsafe { GetOverlappedResult(h, &*slots[s].ov, &mut done, 1) };
            if r == 0 {
                failed = true;
                break;
            }
            slots[s].active = false;
            harvested += 1;
            progressed = true;
            if next_job < jobs.len() {
                if !unsafe { issue(h, &mut slots[s], &jobs, segs, &spans, next_job) } {
                    failed = true;
                    break;
                }
                next_job += 1;
            }
        }
        if !progressed && !failed {
            failed = true;
        }
    }
    if failed {
        // Outstanding kernel writes must not land in recycled memory: drain
        // every live slot before returning.
        for s in 0..slots.len() {
            if slots[s].active {
                let mut done: u32 = 0;
                unsafe { GetOverlappedResult(h, &*slots[s].ov, &mut done, 1) };
                slots[s].active = false;
            }
        }
        return false;
    }
    true
}

/// Positioned-read variant: streams expert bytes with explicit large reads
/// instead of demand-paged mmap faults. Measured ~2x the mmap fault path on
/// cold data (13.1 vs 6.9 GB/s) because 32 MiB sequential reads keep the NVMe
/// queue full where 4 KiB page faults serialize. Falls back to the mmap copy
/// when the file cannot be opened.
fn load_raw_direct(model: &Model, layer: usize, expert: usize) -> Result<RawExpert> {
    load_raw_direct_with(model, layer, expert, &|_mi, len, skip| AlignedBytes::new(len, skip))
}

/// Byte lengths of the three projection matrices of one expert, in
/// gate/up/down order. Arena layout math needs them before any loading
/// starts; they are uniform across experts by GGUF construction.
pub fn expert_mat_byte_lens(model: &Model, layer: usize, expert: usize) -> Option<[usize; 3]> {
    let mut out = [0usize; 3];
    for (i, suffix) in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
        .iter()
        .enumerate()
    {
        let name = format!("blk.{layer}.{suffix}");
        let (_, _, _, db) = model.expert_matrix_raw(&name, expert).ok()?;
        out[i] = db.len();
    }
    Some(out)
}

/// `alloc` hands out storage for matrix `mi` (0=gate, 1=up, 2=down) of
/// `len` bytes whose file range is `skip`-misaligned. Lets the bulk-fill
/// carve one contiguous arena instead of hundreds of separate allocations.
fn load_raw_direct_with(
    model: &Model,
    layer: usize,
    expert: usize,
    alloc: &dyn Fn(usize, usize, usize) -> AlignedBytes,
) -> Result<RawExpert> {
    use std::io::{Read, Seek, SeekFrom};
    /// Aligned-owned buffer for unbuffered IO (4 KiB alignment required).
    struct AlignedBuf {
        ptr: *mut u8,
        len: usize,
        layout: std::alloc::Layout,
    }
    impl AlignedBuf {
        fn new(len: usize) -> Option<Self> {
            let layout = std::alloc::Layout::from_size_align(len.max(1), 4096).ok()?;
            let ptr = unsafe { std::alloc::alloc(layout) };
            if ptr.is_null() {
                return None;
            }
            Some(Self { ptr, len, layout })
        }
        fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
    impl Drop for AlignedBuf {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.ptr, self.layout) };
        }
    }
    unsafe impl Send for AlignedBuf {}

    #[cfg(windows)]
    #[allow(dead_code)]
    fn open_nobuf(path: &std::path::Path) -> Option<std::fs::File> {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{
            CreateFileW, FILE_FLAG_NO_BUFFERING, FILE_GENERIC_READ, FILE_SHARE_READ,
            OPEN_EXISTING,
        };
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let h = unsafe {
            CreateFileW(
                wide.as_ptr(),
                FILE_GENERIC_READ,
                FILE_SHARE_READ,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING,
                std::ptr::null_mut(),
            )
        };
        if h == windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE {
            return None;
        }
        use std::os::windows::io::FromRawHandle;
        Some(unsafe { std::fs::File::from_raw_handle(h as _) })
    }

    /// Unbuffered parallel read: rounds the range out to 4 KiB sectors, reads
    /// aligned chunks with several streams, copies the exact subrange out.
    #[cfg(windows)]
    #[allow(dead_code)]
    fn read_range_nobuf(path: &std::path::Path, start: u64, len: u64) -> Option<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};
        const CHUNK: u64 = 8 << 20;
        let astart = start & !4095u64;
        let aend = (start + len + 4095) & !4095u64;
        let alen = aend - astart;
        let mut buf = AlignedBuf::new(alen as usize)?;
        let baddr = buf.ptr as usize;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let nchunk = ((alen + CHUNK - 1) / CHUNK) as usize;
        let ok = std::sync::atomic::AtomicUsize::new(0);
        let nthreads = nchunk.min(6).max(1);
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| {
                    let mut f = match open_nobuf(path) {
                        Some(f) => f,
                        None => return,
                    };
                    loop {
                        let ci = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if ci >= nchunk {
                            break;
                        }
                        let off = astart + ci as u64 * CHUNK;
                        let clen = ((alen - ci as u64 * CHUNK).min(CHUNK)) as usize;
                        // unbuffered IO demands sector-multiple lengths too
                        let clen_al = (clen + 4095) & !4095;
                        if clen_al > alen as usize - ci * CHUNK as usize {
                            // tail chunk is already sector-rounded by construction
                        }
                        let clen = clen.min(alen as usize - ci * CHUNK as usize);
                        if f.seek(SeekFrom::Start(off)).is_err() {
                            return;
                        }
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((baddr as *mut u8).add(ci * CHUNK as usize), clen)
                        };
                        if f.read_exact(dst).is_err() {
                            return;
                        }
                        ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
        });
        if ok.load(std::sync::atomic::Ordering::Relaxed) != nchunk {
            return None;
        }
        let skip = (start - astart) as usize;
        Some(buf.as_slice()[skip..skip + len as usize].to_vec())
    }

    // Read one byte range with chunked parallel streams into caller storage:
    // several concurrent 8 MiB reads keep the NVMe queue deep where a single
    // stream plateaus. Writes exactly buf.len() bytes; false on any failure.
    fn read_range_parallel_into(path: &std::path::Path, start: u64, len: u64, buf: &mut [u8]) -> bool {
        debug_assert_eq!(buf.len(), len as usize);
        const CHUNK: u64 = 8 << 20;
        let nthreads = ((len + CHUNK - 1) / CHUNK).min(4).max(1) as usize;
        let baddr = buf.as_mut_ptr() as usize;
        let ok = std::sync::atomic::AtomicUsize::new(0);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let nchunk = ((len + CHUNK - 1) / CHUNK) as usize;
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| {
                    let mut f = match std::fs::File::open(path) {
                        Ok(f) => f,
                        Err(_) => return,
                    };
                    loop {
                        let ci = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if ci >= nchunk {
                            break;
                        }
                        let off = start + ci as u64 * CHUNK;
                        let clen = (len - ci as u64 * CHUNK).min(CHUNK) as usize;
                        if f.seek(SeekFrom::Start(off)).is_err() {
                            return;
                        }
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((baddr as *mut u8).add(ci * CHUNK as usize), clen)
                        };
                        if f.read_exact(dst).is_err() {
                            return;
                        }
                        ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
        });
        ok.load(std::sync::atomic::Ordering::Relaxed) == nchunk
    }
    // Gather the three projections' shapes and file ranges first, then read
    // them as one continuous overlapped pipeline: a layer presents only one
    // or two misses at a time, so per-range thread parallelism cannot keep
    // the NVMe queue deep — async depth inside a single stream is what scales
    // (sync-positioned reads: ~8 GB/s ceiling; overlapped depth 8: 13.4 GB/s
    // on the aged model file). ONYXINE_IO_MODE=sync forces the old path
    // for A/B measurement.
    struct Spec {
        dt: u32,
        rows: usize,
        cols: usize,
        blen: u64,
        range: Option<(std::path::PathBuf, u64, u64)>, // shard path, aligned-agnostic start, len
    }
    let mut specs: Vec<Spec> = Vec::with_capacity(3);
    let mut mmapslices = Vec::with_capacity(3);
    for name in [
        format!("blk.{layer}.ffn_gate_exps.weight"),
        format!("blk.{layer}.ffn_up_exps.weight"),
        format!("blk.{layer}.ffn_down_exps.weight"),
    ] {
        let (dt, dc, dr, db) = model.expert_matrix_raw(&name, expert)?;
        let range = (|| {
            let (off, len) = model.expert_byte_range(&name, expert).ok()?;
            let t = model.tensor(&name).ok()?;
            let (shard, start, rlen) = model.gguf.abs_range(t, off, len);
            if rlen == 0 || rlen != db.len() as u64 {
                return None;
            }
            let path = model.gguf.shard_path(shard)?;
            Some((path.to_path_buf(), start, rlen))
        })();
        specs.push(Spec { dt, rows: dr, cols: dc, blen: db.len() as u64, range });
        mmapslices.push(db);
    }

    let ovl_mode = crate::envcfg::var("IO_MODE")
        .map(|v| v != "sync")
        .unwrap_or(true);

    // Storage is allocated aligned with the exact skip of each file range,
    // so overlapped DMA writes land in the matrix's final resting place.
    #[cfg(windows)]
    {
        let mut mats: Vec<(u32, usize, usize, AlignedBytes)> = Vec::with_capacity(3);
        let mut ok = ovl_mode && specs.iter().all(|s| s.range.is_some());
        if ok {
            let mut stores: Vec<AlignedBytes> = Vec::with_capacity(3);
            for (mi, s) in specs.iter().enumerate() {
                let (_, start, len) = s.range.clone().unwrap();
                let skip = (start & 4095) as usize;
                stores.push(alloc(mi, len as usize, skip));
            }
            // Group segments by shard path (single-file models: one group).
            let mut by_path: Vec<(std::path::PathBuf, Vec<(u64, u64, usize, usize)>)> = Vec::new();
            for (si, s) in specs.iter().enumerate() {
                let (path, start, len) = s.range.clone().unwrap();
                let skip = (start & 4095) as usize;
                let (base, _) = stores[si].io_region();
                match by_path.iter_mut().find(|(p, _)| p == &path) {
                    Some((_, v)) => v.push((start, len, base as usize, skip)),
                    None => by_path.push((path, vec![(start, len, base as usize, skip)])),
                }
            }
            for (path, segs) in &by_path {
                if !overlapped_read_segments(path, segs) {
                    ok = false;
                    break;
                }
            }
            if ok {
                for (s, st) in specs.iter().zip(stores) {
                    mats.push((s.dt, s.rows, s.cols, st));
                }
                return finish_mats(mats);
            }
        }
    }

    // Fallback: buffered positioned reads (or the mmap copy when even the
    // file cannot be opened). Also the sync-mode A/B baseline.
    let mut mats: Vec<(u32, usize, usize, AlignedBytes)> = Vec::with_capacity(3);
    for (si, s) in specs.iter().enumerate() {
        let mut st = alloc(si, s.blen as usize, 0);
        let filled = s
            .range
            .as_ref()
            .map(|(path, start, len)| read_range_parallel_into(path, *start, *len, st.as_mut_slice()))
            .unwrap_or(false);
        if !filled {
            st.as_mut_slice().copy_from_slice(mmapslices[si]);
        }
        mats.push((s.dt, s.rows, s.cols, st));
    }
    return finish_mats(mats);

    fn finish_mats(mats: Vec<(u32, usize, usize, AlignedBytes)>) -> Result<RawExpert> {
        let mut it = mats.into_iter();
        let (gd, gr, gc, gb) = it.next().unwrap();
        let (ud, ur, uc, ub) = it.next().unwrap();
        let (dd, drr, dcc, db) = it.next().unwrap();
        Ok(RawExpert {
            gate: (gd, gr, gc, gb),
            up: (ud, ur, uc, ub),
            down: (dd, drr, dcc, db),
        })
    }
}



/// Background loader: one thread copies expert slices out of the mmap while the
/// current layer computes. This is the AirLLM prefetch pattern
/// (`executor.submit(load_layer, next)`) ported to Rust; `madvise` alone only
/// hints the OS and leaves the copy on the critical path.
struct PrefetchWorker {
    tx: mpsc::Sender<(usize, usize)>,
    ready: Arc<Mutex<HashMap<(usize, usize), RawExpert>>>,
    pending: Arc<Mutex<HashSet<(usize, usize)>>>,
    loaded: Arc<AtomicU64>,
    /// Bytes currently held in `ready`, tracked under the same mutex.
    ready_bytes: Arc<AtomicU64>,
}

impl PrefetchWorker {
    fn spawn(model: Arc<Model>, max_ready_bytes: usize) -> Self {
        let (tx, rx) = mpsc::channel::<(usize, usize)>();
        let ready: Arc<Mutex<HashMap<(usize, usize), RawExpert>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let pending: Arc<Mutex<HashSet<(usize, usize)>>> = Arc::new(Mutex::new(HashSet::new()));
        let loaded = Arc::new(AtomicU64::new(0));
        let ready_bytes = Arc::new(AtomicU64::new(0));
        let r2 = ready.clone();
        let p2 = pending.clone();
        let l2 = loaded.clone();
        let b2 = ready_bytes.clone();
        std::thread::Builder::new()
            .name("onyxine-expert-prefetch".into())
            .spawn(move || {
                while let Ok((layer, expert)) = rx.recv() {
                    let key = (layer, expert);
                    if let Ok(raw) = load_raw(&model, layer, expert) {
                        let raw_bytes = raw.byte_len();
                        let mut map = match r2.lock() {
                            Ok(m) => m,
                            Err(_) => break,
                        };
                        // Bound the speculative buffer by BYTES: an expert is
                        // 5..170 MiB depending on the model, so a fixed entry
                        // count (was 128) could hold tens of GiB of stale reads.
                        if let Some(old) = map.remove(&key) {
                            b2.fetch_sub(old.byte_len() as u64, Ordering::Relaxed);
                        }
                        // An expert larger than the whole ready budget is not
                        // cached speculatively; demand load will read it.
                        if raw_bytes <= max_ready_bytes {
                            while b2.load(Ordering::Relaxed) + raw_bytes as u64
                                > max_ready_bytes as u64
                                && !map.is_empty()
                            {
                                if let Some(k) = map.keys().next().copied() {
                                    if let Some(old) = map.remove(&k) {
                                        b2.fetch_sub(old.byte_len() as u64, Ordering::Relaxed);
                                    }
                                }
                            }
                            b2.fetch_add(raw_bytes as u64, Ordering::Relaxed);
                            map.insert(key, raw);
                            l2.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if let Ok(mut p) = p2.lock() {
                        p.remove(&key);
                    }
                }
            })
            .ok();
        Self {
            tx,
            ready,
            pending,
            loaded,
            ready_bytes,
        }
    }

    fn ready_bytes(&self) -> u64 {
        self.ready_bytes.load(Ordering::Relaxed)
    }

    fn submit(&self, layer: usize, expert: usize) {
        let key = (layer, expert);
        {
            let mut p = match self.pending.lock() {
                Ok(p) => p,
                Err(_) => return,
            };
            if !p.insert(key) {
                return; // already queued
            }
        }
        if self.tx.send(key).is_err() {
            if let Ok(mut p) = self.pending.lock() {
                p.remove(&key);
            }
        }
    }

    fn take(&self, layer: usize, expert: usize) -> Option<RawExpert> {
        let raw = self
            .ready
            .lock()
            .ok()
            .and_then(|mut m| m.remove(&(layer, expert)))?;
        self.ready_bytes
            .fetch_sub(raw.byte_len() as u64, Ordering::Relaxed);
        Some(raw)
    }

    fn loaded(&self) -> u64 {
        self.loaded.load(Ordering::Relaxed)
    }
}

/// Page-warming pool: touches one byte per 4K page of an expert's byte
/// ranges so the pages stream in from SSD with queue depth, without copying
/// anything out of the mapping. Several threads keep the RAID queue full —
/// a single sequential reader cannot saturate striped SSDs.
pub struct WarmPool {
    txs: Vec<mpsc::Sender<(u64, u64, usize)>>, // (shard-relative start, len, shard)
    next: std::sync::atomic::AtomicUsize,
    pub warmed_bytes: Arc<AtomicU64>,
}

impl WarmPool {
    pub fn spawn(model: Arc<Model>, threads: usize) -> Self {
        let mut txs = Vec::new();
        let warmed = Arc::new(AtomicU64::new(0));
        for _ in 0..threads.max(1) {
            let (tx, rx) = mpsc::channel::<(u64, u64, usize)>();
            let m2 = model.clone();
            let w2 = warmed.clone();
            std::thread::Builder::new()
                .name("onyxine-expert-warm".into())
                .spawn(move || {
                    // A bulk-copy scratch: memcpy through the mapping in 1 MiB
                    // chunks so the memory manager sees a dense sequential
                    // pattern and issues large clustered readaheads, instead of
                    // sparse one-touch-per-page faults that serialize on disk.
                    let mut scratch = vec![0u8; 1024 * 1024];
                    while let Ok((start, len, shard)) = rx.recv() {
                        let Some(map) = m2.gguf.map_slice(shard) else { continue; };
                        let beg = (start as usize).min(map.len());
                        let end = ((start + len) as usize).min(map.len());
                        if beg >= end { continue; }
                        let mut p = beg;
                        while p < end {
                            let n = (end - p).min(scratch.len());
                            // SAFETY: source range is inside the live mapping.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    map.as_ptr().add(p),
                                    scratch.as_mut_ptr(),
                                    n,
                                );
                            }
                            std::hint::black_box(scratch[0]);
                            p += n;
                        }
                        w2.fetch_add((end - beg) as u64, Ordering::Relaxed);
                    }
                })
                .ok();
            txs.push(tx);
        }
        Self { txs, next: std::sync::atomic::AtomicUsize::new(0), warmed_bytes: warmed }
    }

    /// Queue warming of `len` bytes starting at `start` in `shard`.
    pub fn warm(&self, shard: usize, start: u64, len: u64) {
        if self.txs.is_empty() { return; }
        let i = self.next.fetch_add(1, Ordering::Relaxed) % self.txs.len();
        let _ = self.txs[i].send((start, len, shard));
    }
}

#[derive(Default, Clone)]
pub struct TierStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Bytes for which the OS read-ahead hint was issued. This is not a
    /// measurement of physical disk reads - Windows/Linux do not expose that
    /// per process without ETW/eBPF counters.
    pub advised_bytes: u64,
    /// Predicted experts that the router then actually selected / did not.
    pub prefetch_useful: u64,
    pub prefetch_wasted: u64,
}

pub struct ExpertTier {
    budget: usize,
    /// Bytes promised to an in-flight batch: those experts are alive even if
    /// the LRU evicts them, so the cache must not plan to reuse that space.
    reserved: usize,
    used: usize,
    cache: HashMap<(usize, usize), Arc<ExpertWeights>>,
    order: VecDeque<(usize, usize)>,
    /// Combined recency/frequency score per expert, decayed with a half-life.
    crf: HashMap<(usize, usize), f32>,
    last_use: HashMap<(usize, usize), u64>,
    /// Tokens seen per layer, used as the decay clock.
    clock: Vec<u64>,
    /// Expert-to-expert transition counts learned online.
    transitions: HashMap<(usize, usize), HashMap<(usize, usize), u64>>,
    /// Experts of the previous observed layer event.
    prev: Vec<(usize, usize)>,
    /// Background expert loader (attached by the engine).
    worker: Option<PrefetchWorker>,
    pub stats: TierStats,
}

impl ExpertTier {
    pub fn new(budget_mb: usize) -> Self {
        Self {
            budget: budget_mb.saturating_mul(1024 * 1024),
            reserved: 0,
            used: 0,
            cache: HashMap::new(),
            order: VecDeque::new(),
            crf: HashMap::new(),
            last_use: HashMap::new(),
            clock: Vec::new(),
            transitions: HashMap::new(),
            prev: Vec::new(),
            worker: None,
            stats: TierStats::default(),
        }
    }

    /// Attach the model and start the background expert loader.
    ///
    /// Without it, prefetching is only an OS read-ahead hint; with it, the
    /// copy out of the mmap happens on another thread while the current layer
    /// computes.
    pub fn attach_model(&mut self, model: Arc<Model>) {
        if self.worker.is_none() {
            // Speculative ready copies are bounded separately from the CRF
            // hot cache; never let the prediction queue hold gigabytes.
            let max_ready = self.budget.clamp(64 << 20, 2 << 30);
            self.worker = Some(PrefetchWorker::spawn(model, max_ready));
        }
    }

    pub fn prefetch_ready_bytes(&self) -> u64 {
        self.worker.as_ref().map(|w| w.ready_bytes()).unwrap_or(0)
    }

    pub fn async_loaded(&self) -> u64 {
        self.worker.as_ref().map(|w| w.loaded()).unwrap_or(0)
    }

    pub fn cached_bytes(&self) -> usize {
        self.used
    }

    /// Announce that `n` experts of `bytes_each` will be alive at once. The
    /// cache shrinks its effective budget for the duration so the real peak
    /// stays within --expert-cache-mb.
    pub fn begin_batch(&mut self, n: usize, bytes_each: usize) {
        self.reserved = n.saturating_mul(bytes_each);
    }

    pub fn end_batch(&mut self) {
        self.reserved = 0;
    }

    fn effective_budget(&self) -> usize {
        self.budget.saturating_sub(self.reserved)
    }

    fn gate_name(layer: usize) -> String {
        format!("blk.{layer}.ffn_gate_exps.weight")
    }
    fn up_name(layer: usize) -> String {
        format!("blk.{layer}.ffn_up_exps.weight")
    }
    fn down_name(layer: usize) -> String {
        format!("blk.{layer}.ffn_down_exps.weight")
    }

    /// Decay factor of a score last touched at `last` in `layer`.
    fn decay(&self, layer: usize, last: u64) -> f32 {
        let now = self.clock.get(layer).copied().unwrap_or(0);
        let age = now.saturating_sub(last) as f32;
        0.5f32.powf(age / CRF_HALF_LIFE)
    }

    /// Bump the combined recency/frequency score of an expert.
    fn touch(&mut self, key: (usize, usize)) {
        let now = self.clock.get(key.0).copied().unwrap_or(0);
        let last = self.last_use.get(&key).copied().unwrap_or(now);
        let old = self.crf.get(&key).copied().unwrap_or(0.0);
        let score = old * self.decay(key.0, last) + 1.0;
        self.crf.insert(key, score);
        self.last_use.insert(key, now);
    }

    /// Evict the least valuable of the oldest [`VICTIM_SCAN`] entries.
    fn choose_victim(&self) -> Option<(usize, usize)> {
        let mut best: Option<((usize, usize), f32)> = None;
        for &k in self.order.iter().take(VICTIM_SCAN) {
            let last = self.last_use.get(&k).copied().unwrap_or(0);
            let score = self.crf.get(&k).copied().unwrap_or(0.0) * self.decay(k.0, last);
            if best.map(|(_, s)| score < s).unwrap_or(true) {
                best = Some((k, score));
            }
        }
        best.map(|(k, _)| k)
    }

    /// Ask the OS to read the selected experts ahead of use. Called once per
    /// MoE layer for all routed experts, so their SSD reads overlap with the
    /// compute of the first expert instead of serializing behind it.
    pub fn prefetch_experts(&mut self, model: &Model, layer: usize, experts: &[usize]) {
        for &expert in experts {
            if self.cache.contains_key(&(layer, expert)) {
                continue;
            }
            // Ask the OS first (cheap), then hand the copy to the worker so it
            // overlaps with the compute of the current layer.
            for name in [Self::gate_name(layer), Self::up_name(layer), Self::down_name(layer)] {
                if let (Ok((off, len)), Ok(t)) = (model.expert_byte_range(&name, expert), model.tensor(&name)) {
                    model.gguf.advise_range(t, off, len);
                    self.stats.advised_bytes += len;
                }
            }
            if let Some(w) = &self.worker {
                w.submit(layer, expert);
            }
        }
    }

    /// Learn from a routing decision and advance the layer clock.
    pub fn observe(&mut self, layer: usize, experts: &[usize]) {
        if self.clock.len() <= layer {
            self.clock.resize(layer + 1, 0);
        }
        for &(pl, pe) in &self.prev {
            let dst = self.transitions.entry((pl, pe)).or_default();
            for &e in experts {
                *dst.entry((layer, e)).or_default() += 1;
            }
        }
        self.prev = experts.iter().map(|&e| (layer, e)).collect();
        self.clock[layer] += 1;
    }

    /// Most likely experts of `layer` given the previous routing decision.
    pub fn predict(&self, layer: usize, limit: usize, min_conf: f32) -> Vec<usize> {
        let mut agg: HashMap<usize, u64> = HashMap::new();
        for src in &self.prev {
            if let Some(dst) = self.transitions.get(src) {
                for (&(dl, de), &c) in dst {
                    if dl == layer {
                        *agg.entry(de).or_default() += c;
                    }
                }
            }
        }
        let max = agg.values().copied().max().unwrap_or(0) as f32;
        if max <= 0.0 {
            return Vec::new();
        }
        let mut v: Vec<(usize, f32)> = agg
            .into_iter()
            .map(|(e, c)| (e, c as f32 / max))
            .filter(|(_, c)| *c >= min_conf)
            .collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        v.truncate(limit);
        v.into_iter().map(|(e, _)| e).collect()
    }

    /// Record whether the predicted experts were actually routed.
    pub fn note_prefetch_result(&mut self, predicted: &[usize], selected: &[usize]) {
        for p in predicted {
            if selected.contains(p) {
                self.stats.prefetch_useful += 1;
            } else {
                self.stats.prefetch_wasted += 1;
            }
        }
    }

    pub fn get_or_load(&mut self, model: &Model, layer: usize, expert: usize) -> Result<Arc<ExpertWeights>> {
        if self.cache.contains_key(&(layer, expert)) {
            let w = self.cache.get(&(layer, expert)).cloned();
            self.stats.hits += 1;
            self.touch((layer, expert));
            if let Some(pos) = self.order.iter().position(|k| *k == (layer, expert)) {
                self.order.remove(pos);
            }
            self.order.push_back((layer, expert));
            if let Some(w) = w {
                return Ok(w);
            }
        }
        self.stats.misses += 1;
        let gate_t = Self::gate_name(layer);
        let up_t = Self::up_name(layer);
        let down_t = Self::down_name(layer);
        // A background load may already hold the packed bytes; consume it
        // instead of copying out of the mmap on this thread.
        let preloaded = self.worker.as_ref().and_then(|w| w.take(layer, expert));
        let w = match preloaded {
            Some(raw) => {
                self.stats.prefetch_useful += 1;
                Arc::new(raw.into_weights())
            }
            None => {
                // Read-ahead from SSD/page cache before copying.
                for name in [&gate_t, &up_t, &down_t] {
                    if let Ok((off, len)) = model.expert_byte_range(name, expert) {
                        model.gguf.advise_range(model.tensor(name)?, off, len);
                        self.stats.advised_bytes += len;
                    }
                }
                Arc::new(load_raw(model, layer, expert)?.into_weights())
            }
        };
        if self.budget == 0 || w.bytes > self.effective_budget() {
            return Ok(w);
        }
        while self.used + w.bytes > self.effective_budget() {
            match self.choose_victim() {
                Some(k) => {
                    self.order.retain(|x| *x != k);
                    if let Some(old) = self.cache.remove(&k) {
                        self.used = self.used.saturating_sub(old.bytes);
                        self.stats.evictions += 1;
                    }
                }
                None => break,
            }
        }
        self.cache.insert((layer, expert), w.clone());
        self.order.push_back((layer, expert));
        self.used += w.bytes;
        self.touch((layer, expert));
        Ok(w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictor_learns_layer_transitions() {
        let mut t = ExpertTier::new(0);
        for _ in 0..3 {
            t.observe(0, &[1, 2]);
            t.observe(1, &[5, 6]);
        }
        t.observe(0, &[1, 2]);
        let p = t.predict(1, 4, 0.5);
        assert!(p.contains(&5) && p.contains(&6), "predictions: {p:?}");
    }

    #[test]
    fn crf_evicts_recent_but_rare_over_old_but_frequent() {
        let mut t = ExpertTier::new(1024);
        t.clock = vec![0; 2];
        t.touch((0, 1)); // hot expert used many times
        for _ in 0..10 {
            t.clock[0] += 1;
            t.touch((0, 1));
        }
        t.touch((0, 2)); // cold expert, used once but more recently
        t.order = vec![(0, 2), (0, 1)].into();
        assert_eq!(t.choose_victim(), Some((0, 2)));
    }

    #[test]
    fn prefetch_stats_count_useful_and_wasted() {
        let mut t = ExpertTier::new(0);
        t.note_prefetch_result(&[1, 2, 3], &[2, 3, 9]);
        assert_eq!(t.stats.prefetch_useful, 2);
        assert_eq!(t.stats.prefetch_wasted, 1);
    }

    #[test]
    fn zc_matvec_q2k_matches_copy_path() {
        // Q2_K experts are the target for RAM-resident MoE: the zero-copy
        // matvec must agree with the copy-backed one byte for byte.
        use crate::quant;
        let cols = 512usize;
        let rows = 64usize;
        let rb = quant::nbytes(quant::GGML_TYPE_Q2_K, cols).unwrap();
        let mut data = vec![0u8; rb * rows];
        let mut seed = 7u32;
        for b in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = seed as u8;
        }
        // Finite scales: d/dmin live at bytes 80..84 of each 84-byte block.
        let one = half::f16::from_f32(0.02).to_le_bytes();
        for blk in data.chunks_mut(84) {
            blk[80..82].copy_from_slice(&one);
            blk[82..84].copy_from_slice(&one);
        }
        let zc = QuantMatrixZc::from_slice(quant::GGML_TYPE_Q2_K, rows, cols, &data);
        let cp = QuantMatrix { dtype: quant::GGML_TYPE_Q2_K, rows, cols, data: AlignedBytes::from_slice(&data) };
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.013).sin()).collect();
        let zr = zc.matvec(&x).unwrap();
        let cr = cp.matvec(&x).unwrap();
        for i in 0..rows {
            let d = (zr[i] - cr[i]).abs();
            assert!(d <= cr[i].abs().max(1.0) * 1e-3 + 1e-4, "row {i}: zc {} vs copy {}", zr[i], cr[i]);
        }
    }
}
