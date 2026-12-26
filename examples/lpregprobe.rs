
// Feasibility gate for multi-arena large pages:
// (1) does cudaHostRegister accept large-page memory?
// (2) DMA bandwidth large vs regular registered?
// (3) CPU streaming bandwidth confirm (28 vs 58)?
use std::time::Instant;
#[cfg(windows)]
fn main() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE,
    };
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) if c.device_ready() => c,
        _ => { println!("no cuda"); return; }
    };
    let sz = 2usize << 30;
    let dev = cu.alloc_raw(sz).expect("dev");
    let stream = cu.create_stream().unwrap();
    unsafe {
        tensorhive::tier::large_pages_available();
        let lpmin = windows_sys::Win32::System::Memory::GetLargePageMinimum() as usize;
        let lsz = sz / lpmin * lpmin;
        let lp = VirtualAlloc(std::ptr::null(), lsz, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
        if lp.is_null() { println!("large alloc failed - inconclusive"); return; }
        // touch all pages (large pages commit at alloc but first-touch anyway)
        for i in (0..lsz).step_by(1 << 20) { (lp as *mut u8).add(i).write_volatile(1u8); }
        // CPU streaming bandwidth: parallel read-reduce over the span
        let t0 = Instant::now();
        let nthreads = 24usize;
        let chunk = lsz / nthreads;
        let mut handles = Vec::new();
        for t in 0..nthreads {
            let base = lp as usize + t * chunk;
            handles.push(std::thread::spawn(move || {
                let mut acc = 0u64;
                let mut o = 0usize;
                while o + 8 <= chunk {
                    acc = acc.wrapping_add(((base + o) as *const u64).read_volatile());
                    o += 4096;
                }
                acc
            }));
        }
        let mut s = 0u64;
        for h in handles { s = s.wrapping_add(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        let _ = s;
        println!("large-page CPU stream: {:.1} GB/s (touched {:.1} GB)", lsz as f64 / 1e9 / dt / 16.0, lsz as f64 / 1e9);
        // ^ /16 approx: we touch one u64 per 4K page... not a real stream measure, just touch-rate.
        // Real measure: dense sweep
        let t0 = Instant::now();
        let mut handles = Vec::new();
        for t in 0..nthreads {
            let base = lp as usize + t * chunk;
            handles.push(std::thread::spawn(move || {
                let mut acc = 0u64;
                let mut o = 0usize;
                while o + 64 <= chunk {
                    acc = acc.wrapping_add(((base + o) as *const u64).read_volatile());
                    o += 64;
                }
                acc
            }));
        }
        let mut s = 0u64;
        for h in handles { s = s.wrapping_add(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        let _ = s;
        println!("large-page CPU dense stream: {:.1} GB/s", lsz as f64 / 1e9 / dt);
        // registration
        let rc = cu.host_register(lp, lsz);
        println!("hostRegister large-page rc={rc}");
        if rc == 0 {
            for round in 0..2 {
                let t0 = Instant::now();
                let mut o = 0usize;
                while o + (43 << 20) <= lsz {
                    cu.memcpy_async_htod(dev, (lp as *const std::ffi::c_void).add(o), 43 << 20, stream);
                    o += 43 << 20;
                }
                cu.sync_stream(stream);
                let dt = t0.elapsed().as_secs_f64();
                println!("large-page DMA round {round}: {:.1} GB/s", o as f64 / 1e9 / dt);
            }
        }
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
