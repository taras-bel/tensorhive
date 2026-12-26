// Thread-count scaling of the production rowdot pattern at 30GB footprint.
// The 8-core team historically measured 55 GB/s while 24-thread flat passes
// run at ~45 — if fewer threads win, the fix is free.
use rayon::prelude::*;
use std::time::Instant;

#[cfg(windows)]
fn main() {
    tensorhive::tier::enable_lock_memory_privilege();
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE,
    };
    let size = 8usize << 30;
    let lpmin = unsafe { windows_sys::Win32::System::Memory::GetLargePageMinimum() } as usize;
    let total = (size + lpmin - 1) / lpmin * lpmin;
    let p = unsafe {
        VirtualAlloc(std::ptr::null(), total, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE)
    };
    if p.is_null() { println!("alloc fail"); return; }
    unsafe {
        let mut q = p as *mut u8;
        for _ in 0..total / (1 << 20) { q.write_volatile(1u8); q = q.add(1 << 20); }
    }
    let cols = 6144usize;
    let rowb = 2016usize;
    let h = vec![0.01f32; cols];
    let q8h = tensorhive::quant::quantize_act_k256(&h);
    let rows = 16384usize;
    let mat_bytes = rows * rowb;
    let nmats = total / mat_bytes;
    let base = p as usize;
    let w = unsafe { std::slice::from_raw_parts(base as *const u8, total) };

    for &nt in &[24usize, 16, 12, 8, 24, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(nt).build().unwrap();
        let t0 = Instant::now();
        pool.install(|| {
            for mi in 0..6usize {
                let mstart = (mi % nmats) * mat_bytes;
                let wm = &w[mstart..mstart + mat_bytes];
                let nchunk = (rows + 127) / 128;
                (0..nchunk).into_par_iter().for_each(|c| {
                    let r0 = c * 128;
                    let r1 = (r0 + 128).min(rows);
                    let mut acc = 0f32;
                    for r in r0..r1 {
                        acc += tensorhive::quant::dot_q2k_q8k(&wm[r * rowb..(r + 1) * rowb], &q8h);
                    }
                    std::hint::black_box(acc);
                });
            }
        });
        let dt = t0.elapsed().as_secs_f64();
        let bytes = 6.0 * mat_bytes as f64;
        println!("{nt:2} threads: {:.1} GB/s ({:.2} ms/mat)", bytes / 1e9 / dt, dt * 1e3 / 6.0);
    }
    println!("threadprobe-done");
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
