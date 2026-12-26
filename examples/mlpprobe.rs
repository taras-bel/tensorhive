// Why does the rowdot expert-compute pattern only reach ~45 GB/s at 30GB
// footprint while linear streaming hits 91? Two hypotheses:
//  A. rayon work-stealing / chunk interleaving destroys DRAM locality
//     -> test static contiguous slab partitioning per thread
//  B. serial dependency chains in the dot kernel limit memory-level
//     parallelism per thread -> test 2-row interleaved dots
use rayon::prelude::*;
use std::time::Instant;

#[cfg(windows)]
fn main() {
    tensorhive::tier::enable_lock_memory_privilege();
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE,
    };
    let gb: usize = std::env::var("MLP_GB").ok().and_then(|s| s.parse().ok()).unwrap_or(28);
    let size = gb << 30;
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
    println!("arena {:.1}GB ready", total as f64 / 1e9);

    // emulate q2k rows: row = 2016 bytes for cols 6144; weight region = rows*2016 contiguous
    let rowb = 2016usize;
    let cols = 6144usize;
    // activation: quantize anything deterministic
    let h = vec![0.01f32; cols];
    let q8h = tensorhive::quant::quantize_act_k256(&h);

    // work unit: one "expert" gate matrix = 16384 rows x 2016 bytes = 33MB
    let rows = 16384usize;
    let mat_bytes = rows * rowb;
    let nmats = (total / mat_bytes).min(64);
    let base = p as usize;
    println!("cycling {nmats} matrices of {}KB rows", rowb);

    let pass = |label: &str, mode: u8| {
        let t0 = Instant::now();
        let mut total_rows = 0usize;
        for mi in 0..8usize {
            let mstart = base + (mi % nmats) * mat_bytes;
            let w = unsafe { std::slice::from_raw_parts(mstart as *const u8, mat_bytes) };
            match mode {
                // production pattern: rayon over 128-row chunks
                0 => {
                    let nchunk = (rows + 127) / 128;
                    (0..nchunk).into_par_iter().for_each(|c| {
                        let r0 = c * 128;
                        let r1 = (r0 + 128).min(rows);
                        let mut acc = 0f32;
                        for r in r0..r1 {
                            let row = &w[r * rowb..(r + 1) * rowb];
                            acc += tensorhive::quant::dot_q2k_q8k(row, &q8h);
                        }
                        std::hint::black_box(acc);
                    });
                }
                // static slabs: 24 threads, each a contiguous row range
                1 => {
                    let nt = 24usize;
                    (0..nt).into_par_iter().for_each(|t| {
                        let r0 = t * rows / nt;
                        let r1 = (t + 1) * rows / nt;
                        let mut acc = 0f32;
                        for r in r0..r1 {
                            let row = &w[r * rowb..(r + 1) * rowb];
                            acc += tensorhive::quant::dot_q2k_q8k(row, &q8h);
                        }
                        std::hint::black_box(acc);
                    });
                }
                // 4-row interleave: fused rows4 kernel, rayon chunks of 128 rows
                2 => {
                    let nchunk = (rows + 127) / 128;
                    (0..nchunk).into_par_iter().for_each(|c| {
                        let r0 = c * 128;
                        let r1 = (r0 + 128).min(rows);
                        let mut acc = 0f32;
                        let mut r = r0;
                        while r + 3 < r1 {
                            let out = tensorhive::quant::dot_q2k_q8k_rows4([
                                &w[r * rowb..(r + 1) * rowb],
                                &w[(r + 1) * rowb..(r + 2) * rowb],
                                &w[(r + 2) * rowb..(r + 3) * rowb],
                                &w[(r + 3) * rowb..(r + 4) * rowb],
                            ], &q8h);
                            acc += out[0] + out[1] + out[2] + out[3];
                            r += 4;
                        }
                        std::hint::black_box(acc);
                    });
                }
                // 4-row interleave + static slabs
                3 => {
                    let nt = 24usize;
                    (0..nt).into_par_iter().for_each(|t| {
                        let r0 = t * rows / nt;
                        let r1 = (t + 1) * rows / nt;
                        let mut acc = 0f32;
                        let mut r = r0;
                        while r + 3 < r1 {
                            let out = tensorhive::quant::dot_q2k_q8k_rows4([
                                &w[r * rowb..(r + 1) * rowb],
                                &w[(r + 1) * rowb..(r + 2) * rowb],
                                &w[(r + 2) * rowb..(r + 3) * rowb],
                                &w[(r + 3) * rowb..(r + 4) * rowb],
                            ], &q8h);
                            acc += out[0] + out[1] + out[2] + out[3];
                            r += 4;
                        }
                        std::hint::black_box(acc);
                    });
                }
                _ => {}
            }
            total_rows += rows;
        }
        let dt = t0.elapsed().as_secs_f64();
        let bytes = total_rows * rowb;
        println!("{label}: {:.1} GB/s ({} ms/mat)", bytes as f64 / 1e9 / dt, dt * 1e3 / 8.0);
    };

    // check whether x2 kernel exists; if not this probe won't compile - guard by cfg
    pass("A. production 128-row chunks", 0);
    pass("B. static contiguous slabs  ", 1);
    pass("C. rows4 + 128-row chunks   ", 2);
    pass("D. rows4 + static slabs     ", 3);
    pass("A2 production again        ", 0);
    println!("mlp-done");
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
