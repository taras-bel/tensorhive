// DRAM locality probe: the production gate/up pass interleaves rows of two
// 33MB matrices per task (2KB here, 2KB there). Does splitting into pure
// single-matrix phases improve streaming locality?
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
    let base = p as usize;
    let gate = unsafe { std::slice::from_raw_parts(base as *const u8, mat_bytes) };
    let up = unsafe { std::slice::from_raw_parts((base + mat_bytes) as *const u8, mat_bytes) };

    // variant A: production interleave — row r of gate AND up per task iteration
    let pass_a = |label: &str| {
        let t0 = Instant::now();
        for _ in 0..3 {
            let nchunk = (rows + 127) / 128;
            (0..nchunk).into_par_iter().for_each(|c| {
                let r0 = c * 128;
                let r1 = (r0 + 128).min(rows);
                let mut acc = 0f32;
                for r in r0..r1 {
                    acc += tensorhive::quant::dot_q2k_q8k(&gate[r * rowb..(r + 1) * rowb], &q8h);
                    acc += tensorhive::quant::dot_q2k_q8k(&up[r * rowb..(r + 1) * rowb], &q8h);
                }
                std::hint::black_box(acc);
            });
        }
        let dt = t0.elapsed().as_secs_f64();
        println!("{label}: {:.1} GB/s", 3.0 * 2.0 * mat_bytes as f64 / 1e9 / dt);
    };
    // variant B: phase split — all gate rows, then all up rows
    let pass_b = |label: &str| {
        let t0 = Instant::now();
        for _ in 0..3 {
            for m in [gate, up] {
                let nchunk = (rows + 127) / 128;
                (0..nchunk).into_par_iter().for_each(|c| {
                    let r0 = c * 128;
                    let r1 = (r0 + 128).min(rows);
                    let mut acc = 0f32;
                    for r in r0..r1 {
                        acc += tensorhive::quant::dot_q2k_q8k(&m[r * rowb..(r + 1) * rowb], &q8h);
                    }
                    std::hint::black_box(acc);
                });
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        println!("{label}: {:.1} GB/s", 3.0 * 2.0 * mat_bytes as f64 / 1e9 / dt);
    };
    pass_a("A interleaved (production)");
    pass_b("B phase-split          ");
    pass_a("A2 interleaved          ");
    pass_b("B2 phase-split          ");
    println!("phaseprobe-done");
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
