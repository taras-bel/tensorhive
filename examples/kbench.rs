// Decode kernel microbenchmark: production-shaped isolated iteration harness.
// Single-core hot + DRAM-streaming + parallel — the three numbers that decide.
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
        for i in 0..total / (1 << 20) {
            q.write_volatile((i % 250 + 1) as u8);
            q = q.add(1 << 20);
        }
    }
    let cols = 6144usize;
    let rowb = 2016usize;
    let h = vec![0.01f32; cols];
    let q8h = tensorhive::quant::quantize_act_k256(&h);
    let rows = 16384usize;
    let mat_bytes = rows * rowb;
    let base = p as usize;
    let gate = unsafe { std::slice::from_raw_parts(base as *const u8, mat_bytes) };

    // correctness reference: first rows single dot
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    if mode == "valid" {
        for r in [0usize, 1, 100, 5000] {
            let row = &gate[r * rowb..(r + 1) * rowb];
            let a = tensorhive::quant::dot_q2k_q8k(row, &q8h);
            let b = unsafe { tensorhive::quant::dot_q2k_q8k_pf(row, &q8h) };
            println!("row {r}: base {a:.6} pf {b:.6} diff {:.2e}", (a - b).abs());
        }
        return;
    }

    // parallel DRAM-streaming production shape
    let pass_par = |label: &str, f: &(dyn Fn(&[u8], &tensorhive::quant::Q8ActK) -> f32 + Sync)| {
        let t0 = Instant::now();
        for _ in 0..3 {
            let nchunk = (rows + 127) / 128;
            (0..nchunk).into_par_iter().for_each(|c| {
                let r0 = c * 128;
                let r1 = (r0 + 128).min(rows);
                let mut acc = 0f32;
                for r in r0..r1 {
                    acc += f(&gate[r * rowb..(r + 1) * rowb], &q8h);
                }
                std::hint::black_box(acc);
            });
        }
        let dt = t0.elapsed().as_secs_f64();
        println!("{label}: {:.1} GB/s parallel", 3.0 * mat_bytes as f64 / 1e9 / dt);
    };
    // single-core streaming over distinct rows (DRAM)
    let pass_1core = |label: &str, f: &(dyn Fn(&[u8], &tensorhive::quant::Q8ActK) -> f32 + Sync)| {
        let t0 = Instant::now();
        let mut acc = 0f32;
        for rep in 0..2 {
            let step = 4000usize;
            for s in 0..step {
                let r = (rep * step + s) % rows;
                acc += f(&gate[r * rowb..(r + 1) * rowb], &q8h);
            }
        }
        std::hint::black_box(acc);
        let dt = t0.elapsed().as_secs_f64();
        println!("{label}: {:.2} GB/s single-core stream", 2.0 * 4000.0 * rowb as f64 / 1e9 / dt);
    };
    let base_fn: &(dyn Fn(&[u8], &tensorhive::quant::Q8ActK) -> f32 + Sync) =
        &|row, act| tensorhive::quant::dot_q2k_q8k(row, act);
    let pf_fn: &(dyn Fn(&[u8], &tensorhive::quant::Q8ActK) -> f32 + Sync) =
        &|row, act| unsafe { tensorhive::quant::dot_q2k_q8k_pf(row, act) };
    pass_1core("base", base_fn);
    pass_1core("pf  ", pf_fn);
    pass_par("base", base_fn);
    pass_par("pf  ", pf_fn);
    // production shape: rows4 over gate+up interleaved per task
    let up = unsafe { std::slice::from_raw_parts((base + mat_bytes) as *const u8, mat_bytes) };
    let pass_r4 = |label: &str| {
        let t0 = Instant::now();
        for _ in 0..3 {
            let nchunk = (rows + 127) / 128;
            (0..nchunk).into_par_iter().for_each(|c| {
                let r0 = c * 128;
                let r1 = (r0 + 128).min(rows);
                let mut acc = 0f32;
                let mut r = r0;
                while r + 3 < r1 {
                    let g4 = tensorhive::quant::dot_q2k_q8k_rows4([
                        &gate[r * rowb..(r + 1) * rowb],
                        &gate[(r + 1) * rowb..(r + 2) * rowb],
                        &gate[(r + 2) * rowb..(r + 3) * rowb],
                        &gate[(r + 3) * rowb..(r + 4) * rowb],
                    ], &q8h);
                    let u4 = tensorhive::quant::dot_q2k_q8k_rows4([
                        &up[r * rowb..(r + 1) * rowb],
                        &up[(r + 1) * rowb..(r + 2) * rowb],
                        &up[(r + 2) * rowb..(r + 3) * rowb],
                        &up[(r + 3) * rowb..(r + 4) * rowb],
                    ], &q8h);
                    acc += g4[0] + u4[0];
                    r += 4;
                }
                std::hint::black_box(acc);
            });
        }
        let dt = t0.elapsed().as_secs_f64();
        println!("{label}: {:.1} GB/s parallel rows4 prod-shape", 3.0 * 2.0 * mat_bytes as f64 / 1e9 / dt);
    };
    pass_r4("rows4");
    pass_r4("rows4");
    println!("kbench-done");
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
