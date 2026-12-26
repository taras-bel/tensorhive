// Large-page bandwidth ceiling probe: same production compute pattern as
// bigfootprobe, but the cycling working set lives in one large-page arena.
// Decides whether CPU expert compute has headroom above the measured
// ~45-58 GB/s or is already at the memory-system ceiling.
use std::time::Instant;
use tensorhive::quant;

const COLS: usize = 6144;
const FFN: usize = 16384;

#[cfg(windows)]
fn main() {
    let rb_gu = quant::nbytes(quant::GGML_TYPE_Q2_K, COLS).unwrap();
    let rb_dn = quant::nbytes(quant::GGML_TYPE_Q3_K, FFN).unwrap();
    let x = vec![0.013f32; COLS];
    let q8h = quant::quantize_act_k256(&x);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(24).build().unwrap();
    let rowdot = |m: &[u8], rb: usize, r: usize, q2: bool, act: &quant::Q8ActK| -> f32 {
        let row = &m[r * rb..(r + 1) * rb];
        if q2 { quant::dot_q2k_q8k(row, act) } else { quant::dot_q3k_q8k(row, act) }
    };

    let nexp = 280usize;
    let gate_sz = rb_gu * FFN;
    let dn_sz = rb_dn * 6144;
    let total_one = 2 * gate_sz + dn_sz;
    let need = nexp * total_one;

    // large-page arena, same allocation path as the production tier
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE,
    };
    tensorhive::tier::enable_lock_memory_privilege();
    let lpmin = unsafe { windows_sys::Win32::System::Memory::GetLargePageMinimum() } as usize;
    let total = if lpmin > 0 { (need + lpmin - 1) / lpmin * lpmin } else { need };
    let p = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            total,
            MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
            PAGE_READWRITE,
        )
    };
    if p.is_null() {
        println!("large-page alloc failed");
        return;
    }
    let arena: &[u8] = unsafe {
        let mut q = p as *mut u8;
        let end = q.add(total);
        while (q as usize) < end as usize {
            q.write_volatile(3u8);
            q = q.add(1 << 20);
        }
        std::slice::from_raw_parts(p as *const u8, total)
    };
    println!("arena ready: {:.1} GB", arena.len() as f64 / 1e9);

    for label in ["pass1", "pass2", "pass3"] {
        let t0 = Instant::now();
        let mut acc = 0f32;
        pool.install(|| {
            use rayon::prelude::*;
            for i in 0..nexp {
                let base = i * total_one;
                let gate = &arena[base..base + gate_sz];
                let up = &arena[base + gate_sz..base + 2 * gate_sz];
                let down = &arena[base + 2 * gate_sz..base + total_one];
                let mut acts = vec![0f32; FFN];
                let acts_ptr = acts.as_mut_ptr() as usize;
                const RC: usize = 128;
                (0..FFN.div_ceil(RC)).into_par_iter().for_each(|c| {
                    let r0 = c * RC;
                    let r1 = (r0 + RC).min(FFN);
                    for r in r0..r1 {
                        let g = rowdot(gate, rb_gu, r, true, &q8h);
                        let u = rowdot(up, rb_gu, r, true, &q8h);
                        unsafe { (acts_ptr as *mut f32).add(r).write(g / (1.0 + (-g).exp()) * u) };
                    }
                });
                let q8a = quant::quantize_act_k256(&acts);
                let mut outs = vec![0f32; 6144];
                let outs_ptr = outs.as_mut_ptr() as usize;
                (0..6144usize.div_ceil(RC)).into_par_iter().for_each(|c| {
                    let r0 = c * RC;
                    let r1 = (r0 + RC).min(6144);
                    for r in r0..r1 {
                        let v = rowdot(down, rb_dn, r, false, &q8a);
                        unsafe { (outs_ptr as *mut f32).add(r).write(v) };
                    }
                });
                acc += outs[0];
            }
        });
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / nexp as f64;
        let total = 2 * gate_sz + dn_sz;
        let gbs = total as f64 / 1e9 / (ms / 1000.0);
        println!("{label}: {ms:.2} ms/expert = {gbs:.1} GB/s (large pages, 30.6GB cycling)");
        std::hint::black_box(acc);
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
