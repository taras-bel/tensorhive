// Isolate the flat expert-compute phase structure and measure what it
// costs bandwidth-wise against the machine ceiling (membw: 90 GB/s @24t).
//
// Production at topk1 streams one expert (gate+up 66MB interleaved rowwise,
// barrier, down 43MB) through rayon work-stealing chunk loops. Measured in
// production: 3.3-5.1ms per expert = 21-33 GB/s aggregate. cpuprobe showed
// the raw kernel scaling linearly to 55 GB/s at 8 pinned cores, so the loss
// is structural: barriers, stealing, migration, tail quantization.
//
// Variants:
//   a) production shape: rayon par_iter over (rows/128) chunks, two phases
//   b) static contiguous stripes per thread, same two phases
//   c) static stripes, gated and upped rows in one pass (same as prod)
// Plus thread-count sweeps. Prints ms/expert and effective GB/s.

use std::time::Instant;
use tensorhive::quant;

const COLS: usize = 6144; // embd
const FFN: usize = 16384; // rows of gate/up
const EMBD_ROWS: usize = 6144; // rows of down (down cols = ffn)

fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

fn main() {
    // realistic sizes: gate/up Q2_K rows of 6144 cols; down Q3_K rows of 16384 cols
    let rb_gu = quant::nbytes(quant::GGML_TYPE_Q2_K, COLS).unwrap();
    let rb_dn = quant::nbytes(quant::GGML_TYPE_Q3_K, FFN).unwrap();
    let gate = vec![7u8; rb_gu * FFN];
    let up = vec![9u8; rb_gu * FFN];
    let down = vec![5u8; rb_dn * EMBD_ROWS];
    let x = vec![0.013f32; COLS];
    let q8h = quant::quantize_act_k256(&x);
    let total_bytes = 2 * gate.len() + down.len();
    println!(
        "expert bytes {:.1} MB (gate/up {} row {} B, down {} row {} B)",
        total_bytes as f64 / 1e6, gate.len() as f64 / 1e6, rb_gu, down.len() as f64 / 1e6, rb_dn
    );

    let rowdot = |m: &[u8], rb: usize, r: usize, q2: bool, act: &quant::Q8ActK| -> f32 {
        let row = &m[r * rb..(r + 1) * rb];
        if q2 { quant::dot_q2k_q8k(row, act) } else { quant::dot_q3k_q8k(row, act) }
    };

    for threads in [24usize, 16, 12] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        // variant a: production shape
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            pool.install(|| {
                use rayon::prelude::*;
                let mut acts = vec![0f32; FFN];
                let acts_ptr = acts.as_mut_ptr() as usize;
                const ROWCHUNK: usize = 128;
                let nchunk = FFN.div_ceil(ROWCHUNK);
                (0..nchunk).into_par_iter().for_each(|c| {
                    let r0 = c * ROWCHUNK;
                    let r1 = (r0 + ROWCHUNK).min(FFN);
                    for r in r0..r1 {
                        let g = rowdot(&gate, rb_gu, r, true, &q8h);
                        let u = rowdot(&up, rb_gu, r, true, &q8h);
                        unsafe { (acts_ptr as *mut f32).add(r).write(silu(g) * u) };
                    }
                });
                let q8a = quant::quantize_act_k256(&acts);
                let mut outs = vec![0f32; EMBD_ROWS];
                let outs_ptr = outs.as_mut_ptr() as usize;
                let nchunk2 = EMBD_ROWS.div_ceil(ROWCHUNK);
                (0..nchunk2).into_par_iter().for_each(|c| {
                    let r0 = c * ROWCHUNK;
                    let r1 = (r0 + ROWCHUNK).min(EMBD_ROWS);
                    for r in r0..r1 {
                        let v = rowdot(&down, rb_dn, r, false, &q8a);
                        unsafe { (outs_ptr as *mut f32).add(r).write(v) };
                    }
                });
                std::hint::black_box(outs[0]);
            });
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ms < best { best = ms; }
        }
        let gbs = total_bytes as f64 / 1e9 / (best / 1000.0);
        println!("threads {threads} variant a (prod shape): {best:.2} ms/expert = {gbs:.1} GB/s");

        // variant b: static stripes, no stealing — each thread owns a contiguous band
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            pool.install(|| {
                use rayon::prelude::*;
                let mut acts = vec![0f32; FFN];
                let acts_ptr = acts.as_mut_ptr() as usize;
                let stripe = FFN.div_ceil(threads);
                (0..threads).into_par_iter().with_max_len(1).for_each(|t| {
                    let r0 = t * stripe;
                    let r1 = (r0 + stripe).min(FFN);
                    for r in r0..r1 {
                        let g = rowdot(&gate, rb_gu, r, true, &q8h);
                        let u = rowdot(&up, rb_gu, r, true, &q8h);
                        unsafe { (acts_ptr as *mut f32).add(r).write(silu(g) * u) };
                    }
                });
                let q8a = quant::quantize_act_k256(&acts);
                let mut outs = vec![0f32; EMBD_ROWS];
                let outs_ptr = outs.as_mut_ptr() as usize;
                let stripe2 = EMBD_ROWS.div_ceil(threads);
                (0..threads).into_par_iter().with_max_len(1).for_each(|t| {
                    let r0 = t * stripe2;
                    let r1 = (r0 + stripe2).min(EMBD_ROWS);
                    for r in r0..r1 {
                        let v = rowdot(&down, rb_dn, r, false, &q8a);
                        unsafe { (outs_ptr as *mut f32).add(r).write(v) };
                    }
                });
                std::hint::black_box(outs[0]);
            });
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ms < best { best = ms; }
        }
        let gbs = total_bytes as f64 / 1e9 / (best / 1000.0);
        println!("threads {threads} variant b (static stripes): {best:.2} ms/expert = {gbs:.1} GB/s");
    }

    // Variant c: production context — 10 distinct expert triples cycled
    // (TLB pressure of the real working set) with a 500us gap between
    // experts simulating the GPU attention phase that parks rayon workers.
    {
        use rayon::prelude::*;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(24).build().unwrap();
        let nexp = 10usize;
        let mut gates = Vec::new();
        let mut ups = Vec::new();
        let mut downs = Vec::new();
        for _ in 0..nexp {
            gates.push(vec![7u8; rb_gu * FFN]);
            ups.push(vec![9u8; rb_gu * FFN]);
            downs.push(vec![5u8; rb_dn * EMBD_ROWS]);
        }
        for gap_us in [0u64, 500] {
            let t0 = Instant::now();
            let mut acc = 0f32;
            pool.install(|| {
                for pass in 0..nexp {
                    let i = pass % nexp;
                    let (gate, up, down) = (&gates[i], &ups[i], &downs[i]);
                    if gap_us > 0 {
                        std::thread::sleep(std::time::Duration::from_micros(gap_us));
                    }
                    let mut acts = vec![0f32; FFN];
                    let acts_ptr = acts.as_mut_ptr() as usize;
                    const ROWCHUNK: usize = 128;
                    let nchunk = FFN.div_ceil(ROWCHUNK);
                    (0..nchunk).into_par_iter().for_each(|c| {
                        let r0 = c * ROWCHUNK;
                        let r1 = (r0 + ROWCHUNK).min(FFN);
                        for r in r0..r1 {
                            let g = rowdot(gate, rb_gu, r, true, &q8h);
                            let u = rowdot(up, rb_gu, r, true, &q8h);
                            unsafe { (acts_ptr as *mut f32).add(r).write(silu(g) * u) };
                        }
                    });
                    let q8a = quant::quantize_act_k256(&acts);
                    let mut outs = vec![0f32; EMBD_ROWS];
                    let outs_ptr = outs.as_mut_ptr() as usize;
                    let nchunk2 = EMBD_ROWS.div_ceil(ROWCHUNK);
                    (0..nchunk2).into_par_iter().for_each(|c| {
                        let r0 = c * ROWCHUNK;
                        let r1 = (r0 + ROWCHUNK).min(EMBD_ROWS);
                        for r in r0..r1 {
                            let v = rowdot(down, rb_dn, r, false, &q8a);
                            unsafe { (outs_ptr as *mut f32).add(r).write(v) };
                        }
                    });
                    acc += outs[0];
                }
            });
            let ms_per = t0.elapsed().as_secs_f64() * 1000.0 / nexp as f64;
            let gbs = total_bytes as f64 / 1e9 / (ms_per / 1000.0);
            println!("variant c (10 distinct experts, gap {gap_us}us): {ms_per:.2} ms/expert = {gbs:.1} GB/s");
            std::hint::black_box(acc);
        }
    }
}
