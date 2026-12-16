// Does the working-set SIZE itself cap streaming bandwidth? flatprobe with
// 10 experts (1 GB) sustains ~60 GB/s; production cycles 280 experts (30 GB)
// and gets 30. This probe scales the cycling working set: 4, 40, 160, 280
// expert triples, same kernel, same machine idle state. If bandwidth falls
// with footprint it is a memory-system effect (TLB/page-walk/DRAM banking);
// if not, the loss lives in the production process context instead.
use std::time::Instant;
use tensorhive::quant;

const COLS: usize = 6144;
const FFN: usize = 16384;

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
    for nexp in [4usize, 40, 160, 280] {
        let mut triples = Vec::new();
        for _ in 0..nexp {
            triples.push((
                vec![7u8; rb_gu * FFN],
                vec![9u8; rb_gu * FFN],
                vec![5u8; rb_dn * 6144],
            ));
        }
        let total = 2 * triples[0].0.len() + triples[0].2.len();
        // measure steady state: cycle the whole set twice, time the second pass
        for pass in 0..2 {
            let t0 = Instant::now();
            let mut acc = 0f32;
            pool.install(|| {
                use rayon::prelude::*;
                for i in 0..nexp {
                    let (gate, up, down) = (&triples[i].0, &triples[i].1, &triples[i].2);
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
            if pass == 1 {
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / nexp as f64;
                let gbs = total as f64 / 1e9 / (ms / 1000.0);
                let gb = nexp as f64 * total as f64 / 1e9;
                println!("{nexp} experts ({gb:.1} GB cycling): {ms:.2} ms/expert = {gbs:.1} GB/s");
            }
            std::hint::black_box(acc);
        }
    }

    // Contiguity test: same 280-expert working set carved out of ONE giant
    // contiguous virtual allocation instead of 840 separate Vecs. If row
    // buffers/TLB behave better with contiguity, bandwidth recovers.
    {
        let nexp = 280usize;
        let gate_sz = rb_gu * FFN;
        let dn_sz = rb_dn * 6144;
        let total_one = 2 * gate_sz + dn_sz;
        let arena = vec![3u8; nexp * total_one];
        let total = 2 * gate_sz + dn_sz;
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
        let gbs = total as f64 / 1e9 / (ms / 1000.0);
        println!("280 experts ONE CONTIGUOUS ARENA: {ms:.2} ms/expert = {gbs:.1} GB/s");
        std::hint::black_box(acc);
    }
}
