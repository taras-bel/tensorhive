// Replicates the production flat expert compute exactly, on real model data,
// over a cache-busting volume of distinct experts.
use tensorhive::model::Model;
use tensorhive::quant;

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: flatbench <model.gguf> [nexpert]");
    let model = std::sync::Arc::new(Model::open(&std::path::PathBuf::from(path)).expect("open"));
    let nexp: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(48);
    let embd = 6144usize;
    let ffn = 16384usize;

    // load distinct experts into memory or mmap-view them (production: zc views)
    let mut experts = Vec::new();
    for i in 0..nexp {
        let l = i % 8; // spread across layers for volume
        let e = i / 8 % 8;
        let zw = tensorhive::tier::ExpertWeightsZc::load(&model.clone(), l, e).expect("load");
        experts.push(zw);
    }
    let total_bytes: usize = experts.iter().map(|z| z.gate.len + z.up.len + z.down.len).sum();
    println!("loaded {} experts, {:.1} GB total", nexp, total_bytes as f64 / 1e9);

    let h: Vec<f32> = (0..embd).map(|i| (i as f32 * 0.001).sin()).collect();
    use rayon::prelude::*;

    let rowdot = |m: (u32, usize, usize, &[u8]), r: usize, act: &quant::Q8ActK| -> f32 {
        let rb = quant::nbytes(m.0, m.2).unwrap_or(0);
        let row = &m.3[r * rb..(r + 1) * rb];
        if m.0 == quant::GGML_TYPE_Q2_K {
            quant::dot_q2k_q8k(row, act)
        } else {
            quant::dot_q3k_q8k(row, act)
        }
    };

    // first pass = cold, second pass = warm
    for pass in 0..20 {
        let t0 = std::time::Instant::now();
        let mut sink = 0f32;
        for zw in &experts {
            let g = (zw.gate.dtype, zw.gate.rows, zw.gate.cols, zw.gate.data_slice());
            let u = (zw.up.dtype, zw.up.rows, zw.up.cols, zw.up.data_slice());
            let d = (zw.down.dtype, zw.down.rows, zw.down.cols, zw.down.data_slice());
            let q8h = quant::quantize_act_k256(&h);
            let mut acts = vec![0f32; ffn];
            let acts_ptr = acts.as_mut_ptr() as usize;
            const ROWCHUNK: usize = 128;
            let nc = (ffn + ROWCHUNK - 1) / ROWCHUNK;
            (0..nc).into_par_iter().for_each(|c| {
                let r0 = c * ROWCHUNK;
                let r1 = (r0 + ROWCHUNK).min(ffn);
                for r in r0..r1 {
                    let gv = rowdot(g, r, &q8h);
                    let uv = rowdot(u, r, &q8h);
                    unsafe { (acts_ptr as *mut f32).add(r).write(silu(gv) * uv); }
                }
            });
            let q8a = quant::quantize_act_k256(&acts);
            let mut outs = vec![0f32; embd];
            let outs_ptr = outs.as_mut_ptr() as usize;
            let nc2 = (embd + ROWCHUNK - 1) / ROWCHUNK;
            (0..nc2).into_par_iter().for_each(|c| {
                let r0 = c * ROWCHUNK;
                let r1 = (r0 + ROWCHUNK).min(embd);
                for r in r0..r1 {
                    let v = rowdot(d, r, &q8a);
                    unsafe { (outs_ptr as *mut f32).add(r).write(v); }
                }
            });
            sink += outs[0];
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "pass {}: {:.1} GB/s total {:.2}s sink {:.2}",
            pass,
            total_bytes as f64 / 1e9 / dt,
            dt,
            sink
        );
    }
}
