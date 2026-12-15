// Honest kernel bandwidth: stream many distinct experts (no L3 reuse).
use tensorhive::model::Model;
use tensorhive::quant;
use rayon::prelude::*;

fn main() {
    let path = std::env::args().nth(1).expect("usage: bigstream <model.gguf>");
    let model = Model::open(&std::path::PathBuf::from(path)).expect("open");
    // Gather gate matrices for all 8 experts of layers 0..4: ~1 GB distinct data.
    let mut mats = Vec::new();
    for l in 0..4 {
        for e in 0..8 {
            let (dt, cols, rows, bytes) = model
                .expert_matrix_raw(&format!("blk.{l}.ffn_gate_exps.weight"), e)
                .expect("expert");
            mats.push((dt, cols, rows, bytes));
        }
    }
    let total: usize = mats.iter().map(|m| m.3.len()).sum();
    println!("streaming {:.1} MB of distinct expert data", total as f64 / 1e6);

    let cols = mats[0].1;
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.0007).sin() * 0.8 + 0.05).collect();
    let actk = quant::quantize_act_k256(&x);

    // warm-up pass (also faults everything in): single streaming pass, parallel.
    for pass in 0..3 {
        let t0 = std::time::Instant::now();
        let acc: f32 = mats
            .par_iter()
            .map(|&(dt, cols, rows, bytes)| {
                let rb = quant::nbytes(dt, cols).unwrap();
                let mut a = 0f32;
                for r in 0..rows {
                    a += quant::dot_q2k_q8k(&bytes[r * rb..(r + 1) * rb], &actk);
                }
                a
            })
            .sum();
        let dt = t0.elapsed().as_secs_f64();
        println!("pass {pass}: {:.1} GB/s ({:.2}s) acc {acc:.3}", total as f64 / 1e9 / dt, dt);
    }
}
