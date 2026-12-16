// Parallel-team width scaling — production mode verify economics.
use tensorhive::quant;
use rayon::prelude::*;

fn main() {
    let cols = 6144usize;
    let rows = 16384usize;
    let rb = quant::nbytes(10, cols).unwrap();
    let total = rb * rows;
    let data = vec![0u8; total];

    let xs: Vec<Vec<f32>> = (0..8)
        .map(|t| (0..cols).map(|i| ((i * 7 + t * 131) as f32 * 0.0007).sin() * 0.8 + 0.05).collect())
        .collect();
    let acts: Vec<_> = xs.iter().map(|x| quant::quantize_act_k256(x)).collect();

    for width in [1usize, 2, 4] {
        let t0 = std::time::Instant::now();
        let iters = 6;
        let mut acc = 0f32;
        for _ in 0..iters {
            let s: f32 = (0..rows)
                .into_par_iter()
                .map(|r| {
                    let row = &data[r * rb..(r + 1) * rb];
                    let refs: Vec<_> = acts[..width].iter().collect();
                    let mut out = [0f32; 4];
                    quant::dot_q2k_q8k_multi(row, &refs, &mut out[..width]);
                    out[0]
                })
                .sum();
            acc += s;
        }
        let dt = t0.elapsed().as_secs_f64();
        let pass_gb = (total * iters) as f64 / 1e9 / dt;
        let row_us = dt / (rows * iters) as f64 * 1e6;
        println!(
            "par w{width}: {pass_gb:.1} GB/s pass  per-row {row_us:.3}us  per-token {:.3}us (acc {acc:.0})",
            row_us / width as f64
        );
    }
}
