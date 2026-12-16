// Width-scaling economics of the multi-token q2k/q3k row kernels — the
// speculation-verify linchpin measurement. Measures per-token cost at widths
// 1..8 over a full expert-sized matrix (DRAM streaming, production condition).
use tensorhive::quant;

fn main() {
    // production expert gate shape: rows=16384 cols=6144 q2k (~33MB)
    let cols = 6144usize;
    let rows = 16384usize;
    let rb = quant::nbytes(10, cols).unwrap(); // q2k
    let total = rb * rows;
    let data = vec![0u8; total];
    println!("matrix {:.1} MB row-bytes {rb}", total as f64 / 1e6);

    // quantize 8 distinct activations
    let xs: Vec<Vec<f32>> = (0..8)
        .map(|t| (0..cols).map(|i| ((i * 7 + t * 131) as f32 * 0.0007).sin() * 0.8 + 0.05).collect())
        .collect();
    let acts: Vec<_> = xs.iter().map(|x| quant::quantize_act_k256(x)).collect();

    for width in [1usize, 2, 3, 4] {
        // serial rows, multi-token kernel per row
        let t0 = std::time::Instant::now();
        let iters = 6;
        let mut acc = 0f32;
        let mut out = [0f32; 4];
        for _ in 0..iters {
            for r in 0..rows {
                let row = &data[r * rb..(r + 1) * rb];
                let refs: Vec<_> = acts[..width].iter().collect();
                quant::dot_q2k_q8k_multi(row, &refs, &mut out[..width]);
                acc += out[0];
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let passes = (total * iters) as f64 / 1e9 / dt;
        let per_token_us = dt / (rows * iters) as f64 / width as f64 * 1e6;
        println!(
            "w{width}: {passes:.1} GB/s matrix-pass  per-row {:.2}us  per-token {:.3}us  (acc {acc:.1})",
            dt / (rows * iters) as f64 * 1e6, per_token_us
        );
    }

    // comparison: width-4 via 4 independent single dots (no sharing)
    let t0 = std::time::Instant::now();
    let iters = 6;
    let mut acc = 0f32;
    for _ in 0..iters {
        for r in 0..rows {
            let row = &data[r * rb..(r + 1) * rb];
            for t in 0..4 {
                acc += quant::dot_q2k_q8k(row, &acts[t]);
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "w4-indep: per-row {:.2}us per-token {:.3}us (acc {acc:.1})",
        dt / (rows * iters) as f64 * 1e6,
        dt / (rows * iters) as f64 / 4.0 * 1e6
    );
}
