// Single-core compute ceiling of the fast integer kernels on L1/L2-resident
// data: the number that caps batched prefill and speculative verification.
use tensorhive::quant;

fn bench_k(t: u32, name: &str, cols: usize) {
    let rb = quant::nbytes(t, cols).unwrap();
    // 16 rows = fits L1/L2 easily; iterated hot.
    let rows = 16usize;
    let mut data = vec![0u8; rb * rows];
    // nonzero-ish bytes to avoid degenerate zero-only pipelines
    for i in 0..data.len() {
        data[i] = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.001).sin()).collect();
    let act = quant::quantize_act_k256(&x);
    let dotrow = |row: &[u8]| -> f32 {
        if t == quant::GGML_TYPE_Q2_K {
            quant::dot_q2k_q8k(row, &act)
        } else {
            quant::dot_q3k_q8k(row, &act)
        }
    };
    let mut acc = 0f32;
    // warmup
    for r in 0..rows {
        acc += dotrow(&data[r * rb..(r + 1) * rb]);
    }
    let iters = 2000;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for r in 0..rows {
            acc += dotrow(&data[r * rb..(r + 1) * rb]);
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let macs = (rows * iters) as f64 * cols as f64;
    println!(
        "{name} 1-core: {:.1} GMAC/s ({:.1} GB/s weight traffic) acc {acc:.2}",
        macs / 1e9 / dt,
        (rb * rows * iters) as f64 / 1e9 / dt
    );
}

fn main() {
    bench_k(quant::GGML_TYPE_Q2_K, "q2k", 6144);
    bench_k(quant::GGML_TYPE_Q3_K, "q3k", 16384);
}
