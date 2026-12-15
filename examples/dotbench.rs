use tensorhive::quant;

fn main() {
    let cols = 6144usize;
    let rb = quant::nbytes(12, cols).unwrap(); // Q4_K = 12?
    let rows = 1024usize;
    let total = rb * rows;
    let mut data = vec![0u8; total];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i as u32).wrapping_mul(2654435761) as u8;
    }
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.001).sin()).collect();
    let act = quant::quantize_act(&x);
    let mut acc = 0f32;
    for r in 0..rows {
        acc += quant::dot_q8(12, &data[r * rb..(r + 1) * rb], &act).unwrap_or(0.0);
    }
    let t0 = std::time::Instant::now();
    let iters = 20;
    for _ in 0..iters {
        for r in 0..rows {
            acc += quant::dot_q8(12, &data[r * rb..(r + 1) * rb], &act).unwrap_or(0.0);
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let bytes = (total * iters) as f64;
    let flops = (rows * cols * 2 * iters) as f64;
    println!(
        "single-thread dot_q8 q4k: {:.1} GB/s, {:.1} GFLOP/s acc {acc:.2}",
        bytes / 1e9 / dt, flops / 1e9 / dt
    );
    use rayon::prelude::*;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        let s: f32 = (0..rows)
            .into_par_iter()
            .map(|r| quant::dot_q8(12, &data[r * rb..(r + 1) * rb], &act).unwrap_or(0.0))
            .sum();
        acc += s;
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "parallel dot_q8 q4k: {:.1} GB/s, {:.1} GFLOP/s acc {acc:.2}",
        bytes / 1e9 / dt, flops / 1e9 / dt
    );
}
