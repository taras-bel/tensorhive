use tensorhive::quant;

fn bench(t: u32, name: &str) {
    let cols = 16384usize; // expert_ff width-ish working set per row
    let rb = quant::nbytes(t, cols).unwrap();
    let rows = 384usize;
    let total = rb * rows;
    let mut data = vec![0u8; total];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i as u32).wrapping_mul(2654435761) as u8;
    }
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.001).sin()).collect();
    let act = quant::quantize_act(&x);
    let mut acc = 0f32;
    for r in 0..rows {
        acc += quant::dot_q8(t, &data[r * rb..(r + 1) * rb], &act).unwrap_or(0.0);
    }
    let t0 = std::time::Instant::now();
    let iters = 10;
    for _ in 0..iters {
        for r in 0..rows {
            acc += quant::dot_q8(t, &data[r * rb..(r + 1) * rb], &act).unwrap_or(0.0);
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "{name} 1t: {:.1} GB/s acc {acc:.2}",
        (total * iters) as f64 / 1e9 / dt
    );
    use rayon::prelude::*;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        let s: f32 = (0..rows)
            .into_par_iter()
            .map(|r| quant::dot_q8(t, &data[r * rb..(r + 1) * rb], &act).unwrap_or(0.0))
            .sum();
        acc += s;
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "{name} par: {:.1} GB/s acc {acc:.2}",
        (total * iters) as f64 / 1e9 / dt
    );
}

fn main() {
    bench(12, "q4k");
    bench(10, "q2k");
}
