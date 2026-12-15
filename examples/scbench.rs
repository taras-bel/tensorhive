use tensorhive::quant;
use rayon::prelude::*;

fn main() {
    let cols = 6144usize;
    let rb = quant::nbytes(12, cols).unwrap();
    let rows = 4096usize; // bigger working set: 14MB -- exceeds L3 per-core slices
    let total = rb * rows;
    let mut data = vec![0u8; total];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i as u32).wrapping_mul(2654435761) as u8;
    }
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.001).sin()).collect();
    let act = quant::quantize_act(&x);
    for nthreads in [1usize, 2, 4, 8, 12, 16, 24] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(nthreads).build().unwrap();
        let iters = 6;
        let mut acc = 0f32;
        let dt = pool.install(|| {
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let s: f32 = (0..rows)
                    .into_par_iter()
                    .map(|r| quant::dot_q8(12, &data[r * rb..(r + 1) * rb], &act).unwrap_or(0.0))
                    .sum();
                acc += s;
            }
            t0.elapsed().as_secs_f64()
        });
        let bytes = (total * iters) as f64;
        println!("threads {nthreads:2}: {:.1} GB/s  acc {acc:.0}", bytes / 1e9 / dt);
    }
}
