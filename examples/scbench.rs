use tensorhive::quant;

fn run(t: u32, cols: usize, rows: usize, threads: usize, label: &str) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let rb = quant::nbytes(t, cols).unwrap();
    let total = rb * rows;
    let mut data = vec![0u8; total];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i as u32).wrapping_mul(2654435761) as u8;
    }
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.001).sin()).collect();
    let act = quant::quantize_act(&x);
    use rayon::prelude::*;
    let mut acc = 0f32;
    pool.install(|| {
        let s: f32 = (0..rows).into_par_iter()
            .map(|r| quant::dot_q8(t, &data[r*rb..(r+1)*rb], &act).unwrap_or(0.0)).sum();
        acc += s;
    });
    let iters = 8;
    let t0 = std::time::Instant::now();
    pool.install(|| {
        for _ in 0..iters {
            let s: f32 = (0..rows).into_par_iter()
                .map(|r| quant::dot_q8(t, &data[r*rb..(r+1)*rb], &act).unwrap_or(0.0)).sum();
            acc += s;
        }
    });
    let dt = t0.elapsed().as_secs_f64();
    println!("{label} t{threads}: {:.1} GB/s acc{acc:.0}",
        (total*iters) as f64/1e9/dt);
}

fn main() {
    run(12, 6144, 16384, 16, "q4k-big");
    run(12, 6144, 16384, 24, "q4k-big");
    run(10, 6144, 16384, 16, "q2k-big");
    run(10, 6144, 16384, 24, "q2k-big");
}
