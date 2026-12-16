// Isolation test: is the rowdot kernel ALU-bound or memory-bound?
// Run the same rowdot work on a small cache-resident matrix vs the usual
// 33MB streaming pattern. If cache-resident is not much faster -> ALU-bound
// -> kernel instruction-count reduction (VNNI fusion etc) is the lever.
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let cols = 6144usize;
    let rowb = 2016usize;
    let h = vec![0.01f32; cols];
    let q8h = tensorhive::quant::quantize_act_k256(&h);

    // small: 4096 rows = 8.25MB (L3-resident-ish)
    let rows_small = 4096usize;
    let w_small = vec![1u8; rows_small * rowb];
    // large: 16384 rows = 33MB, cycled 8x like production
    let rows_large = 16384usize;
    let w_large = vec![1u8; rows_large * rowb];

    let bench = |w: &[u8], rows: usize, reps: usize, label: &str| {
        let t0 = Instant::now();
        for _ in 0..reps {
            let nchunk = (rows + 127) / 128;
            (0..nchunk).into_par_iter().for_each(|c| {
                let r0 = c * 128;
                let r1 = (r0 + 128).min(rows);
                let mut acc = 0f32;
                for r in r0..r1 {
                    acc += tensorhive::quant::dot_q2k_q8k(&w[r * rowb..(r + 1) * rowb], &q8h);
                }
                std::hint::black_box(acc);
            });
        }
        let dt = t0.elapsed().as_secs_f64();
        let bytes = rows * rowb * reps;
        println!("{label}: {:.1} GB/s total = {:.2} GB/s/core", bytes as f64 / 1e9 / dt, bytes as f64 / 1e9 / dt / 24.0);
    };
    bench(&w_small, rows_small, 16, "cache-resident 8MB x16 ");
    bench(&w_small, rows_small, 16, "cache-resident again   ");
    bench(&w_large, rows_large, 8, "streaming 33MB x8      ");
    bench(&w_large, rows_large, 8, "streaming again        ");
    // single-core calibration of pure kernel throughput
    let t0 = Instant::now();
    let mut acc = 0f32;
    for rep in 0..2000usize {
        let r = rep % rows_small;
        acc += tensorhive::quant::dot_q2k_q8k(&w_small[r * rowb..(r + 1) * rowb], &q8h);
    }
    std::hint::black_box(acc);
    let dt = t0.elapsed().as_secs_f64();
    println!("single-core hot-cache: {:.2} GB/s/core ({} rows/s)", 2000.0 * rowb as f64 / 1e9 / dt, 2000.0 / dt);
    println!("cacheprobe-done");
}
