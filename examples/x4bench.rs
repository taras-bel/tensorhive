use tensorhive::quant;

fn main() {
    let cols = 6144usize;
    let t = quant::GGML_TYPE_Q2_K;
    let rb = quant::nbytes(t, cols).unwrap();
    let rows = 16usize;
    let mut data = vec![0u8; rb * rows];
    for i in 0..data.len() {
        data[i] = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    let xs: Vec<Vec<f32>> = (0..4)
        .map(|k| (0..cols).map(|i| (i as f32 * 0.001 + k as f32).sin()).collect())
        .collect();
    let acts: Vec<quant::Q8ActK> = xs.iter().map(|x| quant::quantize_act_k256(x)).collect();

    // correctness: x4 vs single
    let mut maxdiff = 0f32;
    for r in 0..rows {
        let row = &data[r * rb..(r + 1) * rb];
        let singles: Vec<f32> = (0..4).map(|t| quant::dot_q2k_q8k(row, &acts[t])).collect();
        let x4 = quant::dot_q2k_q8k_x4(row, [&acts[0], &acts[1], &acts[2], &acts[3]]);
        for t in 0..4 {
            maxdiff = maxdiff.max((singles[t] - x4[t]).abs());
        }
    }
    println!("max |single - x4| = {maxdiff:.6}");

    // speed: x4 fused vs 4 singles
    let iters = 500;
    let mut acc = 0f32;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for r in 0..rows {
            let row = &data[r * rb..(r + 1) * rb];
            for t in 0..4 {
                acc += quant::dot_q2k_q8k(row, &acts[t]);
            }
        }
    }
    let dt1 = t0.elapsed().as_secs_f64();
    let macs = (rows * iters * 4) as f64 * cols as f64;
    println!("4x single: {:.1} GMAC/s acc {acc:.2}", macs / 1e9 / dt1);

    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for r in 0..rows {
            let row = &data[r * rb..(r + 1) * rb];
            let o = quant::dot_q2k_q8k_x4(row, [&acts[0], &acts[1], &acts[2], &acts[3]]);
            acc += o[0] + o[1] + o[2] + o[3];
        }
    }
    let dt4 = t0.elapsed().as_secs_f64();
    println!(
        "x4 fused:  {:.1} GMAC/s acc {acc:.2}  speedup {:.2}x",
        macs / 1e9 / dt4,
        dt1 / dt4
    );
}
