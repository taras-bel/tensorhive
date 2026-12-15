use tensorhive::quant;

fn main() {
    let cols = 6144usize;
    let t = quant::GGML_TYPE_Q2_K;
    let rb = quant::nbytes(t, cols).unwrap();
    let rows = 64usize;
    let mut data = vec![0u8; rb * rows];
    for i in 0..data.len() {
        data[i] = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.001).sin()).collect();
    let act = quant::quantize_act_k256(&x);
    // correctness
    let mut maxdiff = 0f32;
    for r in (0..rows).step_by(4) {
        let rr: [&[u8]; 4] = [
            &data[r * rb..(r + 1) * rb],
            &data[(r + 1) * rb..(r + 2) * rb],
            &data[(r + 2) * rb..(r + 3) * rb],
            &data[(r + 3) * rb..(r + 4) * rb],
        ];
        let o4 = quant::dot_q2k_q8k_rows4(rr, &act);
        for t in 0..4 {
            let s = quant::dot_q2k_q8k(rr[t], &act);
            maxdiff = maxdiff.max((s - o4[t]).abs());
        }
    }
    println!("max |single - rows4| = {maxdiff:.6}");
    let iters = 500;
    let mut acc = 0f32;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for r in 0..rows {
            acc += quant::dot_q2k_q8k(&data[r * rb..(r + 1) * rb], &act);
        }
    }
    let dt1 = t0.elapsed().as_secs_f64();
    let macs = (rows * iters) as f64 * cols as f64;
    println!("single: {:.1} GMAC/s acc {acc:.2}", macs / 1e9 / dt1);
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for r in (0..rows).step_by(4) {
            let rr: [&[u8]; 4] = [
                &data[r * rb..(r + 1) * rb],
                &data[(r + 1) * rb..(r + 2) * rb],
                &data[(r + 2) * rb..(r + 3) * rb],
                &data[(r + 3) * rb..(r + 4) * rb],
            ];
            let o = quant::dot_q2k_q8k_rows4(rr, &act);
            acc += o[0] + o[1] + o[2] + o[3];
        }
    }
    let dt4 = t0.elapsed().as_secs_f64();
    println!("rows4:  {:.1} GMAC/s acc {acc:.2}  speedup {:.2}x", macs / 1e9 / dt4, dt1 / dt4);
}
