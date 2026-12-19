
fn main() {
    let cols = 2048usize;
    let x: Vec<f32> = (0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let actk = tensorhive::quant::quantize_act_k256(&x);
    let mut seed = 0x12345678u32;
    let mut rnd = move || { seed = seed.wrapping_mul(1103515245).wrapping_add(12345); (seed >> 16) as u8 };
    for (name, bpb, test, oracle) in [
        ("q4k", 144usize, tensorhive::quant::dot_q4k_q8k_pubtest as fn(&[u8], &tensorhive::quant::Q8ActK) -> f32, tensorhive::quant::dot_q4k_q8k_oracle as fn(&[u8], &tensorhive::quant::Q8ActK) -> f32),
        ("q6k", 210, tensorhive::quant::dot_q6k_q8k_pubtest, tensorhive::quant::dot_q6k_q8k_oracle),
        ("q5k", 176, tensorhive::quant::dot_q5k_q8k_pubtest, tensorhive::quant::dot_q5k_q8k_oracle),
    ] {
        let nb = cols / 256;
        let mut row = vec![0u8; nb * bpb];
        for b in row.iter_mut() { *b = rnd(); }
        for blk in 0..nb {
            // sane fp16 scales at format-specific offsets
            match name {
                "q6k" => { row[blk * bpb + 208] = 0x00; row[blk * bpb + 209] = 0x3c; }
                _ => { row[blk * bpb] = 0x00; row[blk * bpb + 1] = 0x3c; row[blk * bpb + 2] = 0x00; row[blk * bpb + 3] = 0x34; }
            }
        }
        let v = test(&row, &actk);
        let o = oracle(&row, &actk);
        let rel = ((v - o).abs()) / (o.abs() + 1e-6);
        // bench hot
        let rows = 512usize;
        let mut big = Vec::with_capacity(rows * row.len());
        for _ in 0..rows { big.extend_from_slice(&row); }
        let t0 = std::time::Instant::now();
        let mut acc = 0f32;
        let iters = 30;
        for _ in 0..iters {
            for r in 0..rows {
                let slice = &big[r * row.len()..(r + 1) * row.len()];
                acc += test(slice, &actk);
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let gbs = rows as f64 * row.len() as f64 * iters as f64 / dt / 1e9;
        println!("{name}: simd {v:.4} oracle {o:.4} rel {rel:.2e} | hot {gbs:.2} GB/s ({acc})");
    }
}
