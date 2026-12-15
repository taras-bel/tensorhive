use tensorhive::quant;

fn main() {
    let cols = 6144usize;
    let nrows = 64usize;
    let rb = quant::nbytes(quant::GGML_TYPE_Q2_K, cols).unwrap();
    let mut data = vec![0u8; rb * nrows];
    let mut state = 12345u32;
    for i in 0..data.len() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        data[i] = (state >> 16) as u8;
    }
    // zero out fp16 scale bytes to avoid NaN contamination of timing
    for r in 0..nrows {
        for sb in 0..cols / 256 {
            data[r * rb + sb * 84 + 80] = 0;
            data[r * rb + sb * 84 + 81] = 0x3C; // ~0.01 in fp16-ish
            data[r * rb + sb * 84 + 82] = 0;
            data[r * rb + sb * 84 + 83] = 0x3C;
        }
    }
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.013).sin() + 0.3).collect();
    let act = quant::quantize_act_k256(&x);
    let tiles = quant::repack_q2k_x8(&data, nrows, cols);

    // warmup + timing: single core, repeated passes over cache-resident tiles
    let mut out = vec![vec![0f32; 8]; 1];
    let iters = 300;
    let t0 = std::time::Instant::now();
    let mut acc = 0f32;
    for _ in 0..iters {
        for rg in 0..nrows / 8 {
            quant::gemm_q2k_x8_tile_scalar(&tiles, rg, cols, &[&act], &mut out);
            acc += out[0][0];
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let macs = (iters * nrows) as f64 * cols as f64;
    println!(
        "tiled 1tok: {:.1} GMAC/s/core ({:.1} GB/s weights) acc {acc:.1}",
        macs / 1e9 / dt,
        (rb * nrows * iters) as f64 / 1e9 / dt
    );
    // compare: row-wise kernel same data volume
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for r in 0..nrows {
            acc += quant::dot_q2k_q8k(&data[r * rb..(r + 1) * rb], &act);
        }
    }
    let dt1 = t0.elapsed().as_secs_f64();
    println!("rowwise 1tok: {:.1} GMAC/s/core acc {acc:.1}", macs / 1e9 / dt1);
}
