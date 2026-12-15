use tensorhive::model::Model;
use tensorhive::quant;

fn main() {
    let path = std::env::args().nth(1).expect("usage: expertbench <model.gguf>");
    let model = Model::open(&std::path::PathBuf::from(path)).expect("open");
    let (dt, cols, rows, bytes) = model
        .expert_matrix_raw("blk.0.ffn_gate_exps.weight", 0)
        .expect("expert");
    println!("dtype {dt} rows {rows} cols {cols} bytes {:.1} MB", bytes.len() as f64 / 1e6);
    let rb = quant::nbytes(dt, cols).unwrap();
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.0007).sin() * 0.8 + 0.05).collect();

    // correctness: new int kernel vs f32 dequant reference on a few rows
    let actk = quant::quantize_act_k256(&x);
    let mut max_rel = 0f32;
    let mut max_abs = 0f32;
    for r in [0usize, 100, 5000, 16383] {
        let row = &bytes[r * rb..(r + 1) * rb];
        let fast = quant::dot_q2k_q8k(row, &actk);
        // reference: dequant row to f32, dot with original x
        // simpler reference: use the float dot_buf which dequantizes internally
        let mut buf = vec![0f32; 256];
        let refr = quant::dot_buf(dt, row, &x, &mut buf).unwrap();
        let rel = ((fast - refr) / refr.abs().max(1e-6)).abs();
        max_rel = max_rel.max(rel);
        max_abs = max_abs.max((fast - refr).abs());
        println!("row {r}: fast {fast:.4} ref {refr:.4} rel {rel:.4}");
    }
    println!("max rel err {max_rel:.4} max abs {max_abs:.4}");

    // speed: hot passes over the 33MB matrix
    let t0 = std::time::Instant::now();
    let iters = 6;
    let mut acc = 0f32;
    for _ in 0..iters {
        for r in 0..rows {
            acc += quant::dot_q2k_q8k(&bytes[r * rb..(r + 1) * rb], &actk);
        }
    }
    let dt_ = t0.elapsed().as_secs_f64();
    let total = rb * rows;
    println!("1thread NEW: {:.1} GB/s acc {acc:.3}", (total * iters) as f64 / 1e9 / dt_);

    use rayon::prelude::*;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        let s: f32 = (0..rows)
            .into_par_iter()
            .map(|r| quant::dot_q2k_q8k(&bytes[r * rb..(r + 1) * rb], &actk))
            .sum();
        acc += s;
    }
    let dt_ = t0.elapsed().as_secs_f64();
    println!("rayon-par NEW: {:.1} GB/s acc {acc:.3}", (total * iters) as f64 / 1e9 / dt_);
}
