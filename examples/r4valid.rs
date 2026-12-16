// Numeric validation: rows4 must match four independent row dots bit-close.
fn main() {
    let cols = 6144usize;
    let rowb = 2016usize;
    let mut rng = 0x12345678u32;
    let mut next = || { rng = rng.wrapping_mul(1103515245).wrapping_add(12345); (rng >> 16) as u8 };
    let w: Vec<u8> = (0..4 * rowb).map(|_| next()).collect();
    let h: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();
    let q8h = tensorhive::quant::quantize_act_k256(&h);
    let singles: Vec<f32> = (0..4).map(|t| {
        tensorhive::quant::dot_q2k_q8k(&w[t * rowb..(t + 1) * rowb], &q8h)
    }).collect();
    let out = tensorhive::quant::dot_q2k_q8k_rows4([
        &w[0..rowb], &w[rowb..2 * rowb], &w[2 * rowb..3 * rowb], &w[3 * rowb..4 * rowb],
    ], &q8h);
    let mut maxdiff = 0f32;
    for t in 0..4 {
        let d = (out[t] - singles[t]).abs();
        let rel = d / singles[t].abs().max(1e-6);
        maxdiff = maxdiff.max(rel);
        println!("row {t}: single {:.6} rows4 {:.6} rel {:.2e}", singles[t], out[t], rel);
    }
    println!("{}", if maxdiff < 1e-3 { "R4VALID-OK" } else { "R4VALID-FAIL" });
}
