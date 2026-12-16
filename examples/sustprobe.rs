// Sustained-bandwidth probe: does 30 seconds of continuous expert-shaped
// streaming hold the burst numbers, or does the laptop's power/thermal
// management clamp memory throughput? Production decode is sustained; the
// probes that measured 60+ GB/s were bursts. Prints per-second bandwidth.
use std::time::Instant;
use tensorhive::quant;

const COLS: usize = 6144;
const FFN: usize = 16384;

fn main() {
    let rb_gu = quant::nbytes(quant::GGML_TYPE_Q2_K, COLS).unwrap();
    let rb_dn = quant::nbytes(quant::GGML_TYPE_Q3_K, FFN).unwrap();
    let gate = vec![7u8; rb_gu * FFN];
    let up = vec![9u8; rb_gu * FFN];
    let down = vec![5u8; rb_dn * 6144];
    let x = vec![0.013f32; COLS];
    let q8h = quant::quantize_act_k256(&x);
    let total = 2 * gate.len() + down.len();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(24).build().unwrap();

    let rowdot = |m: &[u8], rb: usize, r: usize, q2: bool, act: &quant::Q8ActK| -> f32 {
        let row = &m[r * rb..(r + 1) * rb];
        if q2 { quant::dot_q2k_q8k(row, act) } else { quant::dot_q3k_q8k(row, act) }
    };

    println!("sustained expert streaming, 1s windows for 20s:");
    let start = Instant::now();
    let mut win_start = Instant::now();
    let mut win_bytes = 0usize;
    let mut acc = 0f32;
    pool.install(|| {
        use rayon::prelude::*;
        while start.elapsed().as_secs() < 20 {
            let mut acts = vec![0f32; FFN];
            let acts_ptr = acts.as_mut_ptr() as usize;
            const RC: usize = 128;
            (0..FFN.div_ceil(RC)).into_par_iter().for_each(|c| {
                let r0 = c * RC;
                let r1 = (r0 + RC).min(FFN);
                for r in r0..r1 {
                    let g = rowdot(&gate, rb_gu, r, true, &q8h);
                    let u = rowdot(&up, rb_gu, r, true, &q8h);
                    unsafe { (acts_ptr as *mut f32).add(r).write(g / (1.0 + (-g).exp()) * u) };
                }
            });
            let q8a = quant::quantize_act_k256(&acts);
            let mut outs = vec![0f32; 6144];
            let outs_ptr = outs.as_mut_ptr() as usize;
            (0..6144usize.div_ceil(RC)).into_par_iter().for_each(|c| {
                let r0 = c * RC;
                let r1 = (r0 + RC).min(6144);
                for r in r0..r1 {
                    let v = rowdot(&down, rb_dn, r, false, &q8a);
                    unsafe { (outs_ptr as *mut f32).add(r).write(v) };
                }
            });
            acc += outs[0];
            win_bytes += total;
            if win_start.elapsed().as_secs() >= 1 {
                let dt = win_start.elapsed().as_secs_f64();
                println!("  t+{:>2}s: {:.1} GB/s", start.elapsed().as_secs(), win_bytes as f64 / 1e9 / dt);
                win_bytes = 0;
                win_start = Instant::now();
            }
        }
    });
    std::hint::black_box(acc);
}
