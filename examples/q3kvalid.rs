// Validation: tiled q3_K GEMM vs per-row dot_q3k_q8k reference.
use tensorhive::quant::{dot_q3k_q8k, quantize_act_k256, Q8ActK};
use tensorhive::tiled::*;

fn make_q3k_row(nsb: usize, seed: u32) -> Vec<u8> {
    let mut v = vec![0u8; nsb * 110];
    let mut s = seed;
    let mut rnd = || {
        s = s.wrapping_mul(1103515245).wrapping_add(12345);
        (s >> 16) as u8
    };
    for b in v.iter_mut() {
        *b = rnd();
    }
    for blk in 0..nsb {
        // modest positive scales for fp sanity: bytes 96..108 small values ok as-is
        v[blk * 110 + 108] = 0x00;
        v[blk * 110 + 109] = 0x3C; // d = 1.0 fp16
    }
    v
}

fn main() {
    let k = 16384usize; // down inner dim
    let nsb = k / 256;
    let nrows = 64usize;
    let ntoks = 32usize;

    let rows: Vec<Vec<u8>> = (0..nrows).map(|r| make_q3k_row(nsb, 1000 + r as u32)).collect();
    let mut seed = 7u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        ((seed >> 16) as i32 % 2000 - 1000) as f32 / 1000.0
    };
    let toks: Vec<Vec<f32>> = (0..ntoks).map(|_| (0..k).map(|_| rnd()).collect()).collect();
    let q8: Vec<Q8ActK> = toks.iter().map(|t| quantize_act_k256(t)).collect();
    let act_refs: Vec<&Q8ActK> = q8.iter().collect();
    let at = ActTiles::build(&act_refs, k);

    // tiled gemm over the 64 rows
    let mut out = vec![0f32; ntoks * nrows]; // out[t*stride + r], stride = nrows
    let row_bytes = nsb * 110;
    // concat rows contiguously like a real matrix
    let mut wall = Vec::new();
    for r in &rows {
        wall.extend_from_slice(r);
    }
    unsafe {
        gemm_tiled_sh(wall.as_ptr(), row_bytes, 0, nrows, &at, out.as_mut_ptr(), nrows, true);
    }

    let mut max_rel = 0f32;
    let mut max_abs = 0f32;
    let mut n_bad = 0;
    for r in 0..nrows {
        for t in 0..ntoks {
            let refr = dot_q3k_q8k(&rows[r], &q8[t]);
            let got = out[t * nrows + r];
            let abs = (refr - got).abs();
            let rel = abs / refr.abs().max(1e-6);
            max_rel = max_rel.max(rel);
            max_abs = max_abs.max(abs);
            if rel > 1e-2 && abs > 1e-2 {
                n_bad += 1;
                if n_bad < 4 {
                    println!("  r{r} t{t}: ref {refr} got {got}");
                }
            }
        }
    }
    println!("q3k tiled validation: max_rel {max_rel:.3e} max_abs {max_abs:.3e} bad {n_bad}/{}", nrows * ntoks);
    if n_bad == 0 {
        println!("PASS");
    } else {
        println!("FAIL");
    }
}
