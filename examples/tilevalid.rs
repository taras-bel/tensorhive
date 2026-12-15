// Validation + throughput bench for the tiled q2_K GEMM port.
// 1. correctness: tiled microkernel vs per-row dot_q2k_q8k reference
// 2. throughput: single-core GMAC/s of the tiled path vs vec_dot baseline

use tensorhive::quant::{dot_q2k_q8k, quantize_act_k256, Q8ActK};
use tensorhive::tiled::*;

fn make_q2k_row(nsb: usize, seed: u32) -> Vec<u8> {
    let mut v = vec![0u8; nsb * 84];
    let mut s = seed;
    let mut rnd = || {
        s = s.wrapping_mul(1103515245).wrapping_add(12345);
        (s >> 16) as u8
    };
    for b in v.iter_mut() {
        *b = rnd().wrapping_add(1);
    }
    // keep scales/mins modest so fp stays sane
    for blk in 0..nsb {
        for i in 0..16 {
            let sc = (rnd() % 15) + 1;
            let mn = rnd() % 15;
            v[blk * 84 + i] = sc | (mn << 4);
        }
        // d, dmin as fp16 ~ small values
        v[blk * 84 + 80] = 0x00;
        v[blk * 84 + 81] = 0x3C; // 1.0
        v[blk * 84 + 82] = 0x00;
        v[blk * 84 + 83] = 0x38; // 0.5
    }
    v
}

fn main() {
    let k = 6144usize; // gate/up inner dim
    let nsb = k / 256;
    let nrows = 64usize;
    let ntoks = 32usize;

    // weights: nrows rows of k inputs
    let rows: Vec<Vec<u8>> = (0..nrows).map(|r| make_q2k_row(nsb, 1000 + r as u32)).collect();
    // activations: random f32 tokens quantized
    let mut seed = 7u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        ((seed >> 16) as i32 % 2000 - 1000) as f32 / 1000.0
    };
    let toks: Vec<Vec<f32>> = (0..ntoks)
        .map(|_| (0..k).map(|_| rnd()).collect())
        .collect();
    let q8: Vec<Q8ActK> = toks.iter().map(|t| quantize_act_k256(t)).collect();

    // reference: per-row vec_dot for token 0
    let mut max_rel = 0f32;
    let mut max_abs = 0f32;
    // tiled: full gemm over all K slabs
    let mut ws = WsTiled::new();
    let act_refs: Vec<&Q8ActK> = q8.iter().collect();

    // zero acc
    for v in ws.acc.iter_mut() {
        *v = 0.0;
    }
    let accp = ws.acc.as_mut_ptr();
    for kblk in 0..nsb {
        // unpack weight rows for this slab
        let slab_rows: Vec<&[u8]> = rows
            .iter()
            .map(|r| &r[kblk * 84..(kblk + 1) * 84])
            .collect();
        unpack_q2k_tile(&slab_rows, &mut ws);
        unpack_q8_tile(&act_refs, kblk, &mut ws);
        // microtiles: 4 row bands x 2 col bands (32 tokens)
        for i0 in (0..nrows).step_by(MICRO) {
            for j0 in (0..ntoks).step_by(MICRO) {
                unsafe {
                    microtile_q2k_avx2(microtile_q2k_avx2(&ws, ws.q1.as_ptr(), TILE_K, ws.bsums.as_ptr(), ws.d1.as_ptr(), i0, j0, accp, MAXT);ws, ws.q1.as_ptr(), TILE_K, ws.bsums.as_ptr(), ws.d1.as_ptr(), i0, j0, accp, MAXT, 256);
                }
            }
        }
    }

    // compare against reference for a few (row, token) pairs
    let mut nbad = 0;
    for r in [0usize, 1, 17, 33, 63] {
        for t in [0usize, 1, 15, 16, 31] {
            let refv = dot_q2k_q8k(&rows[r], &q8[t]);
            let got = ws.acc[r * MAXT + t];
            let abs = (refv - got).abs();
            let rel = abs / refv.abs().max(1e-9);
            if rel > max_rel {
                max_rel = rel;
            }
            if abs > max_abs {
                max_abs = abs;
            }
            if rel > 1e-3 && abs > 1e-3 {
                nbad += 1;
                println!("MISMATCH r{r} t{t}: ref {refv} vs tiled {got} rel {rel:.2e}");
            }
        }
    }
    println!("validation: max_rel {max_rel:.3e} max_abs {max_abs:.3e} bad {nbad}/25");

    // throughput: full tiled gemm repeated
    let iters = 200;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for v in ws.acc.iter_mut() {
            *v = 0.0;
        }
        let accp = ws.acc.as_mut_ptr();
        for kblk in 0..nsb {
            let slab_rows: Vec<&[u8]> = rows
                .iter()
                .map(|r| &r[kblk * 84..(kblk + 1) * 84])
                .collect();
            unpack_q2k_tile(&slab_rows, &mut ws);
            unpack_q8_tile(&act_refs, kblk, &mut ws);
            for i0 in (0..nrows).step_by(MICRO) {
                for j0 in (0..ntoks).step_by(MICRO) {
                    unsafe {
                        microtile_q2k_avx2(microtile_q2k_avx2(&ws, ws.q1.as_ptr(), TILE_K, ws.bsums.as_ptr(), ws.d1.as_ptr(), i0, j0, accp, MAXT);ws, ws.q1.as_ptr(), TILE_K, ws.bsums.as_ptr(), ws.d1.as_ptr(), i0, j0, accp, MAXT, 256);
                    }
                }
            }
        }
    }
    let sec = t0.elapsed().as_secs_f64();
    let macs = nrows as f64 * ntoks as f64 * k as f64 * iters as f64;
    println!(
        "tiled single-core: {:.1} GMAC/s ({:.1} ms/iter for {}x{}x{})",
        macs / sec / 1e9,
        sec * 1e3 / iters as f64,
        nrows,
        ntoks,
        k
    );

    // vec_dot baseline for comparison: same total macs, per-row dots
    let t0 = std::time::Instant::now();
    let mut sink = 0f32;
    for _ in 0..iters {
        for r in rows.iter() {
            for act in q8.iter().take(8) {
                sink += dot_q2k_q8k(r, act);
            }
        }
    }
    let sec = t0.elapsed().as_secs_f64();
    let macs = nrows as f64 * 8.0 * k as f64 * iters as f64;
    println!(
        "vecdot single-core: {:.1} GMAC/s (sink {})",
        macs / sec / 1e9,
        sink
    );
}
