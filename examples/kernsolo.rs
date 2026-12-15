// Pure microkernel throughput: L1-resident tiles, no unpack, single core.
use std::time::Instant;
use tensorhive::tiled::*;

fn main() {
    let mut ws = WsTiled::new();
    // fill weight tile with noise
    let mut seed = 3u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        (seed >> 16) as u8
    };
    for b in ws.q0.iter_mut() {
        *b = rnd() % 40;
    }
    for d in ws.d0.iter_mut() {
        *d = 0.5;
    }
    for d in ws.dmin0.iter_mut() {
        *d = 0.25;
    }
    for m in ws.wmins.iter_mut() {
        *m = 4;
    }
    // activations: ntok padded rows in ActTiles layout — craft manually
    let ntok = 64usize;
    let k = 6144usize;
    let mut acts = Vec::new();
    for _ in 0..ntok {
        let mut v = vec![0f32; k];
        for x in v.iter_mut() {
            *x = (rnd() as f32 - 128.0) / 128.0;
        }
        acts.push(v);
    }
    let q8: Vec<tensorhive::quant::Q8ActK> = acts.iter().map(|t| tensorhive::quant::quantize_act_k256(t)).collect();
    let refs: Vec<&tensorhive::quant::Q8ActK> = q8.iter().collect();
    let at = ActTiles::build(&refs, k);

    let npad = (ntok + MICRO - 1) & !(MICRO - 1);
    let nsb = k / TILE_K;
    // rows in tile: 64 (one row-chunk)
    let nrows = 64usize;
    let mut acc = vec![0f32; MAXT * 64];
    let accp = acc.as_mut_ptr();

    // warm
    unsafe {
        for kblk in 0..nsb {
            let q1base = at.q.as_ptr().add(kblk * TILE_K);
            let bsbase = at.bsums.as_ptr().add(kblk * 16 * MAXT);
            let d1base = at.d.as_ptr().add(kblk * MAXT);
            for j0 in (0..npad).step_by(MICRO) {
                for i0 in (0..nrows).step_by(MICRO) {
                    microtile_q2k_vnni(&ws, q1base, k, bsbase, d1base, i0, j0, accp, MAXT, ntok);
                }
            }
        }
    }
    let iters = 200;
    let t0 = Instant::now();
    unsafe {
        for _ in 0..iters {
            for kblk in 0..nsb {
                let q1base = at.q.as_ptr().add(kblk * TILE_K);
                let bsbase = at.bsums.as_ptr().add(kblk * 16 * MAXT);
                let d1base = at.d.as_ptr().add(kblk * MAXT);
                for j0 in (0..npad).step_by(MICRO) {
                    for i0 in (0..nrows).step_by(MICRO) {
                        microtile_q2k_vnni(&ws, q1base, k, bsbase, d1base, i0, j0, accp, MAXT, ntok);
                    }
                }
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let macs = iters as f64 * nrows as f64 * ntok as f64 * k as f64;
    println!("pure vnni kernel single-core: {:.1} GMAC/s ({:.2} ms/iter)", macs / dt / 1e9, dt * 1000.0 / iters as f64);
    println!("sink {}", acc[123]);
}
