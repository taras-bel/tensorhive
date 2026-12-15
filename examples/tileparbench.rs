// Production-pattern parallel bench of the tiled q2_K GEMM: real expert
// weights streamed from RAM/mmap, rayon flat parallelism over (expert,
// row-chunk-64) exactly as moe_ffn_batch does. Measures achievable
// machine-wide GMAC/s for the MoE batch compute in isolation.

use tensorhive::model::Model;
use tensorhive::quant;
use tensorhive::tiled;

fn main() {
    let path = std::env::args().nth(1).expect("usage: tileparbench <model.gguf> [nexpert] [ntok]");
    let model = std::sync::Arc::new(Model::open(&std::path::PathBuf::from(path)).expect("open"));
    let nexp: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let ntok: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(64);
    let embd = 6144usize;
    let ffn = 16384usize;

    let mut experts = Vec::new();
    for i in 0..nexp {
        let l = i % 8;
        let e = i / 8 % 8;
        let zw = tensorhive::tier::ExpertWeightsZc::load(&model.clone(), l, e).expect("load");
        experts.push(zw);
    }
    let total_bytes: usize = experts.iter().map(|z| z.gate.len + z.up.len + z.down.len).sum();
    println!("loaded {} experts, {:.2} GB total, ntok {}", nexp, total_bytes as f64 / 1e9, ntok);

    // activations: ntok random tokens quantized once
    let mut seed = 7u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        ((seed >> 16) as i32 % 2000 - 1000) as f32 / 1000.0
    };
    let toks: Vec<Vec<f32>> = (0..ntok).map(|_| (0..ffn).map(|_| rnd()).collect()).collect();
    let q8: Vec<quant::Q8ActK> = toks.iter().map(|t| quant::quantize_act_k256(t)).collect();
    let act_refs: Vec<&quant::Q8ActK> = q8.iter().collect();

    // shared tiles per expert (same input for gate/up in production)
    let atiles: Vec<Box<tiled::ActTiles>> = (0..nexp)
        .map(|_| tiled::ActTiles::build(&act_refs, ffn))
        .collect();

    use rayon::prelude::*;
    const ROWCHUNK: usize = 128;
    let rows_total = embd; let kdim = ffn; let nchunk = rows_total / ROWCHUNK;

    // warm pass (page-in) then timed passes
    for pass in 0..40 {
        let t0 = std::time::Instant::now();
        (0..nexp * nchunk).into_par_iter().for_each(|ci| {
            let (ei, c) = (ci / nchunk, ci % nchunk);
            let zw = &experts[ei];
            let at = &atiles[ei];
            let r0 = c * ROWCHUNK;
            let r1 = r0 + ROWCHUNK;
            let mut out = vec![0f32; ntok * ROWCHUNK];
            let rb = quant::nbytes(zw.down.dtype, kdim).unwrap_or(0);
            unsafe {
                tiled::gemm_q2k_tiled_sh(zw.down.data_slice().as_ptr(), rb, r0, r1, at, out.as_mut_ptr(), ROWCHUNK);
            }
            // consume output so it isn't optimized away
            let s: f32 = out.iter().take(8).sum();
            if s == 12345.0 {
                println!("impossible {s}");
            }
        });
        let sec = t0.elapsed().as_secs_f64();
        // gate+up: 2 matrices x ntok x ffn x embd per expert
        let macs = nexp as f64 * ntok as f64 * rows_total as f64 * kdim as f64;
        println!(
            "pass {}: {:.1} ms -> machine {:.0} GMAC/s (per-core {:.1})",
            pass,
            sec * 1e3,
            macs / sec / 1e9,
            macs / sec / 1e9 / 24.0
        );
    }
}
