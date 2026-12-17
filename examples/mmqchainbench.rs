// Times the full expert chain at production shapes: quantize, gate/up q2k MMQ,
// silu, down-quantize, down q3k MMQ, scatter — plus each stage separately.
// Answers: where does the chain time go vs the 21 TMAC/s isolated bench.
use std::time::Instant;
fn main() {
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) if c.device_ready() => c,
        _ => { println!("no cuda"); return; }
    };
    // production shapes
    let embd = 6144usize;
    let effn = 16384usize;
    let w = 512usize; // width per expert at chunk 2048
    // weights: random-ish bytes at exact q2k/q3k sizes
    let q2k_rb = tensorhive::quant::nbytes(tensorhive::quant::GGML_TYPE_Q2_K, embd).unwrap();
    let q2k_down_rb = tensorhive::quant::nbytes(tensorhive::quant::GGML_TYPE_Q3_K, effn).unwrap();
    let gate_host = vec![0x5au8; q2k_rb * effn];
    let up_host = vec![0x5au8; q2k_rb * effn];
    let down_host = vec![0x5au8; q2k_down_rb * embd];
    let norm_host = vec![1f32; w * embd];
    let g = cu.alloc_buf(gate_host.len()).unwrap();
    let u = cu.alloc_buf(up_host.len()).unwrap();
    let dn = cu.alloc_buf(down_host.len()).unwrap();
    let norm = cu.alloc_buf(norm_host.len() * 4).unwrap();
    let gv = cu.alloc_buf(w * effn * 4).unwrap();
    let uv = cu.alloc_buf(w * effn * 4).unwrap();
    let av = cu.alloc_buf(w * effn * 4).unwrap();
    let dv = cu.alloc_buf(w * embd * 4).unwrap();
    let ff = cu.alloc_buf(w * embd * 4).unwrap();
    let mmq_cols = embd.max(effn);
    let yqsz = ((mmq_cols + 511) & !511) / 128 * (w + 32) * 144;
    let yq = cu.alloc_buf(yqsz).unwrap();
    assert!(cu.upload_async_dev(g.ptr(), &gate_host));
    assert!(cu.upload_async_dev(u.ptr(), &up_host));
    assert!(cu.upload_async_dev(dn.ptr(), &down_host));
    assert!(cu.upload_async_dev(norm.ptr(), unsafe { std::slice::from_raw_parts(norm_host.as_ptr() as *const u8, norm_host.len() * 4) }));
    cu.sync_dev();

    // warmup
    for _ in 0..2 {
        let okq = cu.mmq_quantize_d2s6(norm.ptr(), std::ptr::null_mut(), yq.ptr(), embd, w, embd);
        let g1 = okq && cu.mmq_q2k(g.ptr(), yq.ptr(), gv.ptr(), effn, embd, w);
        let g2 = g1 && cu.mmq_q2k(u.ptr(), yq.ptr(), uv.ptr(), effn, embd, w);
        let s3 = g2 && cu.silu_mul_batch(&gv, &uv, &av, effn, w);
        let okq2 = s3 && cu.mmq_quantize_d4(av.ptr(), std::ptr::null_mut(), yq.ptr(), effn, w, effn);
        let s4 = okq2 && cu.mmq_q3k(dn.ptr(), yq.ptr(), dv.ptr(), embd, effn, w);
        let _ = s4;
    }
    cu.sync_dev();

    // per-stage timing with events
    let stages: Vec<(&str, Box<dyn Fn() -> bool>)> = vec![
        ("quant-d2s6", Box::new(|| cu.mmq_quantize_d2s6(norm.ptr(), std::ptr::null_mut(), yq.ptr(), embd, w, embd))),
        ("gate-q2k  ", Box::new(|| cu.mmq_q2k(g.ptr(), yq.ptr(), gv.ptr(), effn, embd, w))),
        ("up-q2k    ", Box::new(|| cu.mmq_q2k(u.ptr(), yq.ptr(), uv.ptr(), effn, embd, w))),
        ("silu      ", Box::new(|| cu.silu_mul_batch(&gv, &uv, &av, effn, w))),
        ("quant-d4  ", Box::new(|| cu.mmq_quantize_d4(av.ptr(), std::ptr::null_mut(), yq.ptr(), effn, w, effn))),
        ("down-q3k  ", Box::new(|| cu.mmq_q3k(dn.ptr(), yq.ptr(), dv.ptr(), embd, effn, w))),
    ];
    let reps = 20;
    for (name, f) in &stages {
        // warmup once
        f();
        cu.sync_dev();
        let t0 = Instant::now();
        for _ in 0..reps { f(); }
        cu.sync_dev();
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        println!("{name}: {:.3} ms", ms);
    }
    // full chain
    let t0 = Instant::now();
    for _ in 0..reps {
        let okq = cu.mmq_quantize_d2s6(norm.ptr(), std::ptr::null_mut(), yq.ptr(), embd, w, embd);
        let g1 = okq && cu.mmq_q2k(g.ptr(), yq.ptr(), gv.ptr(), effn, embd, w);
        let g2 = g1 && cu.mmq_q2k(u.ptr(), yq.ptr(), uv.ptr(), effn, embd, w);
        let s3 = g2 && cu.silu_mul_batch(&gv, &uv, &av, effn, w);
        let okq2 = s3 && cu.mmq_quantize_d4(av.ptr(), std::ptr::null_mut(), yq.ptr(), effn, w, effn);
        let s4 = okq2 && cu.mmq_q3k(dn.ptr(), yq.ptr(), dv.ptr(), embd, effn, w);
        if !s4 { break; }
    }
    cu.sync_dev();
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    // MACs per chain: 3 x embd x effn x w
    let macs = 3.0 * embd as f64 * effn as f64 * w as f64 / 1e12;
    println!("full-chain: {:.3} ms = {:.1} TMAC/s ({:.3} TMAC)", ms, macs / (ms / 1000.0), macs);
}
