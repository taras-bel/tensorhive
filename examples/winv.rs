//! Width-invariance probe: does the batch path produce identical per-row
//! logits regardless of batch width? [t0,t1] row1 vs [t0,t1,t2,t3] row1.
//! If width-invariant -> batch internally consistent, divergence lives in
//! batch-vs-decode wiring. If not -> width-dependent behavior inside batch.

use tensorhive::engine::Engine;
use tensorhive::model::Model;

fn worst(a: &[f32], b: &[f32]) -> (f32, usize) {
    let mut w = 0f32;
    let mut wi = 0;
    for i in 0..a.len().min(b.len()) {
        let d = (a[i] - b[i]).abs();
        if d > w { w = d; wi = i; }
    }
    (w, wi)
}

fn bitexact(a: &[f32], b: &[f32]) -> usize {
    let mut n = 0;
    for i in 0..a.len().min(b.len()) {
        if a[i].to_bits() != b[i].to_bits() { n += 1; }
    }
    n
}

fn main() {
    unsafe {
        std::env::set_var("TENSORHIVE_NO_PREFILL_F16", "1");
        std::env::set_var("TENSORHIVE_ATTN", "batch");
        std::env::set_var("TENSORHIVE_NO_MMQ", "1");
    }
    let path = std::path::Path::new(r"D:\rust_projects\llm\data\models\qwen2.5-coder-7b-q4_k_m.gguf");
    if !path.exists() { eprintln!("model missing"); return; }
    let dev = match tensorhive::gpu::Device::parse("cuda") {
        Ok(d) => d,
        Err(e) => { eprintln!("no cuda: {e}"); return; }
    };
    let m = Model::open_device_shares(path, dev.clone(), 1.0, 0.82).unwrap();
    let toks: Vec<u32> = m.tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(2));
    let toks = &toks[..toks.len().min(8)];
    eprintln!("tokens: {:?}", toks);
    drop(m);

    // width 2 batch and width 4 batch on the same prefix, separate engines
    let run = |width: usize| -> Vec<Vec<f32>> {
        let m = Model::open_device_shares(path, dev.clone(), 1.0, 0.82).unwrap();
        let mut e = Engine::new(m, 256, false, 0).unwrap();
        e.set_cuda_graph(false);
        e.forward_batch_logits(&toks[..width]).unwrap()
    };
    let w2 = run(2);
    let w4 = run(4);
    let w8 = run(8.min(toks.len()));

    for row in 0..2 {
        let (w, wi) = worst(&w2[row], &w4[row]);
        let nb = bitexact(&w2[row], &w4[row]);
        println!("width2 vs width4 row{row}: worst={w:.6} @logit{wi} bitdiff-count={nb}");
    }
    for row in 0..2 {
        let (w, wi) = worst(&w2[row], &w8[row]);
        let nb = bitexact(&w2[row], &w8[row]);
        println!("width2 vs width8 row{row}: worst={w:.6} @logit{wi} bitdiff-count={nb}");
    }
    // sanity: same width rerun must be bitwise identical (determinism check)
    let w2b = run(2);
    let nb = bitexact(&w2[1], &w2b[1]);
    println!("width2 rerun determinism row1: bitdiff-count={nb}");
}
