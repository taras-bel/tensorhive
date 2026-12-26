//! Position-profile probe: does the batch-vs-sequential divergence grow with
//! in-batch position (causality leak signature) or stay flat (noise/wiring)?
//! forward_batch_logits gives logits after every token of one batch pass;
//! sequential loop gives the same positions one decode step at a time.

use tensorhive::engine::Engine;
use tensorhive::model::Model;

fn worst(a: &[f32], b: &[f32]) -> f32 {
    let mut w = 0f32;
    for i in 0..a.len().min(b.len()) {
        w = w.max((a[i] - b[i]).abs());
    }
    w
}

fn main() {
    unsafe {
        std::env::set_var("TENSORHIVE_NO_PREFILL_F16", "1");
        std::env::set_var("TENSORHIVE_ATTN", std::env::var("PFATTN").unwrap_or_else(|_| "batch".into()));
        std::env::set_var("TENSORHIVE_NO_MMQ", "1");
    }
    let path = std::path::Path::new(r"D:\rust_projects\llm\data\models\qwen2.5-coder-7b-q4_k_m.gguf");
    if !path.exists() {
        eprintln!("model missing");
        return;
    }
    let dev = match tensorhive::gpu::Device::parse("cuda") {
        Ok(d) => d,
        Err(e) => { eprintln!("no cuda: {e}"); return; }
    };
    let m1 = Model::open_device_shares(path, dev.clone(), 1.0, 0.82).unwrap();
    let m2 = Model::open_device_shares(path, dev, 1.0, 0.82).unwrap();
    let toks: Vec<u32> = m1.tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(3));
    let n = toks.len().min(48);
    let toks = &toks[..n];
    eprintln!("prompt tokens: {n}");

    let mut seq = Engine::new(m1, 256, false, 0).unwrap();
    seq.set_cuda_graph(false);
    let mut seqlogits: Vec<Vec<f32>> = Vec::new();
    for &t in toks {
        let l = seq.forward(t).unwrap();
        seqlogits.push(l);
    }

    let mut bat = Engine::new(m2, 256, false, 0).unwrap();
    bat.set_cuda_graph(false);
    let all = bat.forward_batch_logits(toks).unwrap();
    eprintln!("pos : worst-diff-at-this-position");
    for i in 0..n {
        let mark = if i < 4 || i % 8 == 0 || i == n - 1 { "*" } else { " " };
        if mark == "*" || i < 6 {
            println!("pos {i:3}: {:.6}", worst(&seqlogits[i], &all[i]));
        }
    }
}
