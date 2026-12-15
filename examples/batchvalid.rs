// Validate batched prefill numerics vs sequential: greedy logits must match closely.
fn main() {
    let path = std::env::args().nth(1).expect("usage: batchvalid <gguf>");
    let model = tensorhive::model::Model::open_device_shares(
        std::path::Path::new(&path),
        tensorhive::gpu::Device::parse("cuda").unwrap(),
        0.0, 0.0,
    ).expect("model");
    let prompt = "The capital of France is";
    let ids = model.tok.encode(prompt);
    println!("prompt tokens: {}", ids.len());
    // sequential reference
    let mut eng = tensorhive::engine::Engine::new(
        tensorhive::model::Model::open_device_shares(std::path::Path::new(&path), tensorhive::gpu::Device::parse("cuda").unwrap(), 0.0, 0.0).unwrap(),
        512, false, 0,
    ).expect("engine");
    let mut seq_logits = Vec::new();
    for &t in &ids {
        seq_logits = eng.forward(t).expect("fwd");
    }
    // batched
    std::env::set_var("TENSORHIVE_BATCH_FORCE", "1");
    let mut eng2 = tensorhive::engine::Engine::new(
        tensorhive::model::Model::open_device_shares(std::path::Path::new(&path), tensorhive::gpu::Device::parse("cuda").unwrap(), 0.0, 0.0).unwrap(),
        512, false, 0,
    ).expect("engine2");
    let bat_logits = eng2.prefill_batched(&ids).expect("batch");
    // compare
    let n = seq_logits.len().min(bat_logits.len());
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    let mut argmax_match = true;
    for i in 0..n {
        let a = seq_logits[i];
        let b = bat_logits[i];
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        if a.abs() > 1e-3 { max_rel = max_rel.max(d / a.abs()); }
    }
    let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|x| x.0).unwrap_or(0);
    let (a1, a2) = (am(&seq_logits), am(&bat_logits));
    argmax_match = a1 == a2;
    println!("logits len {} vs {} | max_abs {:.3e} max_rel {:.3e} | argmax {} vs {} match {}",
        seq_logits.len(), bat_logits.len(), max_abs, max_rel, a1, a2, argmax_match);
    // top-5 comparison
    let top = |v: &[f32]| {
        let mut o: Vec<usize> = (0..v.len()).collect();
        o.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap());
        o[..5].to_vec()
    };
    println!("seq top5: {:?}\nbatch top5: {:?}", top(&seq_logits), top(&bat_logits));
}
