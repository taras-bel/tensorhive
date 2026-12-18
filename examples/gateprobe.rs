// What are typical top-2 gate-probability sums? If sum(p1,p2) ~ 1.0 the
// renorm is a no-op; if ~0.3 raw-vs-normed weights differ hugely and any
// bit-identical rawprobe output implies a build/staleness bug.
use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::RefFwd;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    println!("expert_weights_norm={} scale={} n_expert_used={} n_expert={}",
        model.cfg.expert_weights_norm, model.cfg.expert_weights_scale,
        model.cfg.n_expert_used, model.cfg.n_expert);
    // probe z: embedding of a common token, scaled arbitrarily
    let emb = model.embedding(ids_of(&model)).unwrap_or_else(|_| vec![0.1f32; model.cfg.n_embd]);
    for l in [0usize, 10, 27, 55] {
        let (probs, order) = RefFwd::new(model.clone(), 4).route(l, &emb);
        let s2: f32 = order.iter().take(2).map(|&e| probs[e]).sum();
        let sall: f32 = probs.iter().sum();
        println!("layer {l}: p1={:.4} p2={:.4} sum2={:.4} sumall={:.6} order0={} probs={:?}",
            probs[order[0]], probs[order[1]], s2, sall, order[0],
            probs.iter().map(|p| format!("{p:.3}")).collect::<Vec<_>>());
    }
}

fn ids_of(m: &Model) -> u32 {
    m.bos_token().unwrap_or(1)
}
