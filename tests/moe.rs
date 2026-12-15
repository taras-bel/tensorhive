// Integration test: build a tiny synthetic MoE GGUF and run the engine.
// Verifies the MoE router, expert tier cache and int8 KV path end-to-end.

use tensorhive::engine::Engine;
use tensorhive::model::Model;
use tensorhive::sample::GenParams;

struct W {
    buf: Vec<u8>,
}

impl W {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn bool(&mut self, v: bool) {
        self.buf.push(v as u8);
    }
    fn string(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
    }
    fn key(&mut self, k: &str, ty: u32) {
        self.string(k);
        self.u32(ty);
    }
    fn kv_u32(&mut self, k: &str, v: u32) {
        self.key(k, 4);
        self.u32(v);
    }
    fn kv_f32(&mut self, k: &str, v: f32) {
        self.key(k, 6);
        self.f32(v);
    }
    fn kv_str(&mut self, k: &str, v: &str) {
        self.key(k, 8);
        self.string(v);
    }
    fn kv_bool(&mut self, k: &str, v: bool) {
        self.key(k, 7);
        self.bool(v);
    }
    fn kv_str_array(&mut self, k: &str, vals: &[&str]) {
        self.key(k, 9);
        self.u32(8);
        self.u64(vals.len() as u64);
        for s in vals {
            self.string(s);
        }
    }
    fn kv_f32_array(&mut self, k: &str, vals: &[f32]) {
        self.key(k, 9);
        self.u32(6);
        self.u64(vals.len() as u64);
        for v in vals {
            self.f32(*v);
        }
    }
}

struct T {
    name: &'static str,
    dims: Vec<u64>,
}

fn build_model() -> Vec<u8> {
    let embd = 8usize;
    let ffn = 16usize;
    let vocab = 8usize;
    let experts = 4usize;
    let tensors = vec![
        T { name: "token_embd.weight", dims: vec![embd as u64, vocab as u64] },
        T { name: "output_norm.weight", dims: vec![embd as u64] },
        T { name: "output.weight", dims: vec![embd as u64, vocab as u64] },
        T { name: "blk.0.attn_norm.weight", dims: vec![embd as u64] },
        T { name: "blk.0.attn_q.weight", dims: vec![embd as u64, embd as u64] },
        T { name: "blk.0.attn_k.weight", dims: vec![embd as u64, embd as u64] },
        T { name: "blk.0.attn_v.weight", dims: vec![embd as u64, embd as u64] },
        T { name: "blk.0.attn_output.weight", dims: vec![embd as u64, embd as u64] },
        T { name: "blk.0.ffn_norm.weight", dims: vec![embd as u64] },
        T { name: "blk.0.ffn_gate_inp.weight", dims: vec![embd as u64, experts as u64] },
        T { name: "blk.0.ffn_gate_exps.weight", dims: vec![embd as u64, ffn as u64, experts as u64] },
        T { name: "blk.0.ffn_up_exps.weight", dims: vec![embd as u64, ffn as u64, experts as u64] },
        T { name: "blk.0.ffn_down_exps.weight", dims: vec![ffn as u64, embd as u64, experts as u64] },
    ];
    let mut w = W::new();
    w.u32(0x4655_4747);
    w.u32(3);
    w.u64(tensors.len() as u64);
    w.u64(17);
    w.kv_str("general.architecture", "llama");
    w.kv_u32("llama.block_count", 1);
    w.kv_u32("llama.embedding_length", embd as u32);
    w.kv_u32("llama.attention.head_count", 2);
    w.kv_u32("llama.attention.head_count_kv", 2);
    w.kv_u32("llama.feed_forward_length", ffn as u32);
    w.kv_u32("llama.expert_count", experts as u32);
    w.kv_u32("llama.expert_used_count", 2);
    w.kv_u32("llama.expert_feed_forward_length", ffn as u32);
    w.kv_f32("llama.rope.freq_base", 10_000.0);
    w.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
    w.kv_str("tokenizer.ggml.model", "llama");
    w.kv_str_array("tokenizer.ggml.tokens", &["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"]);
    w.kv_f32_array("tokenizer.ggml.scores", &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    w.kv_bool("tokenizer.ggml.add_space_prefix", false);
    w.kv_u32("tokenizer.ggml.bos_token_id", 1);
    w.kv_u32("tokenizer.ggml.eos_token_id", 2);

    for t in &tensors {
        w.string(t.name);
        w.u32(t.dims.len() as u32);
        for d in &t.dims {
            w.u64(*d);
        }
        w.u32(0); // F32
        w.u64(0); // offset patched later? We'll recompute below.
    }
    // The tensor table is already written with zero offsets; rewrite is easier:
    // rebuild the whole file with real offsets.
    let meta_end = w.buf.len();
    let align = 32usize;
    let data_start = (meta_end + align - 1) / align * align;

    // Compute offsets and sizes.
    let mut offs = Vec::new();
    let mut off = 0u64;
    for t in &tensors {
        offs.push(off);
        let n: u64 = t.dims.iter().product();
        off += n * 4;
    }
    // Patch the offsets in the table (they are the last u64 of each record).
    // Reconstruct instead: find each "offset" by scanning is fragile, so we
    // rebuild the table with a second writer.
    let mut w2 = W::new();
    w2.buf.extend_from_slice(&w.buf[..0]);
    // header
    w2.u32(0x4655_4747);
    w2.u32(3);
    w2.u64(tensors.len() as u64);
    w2.u64(17);
    w2.kv_str("general.architecture", "llama");
    w2.kv_u32("llama.block_count", 1);
    w2.kv_u32("llama.embedding_length", embd as u32);
    w2.kv_u32("llama.attention.head_count", 2);
    w2.kv_u32("llama.attention.head_count_kv", 2);
    w2.kv_u32("llama.feed_forward_length", ffn as u32);
    w2.kv_u32("llama.expert_count", experts as u32);
    w2.kv_u32("llama.expert_used_count", 2);
    w2.kv_u32("llama.expert_feed_forward_length", ffn as u32);
    w2.kv_f32("llama.rope.freq_base", 10_000.0);
    w2.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
    w2.kv_str("tokenizer.ggml.model", "llama");
    w2.kv_str_array("tokenizer.ggml.tokens", &["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"]);
    w2.kv_f32_array("tokenizer.ggml.scores", &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    w2.kv_bool("tokenizer.ggml.add_space_prefix", false);
    w2.kv_u32("tokenizer.ggml.bos_token_id", 1);
    w2.kv_u32("tokenizer.ggml.eos_token_id", 2);
    for (i, t) in tensors.iter().enumerate() {
        w2.string(t.name);
        w2.u32(t.dims.len() as u32);
        for d in &t.dims {
            w2.u64(*d);
        }
        w2.u32(0);
        w2.u64(offs[i]);
    }
    while w2.buf.len() < data_start {
        w2.buf.push(0);
    }
    // Deterministic small weights.
    let mut seed = 0x1234_5678u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 8) as f32 / 65536.0) - 0.5
    };
    for t in &tensors {
        let n: u64 = t.dims.iter().product();
        let is_norm = t.name.ends_with("norm.weight");
        for i in 0..n {
            let v = if is_norm {
                1.0
            } else if t.name == "blk.0.ffn_gate_inp.weight" {
                // Router: expert 0/1 clearly preferred.
                match i % 4 {
                    0 => 2.0,
                    1 => 1.5,
                    _ => -1.0,
                }
            } else {
                next()
            };
            w2.f32(v);
        }
    }
    w2.buf
}

#[test]
fn synthetic_moe_forward_and_tier() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("moe.gguf");
    std::fs::write(&path, build_model()).unwrap();

    // This test exercises the copy-tier cache (hit/miss accounting); the zero-copy
    // path bypasses it by design, so force the tiered path here.
    unsafe { std::env::set_var("TENSORHIVE_MOE_COPY", "1") };
    let model = Model::open(&path).unwrap();
    assert_eq!(model.cfg.n_expert, 4);
    assert_eq!(model.cfg.n_expert_used, 2);
    assert_eq!(model.cfg.vocab, 8);

    let mut eng = Engine::new(model, 64, false, 16).unwrap();
    let logits = eng.forward(3).unwrap();
    assert_eq!(logits.len(), 8);
    assert!(logits.iter().all(|x| x.is_finite()));
    assert_eq!(eng.tier_hits(), 0);
    assert_eq!(eng.tier_misses(), 2);
    assert!(eng.advised_bytes() > 0);

    // Second token should hit the cache for at least one expert.
    let _ = eng.forward(4).unwrap();
    assert!(eng.tier_hits() >= 1);

    let mut eng = Engine::new(Model::open(&path).unwrap(), 64, true, 0).unwrap();
    let stats = eng
        .generate(
            &[1, 3],
            &GenParams { max_tokens: 3, temperature: 0.0, ..Default::default() },
            |_, _| {},
        )
        .unwrap();
    assert_eq!(stats.generated, 3);
    assert!(stats.kv_bytes > 0);
}
