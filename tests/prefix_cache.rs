// Integration test: exact-block-length prompts must not hang on a full
// prefix-cache hit (A12). Before the fix, a repeated prompt of exactly
// 16/32/64 tokens reused every KV block, left no row to produce logits and
// spun forever with no progress.

use tensorhive::cont::{ContEngine, ContEvent, ContRequest};
use tensorhive::engine::Engine;
use tensorhive::model::Model;
use tensorhive::sample::GenParams;
use std::sync::{Arc, Mutex};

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

/// Tiny dense llama: one layer, embd 8, vocab 8. Enough to drive the
/// scheduler end to end on any backend.
fn build_dense() -> Vec<u8> {
    let embd = 8usize;
    let ffn = 16usize;
    let vocab = 8usize;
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
        T { name: "blk.0.ffn_gate.weight", dims: vec![embd as u64, ffn as u64] },
        T { name: "blk.0.ffn_up.weight", dims: vec![embd as u64, ffn as u64] },
        T { name: "blk.0.ffn_down.weight", dims: vec![ffn as u64, embd as u64] },
    ];
    let mut w = W::new();
    let write_meta = |w: &mut W, tensors: &[T], offsets: Option<&[u64]>| {
        w.u32(0x4655_4747);
        w.u32(3);
        w.u64(tensors.len() as u64);
        w.u64(13);
        w.kv_str("general.architecture", "llama");
        w.kv_u32("llama.block_count", 1);
        w.kv_u32("llama.embedding_length", embd as u32);
        w.kv_u32("llama.attention.head_count", 2);
        w.kv_u32("llama.attention.head_count_kv", 2);
        w.kv_u32("llama.feed_forward_length", ffn as u32);
        w.kv_f32("llama.rope.freq_base", 10_000.0);
        w.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
        w.kv_str("tokenizer.ggml.model", "llama");
        w.kv_str_array("tokenizer.ggml.tokens", &["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"]);
        w.kv_f32_array("tokenizer.ggml.scores", &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        w.kv_bool("tokenizer.ggml.add_space_prefix", false);
        w.kv_u32("tokenizer.ggml.bos_token_id", 1);
        for (i, t) in tensors.iter().enumerate() {
            w.string(t.name);
            w.u32(t.dims.len() as u32);
            for d in &t.dims {
                w.u64(*d);
            }
            w.u32(0); // F32
            w.u64(offsets.map(|o| o[i]).unwrap_or(0));
        }
    };
    write_meta(&mut w, &tensors, None);
    let meta_end = w.buf.len();
    let align = 32usize;
    let data_start = (meta_end + align - 1) / align * align;
    let mut offs = Vec::new();
    let mut off = 0u64;
    for t in &tensors {
        offs.push(off);
        let n: u64 = t.dims.iter().product();
        off += n * 4;
        // GGUF aligns every tensor start to general.alignment (32).
        off = (off + 31) & !31;
    }
    let mut w2 = W::new();
    write_meta(&mut w2, &tensors, Some(&offs));
    while w2.buf.len() < data_start {
        w2.buf.push(0);
    }
    let mut seed = 0x1234_5678u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 8) as f32 / 65536.0) - 0.5
    };
    for (i, t) in tensors.iter().enumerate() {
        while (w2.buf.len() as u64) < data_start as u64 + offs[i] {
            w2.buf.push(0);
        }
        let n: u64 = t.dims.iter().product();
        for _ in 0..n {
            let v = if t.name.ends_with("norm.weight") { 1.0 } else { next() };
            w2.f32(v);
        }
    }
    w2.buf
}

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: 0.0,
        repeat_penalty: 1.0,
        ..Default::default()
    }
}

/// Submit one request and drive the scheduler with a hard step bound. A
/// stuck sequence (the pre-fix behaviour) never completes: the bound keeps
/// the failure finite instead of hanging the test.
fn run_request(
    cont: &mut ContEngine,
    ids: &[u32],
    max_tokens: usize,
    max_steps: usize,
) -> (Vec<u32>, Option<String>, bool, usize) {
    let events: Arc<Mutex<Vec<ContEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let ev = events.clone();
    cont.submit(ContRequest::new(ids.to_vec(), params(max_tokens), move |e| {
        ev.lock().unwrap().push(e);
    }));
    let mut steps = 0;
    while cont.has_work() && steps < max_steps {
        cont.step().unwrap();
        steps += 1;
    }
    let evs = events.lock().unwrap();
    let mut toks = Vec::new();
    let mut err = None;
    let mut done = false;
    let mut generated = 0usize;
    for e in evs.iter() {
        match e {
            ContEvent::Token(id, _) => toks.push(*id),
            ContEvent::Done { error, generated: g, .. } => {
                done = true;
                err = error.clone();
                generated = *g;
            }
        }
    }
    (toks, err, done, generated)
}

fn prompt(len: usize) -> Vec<u32> {
    // Non-degenerate deterministic ids within vocab 0..8, exact length.
    (0..len).map(|i| 3 + (i * 7 % 5) as u32).collect()
}

fn run_lengths(cont: &mut ContEngine, repeats: usize) -> Vec<(usize, Vec<u32>)> {
    let mut out = Vec::new();
    for len in [16usize, 32, 64] {
        let ids = prompt(len);
        let mut first = None;
        for rep in 0..repeats {
            let (toks, err, done, generated) = run_request(cont, &ids, 4, 20_000);
            assert!(done, "len {len} rep {rep}: request never completed (prefix-cache full-hit hang)");
            assert!(err.is_none(), "len {len} rep {rep}: unexpected error {err:?}");
            assert_eq!(generated, 4, "len {len} rep {rep}: expected 4 greedy tokens (generated count)");
            match &first {
                None => first = Some(toks.clone()),
                Some(f) => assert_eq!(*f, toks, "len {len} rep {rep}: repeat diverged from first"),
            }
        }
        out.push((len, first.unwrap()));
    }
    out
}

#[test]
fn prefix_cache_exact_block_prompts_complete() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense.gguf");
    std::fs::write(&path, build_dense()).unwrap();

    // Cache-enabled: 16/32/64-token prompts, first + two repeats each.
    let mut eng = Engine::new(Model::open(&path).unwrap(), 128, false, 0).unwrap();
    eng.set_prefix_cache(true);
    let mut cont = ContEngine::new(eng);
    let cached = run_lengths(&mut cont, 3);

    // Twenty more repetitions of the 16-token worst case.
    let ids = prompt(16);
    for rep in 0..20 {
        let (toks, err, done, _g) = run_request(&mut cont, &ids, 4, 20_000);
        assert!(done, "rep {rep}: 16-token repeat never completed");
        assert!(err.is_none(), "rep {rep}: unexpected error {err:?}");
        assert_eq!(toks, cached[0].1, "rep {rep}: diverged");
    }

    // Cache-disabled reference must produce identical greedy output.
    let mut eng = Engine::new(Model::open(&path).unwrap(), 128, false, 0).unwrap();
    eng.set_prefix_cache(false);
    let mut cont = ContEngine::new(eng);
    let plain = run_lengths(&mut cont, 1);
    for ((len_a, ta), (len_b, tb)) in cached.iter().zip(plain.iter()) {
        assert_eq!(len_a, len_b);
        assert_eq!(ta, tb, "len {len_a}: cache-enabled output differs from cache-disabled");
    }

    // Multi-chunk prefill (chunk 8) across block boundaries, same guarantees.
    let mut eng = Engine::new(Model::open(&path).unwrap(), 128, false, 0).unwrap();
    eng.set_prefix_cache(true);
    let mut cont = ContEngine::new(eng);
    cont.set_prefill_chunk(8);
    let chunked = run_lengths(&mut cont, 2);
    for ((len_a, ta), (len_b, tb)) in chunked.iter().zip(plain.iter()) {
        assert_eq!(len_a, len_b);
        assert_eq!(ta, tb, "len {len_a}: chunked cache-enabled output differs");
    }
}
