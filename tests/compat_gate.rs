// Compatibility-gate regression tests (A10+A13+C07): unsupported semantics
// must be rejected before the first token, naming the responsible tensor or
// metadata key; supported synthetic models must pass.

use tensorhive::model::Model;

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
        self.buf.push(v as u8);
    }
    fn kv_str_array(&mut self, k: &str, vs: &[&str]) {
        self.key(k, 9);
        self.u32(8);
        self.u64(vs.len() as u64);
        for v in vs {
            self.string(v);
        }
    }
    fn kv_f32_array(&mut self, k: &str, vs: &[f32]) {
        self.key(k, 9);
        self.u32(6);
        self.u64(vs.len() as u64);
        for v in vs {
            self.f32(*v);
        }
    }
}

struct Opts {
    arch: &'static str,
    extra_tensors: Vec<&'static str>,
    drop_tensors: Vec<&'static str>,
    rope_scaling: Option<&'static str>,
    softcap: bool,
    sliding_window: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            arch: "llama",
            extra_tensors: Vec::new(),
            drop_tensors: Vec::new(),
            rope_scaling: None,
            softcap: false,
            sliding_window: false,
        }
    }
}

fn build_dense(o: &Opts) -> Vec<u8> {
    let embd = 8u64;
    let ffn = 16u64;
    let vocab = 8u64;
    let mut names: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![embd, vocab]),
        ("output_norm.weight".into(), vec![embd]),
        ("output.weight".into(), vec![embd, vocab]),
        ("blk.0.attn_norm.weight".into(), vec![embd]),
        ("blk.0.attn_q.weight".into(), vec![embd, embd]),
        ("blk.0.attn_k.weight".into(), vec![embd, embd]),
        ("blk.0.attn_v.weight".into(), vec![embd, embd]),
        ("blk.0.attn_output.weight".into(), vec![embd, embd]),
        ("blk.0.ffn_norm.weight".into(), vec![embd]),
        ("blk.0.ffn_gate.weight".into(), vec![embd, ffn]),
        ("blk.0.ffn_up.weight".into(), vec![embd, ffn]),
        ("blk.0.ffn_down.weight".into(), vec![ffn, embd]),
    ];
    for x in &o.extra_tensors {
        names.push((x.to_string(), vec![embd]));
    }
    names.retain(|(n, _)| !o.drop_tensors.iter().any(|d| n == d));

    let mut meta = W::new();
    let n_kv = 14u64
        + o.rope_scaling.map_or(0, |_| 1)
        + o.softcap as u64
        + o.sliding_window as u64;
    meta.u32(0x4655_4747);
    meta.u32(3);
    meta.u64(names.len() as u64);
    meta.u64(n_kv);
    meta.kv_str("general.architecture", o.arch);
    meta.kv_u32(&format!("{}.block_count", o.arch), 1);
    meta.kv_u32(&format!("{}.embedding_length", o.arch), embd as u32);
    meta.kv_u32(&format!("{}.attention.head_count", o.arch), 2);
    meta.kv_u32(&format!("{}.attention.head_count_kv", o.arch), 2);
    meta.kv_u32(&format!("{}.feed_forward_length", o.arch), ffn as u32);
    meta.kv_f32(&format!("{}.rope.freq_base", o.arch), 10_000.0);
    meta.kv_f32(&format!("{}.attention.layer_norm_rms_epsilon", o.arch), 1e-5);
    if let Some(rs) = o.rope_scaling {
        meta.kv_str(&format!("{}.rope.scaling.type", o.arch), rs);
    }
    if o.softcap {
        meta.kv_f32(&format!("{}.attention.logit_softcapping", o.arch), 30.0);
    }
    if o.sliding_window {
        meta.kv_u32(&format!("{}.attention.sliding_window", o.arch), 128);
    }
    meta.kv_str("tokenizer.ggml.model", "llama");
    meta.kv_str_array("tokenizer.ggml.tokens", &["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"]);
    meta.kv_f32_array("tokenizer.ggml.scores", &[0.0; 8]);
    meta.kv_bool("tokenizer.ggml.add_space_prefix", false);
    meta.kv_u32("tokenizer.ggml.bos_token_id", 1);
    meta.kv_u32("tokenizer.ggml.eos_token_id", 2);

    let mut table = W::new();
    let align = 32u64;
    // offsets are relative to the data section; sizes f32 except 1-d tensors
    let mut off = 0u64;
    let mut offs = Vec::new();
    for (_, dims) in &names {
        offs.push(off);
        let n: u64 = dims.iter().product();
        off += n * 4;
        off = off.div_ceil(align) * align;
    }
    for (i, (n, dims)) in names.iter().enumerate() {
        table.string(n);
        table.u32(dims.len() as u32);
        for d in dims {
            table.u64(*d);
        }
        table.u32(0);
        table.u64(offs[i]);
    }

    let mut buf = meta.buf;
    buf.extend_from_slice(&table.buf);
    let data_start = (buf.len() as u64).div_ceil(align) * align;
    while (buf.len() as u64) < data_start {
        buf.push(0);
    }
    for (i, (_, dims)) in names.iter().enumerate() {
        while (buf.len() as u64) < data_start + offs[i] {
            buf.push(0);
        }
        let n: u64 = dims.iter().product();
        let is_norm = names[i].0.ends_with("norm.weight");
        for _ in 0..n {
            buf.extend_from_slice(&(if is_norm { 1.0f32 } else { 0.01f32 }).to_le_bytes());
        }
    }
    buf
}

fn load(buf: &[u8]) -> Model {
    let dir = std::env::temp_dir().join(format!("th_compat_{}.gguf", std::process::id()));
    std::fs::write(&dir, buf).unwrap();
    let m = Model::open(&dir).expect("parse");
    let _ = std::fs::remove_file(&dir);
    m
}

fn rejected(buf: &[u8]) -> Option<String> {
    load(buf).check_runnable().err().map(|e| format!("{e:#}"))
}

#[test]
fn compat_gate_scan() {
    // Baseline dense llama: must pass.
    let ok = build_dense(&Opts::default());
    assert!(rejected(&ok).is_none(), "valid dense model rejected");

    // ffn_down.bias is never applied by any forward path (A10).
    let mut o = Opts::default();
    o.extra_tensors = vec!["blk.0.ffn_down.bias"];
    let r = rejected(&build_dense(&o)).expect("bias model must be rejected");
    assert!(r.contains("ffn_down.bias"), "rejection must name the tensor: {r}");

    // attn_output.bias deeper than layer 0 would hide in a layer-0-only
    // scan; with one layer it still proves the rule (A13).
    let mut o = Opts::default();
    o.extra_tensors = vec!["blk.0.attn_output.bias"];
    let r = rejected(&build_dense(&o)).expect("output bias must be rejected");
    assert!(r.contains("attn_output.bias"), "{r}");

    // yarn rope scaling is not implemented (C07).
    let mut o = Opts::default();
    o.rope_scaling = Some("yarn");
    let r = rejected(&build_dense(&o)).expect("yarn must be rejected");
    assert!(r.contains("rope.scaling.type"), "{r}");

    // llama3 scaling IS implemented and must pass.
    let mut o = Opts::default();
    o.rope_scaling = Some("llama3");
    assert!(rejected(&build_dense(&o)).is_none(), "llama3 scaling rejected");

    // Unknown architecture: the semantics would be guessed (C07).
    let mut o = Opts::default();
    o.arch = "newarch3000";
    let r = rejected(&build_dense(&o)).expect("unknown arch must be rejected");
    assert!(r.contains("newarch3000"), "{r}");

    // softcapped attention is not implemented.
    let mut o = Opts::default();
    o.softcap = true;
    let r = rejected(&build_dense(&o)).expect("softcap must be rejected");
    assert!(r.contains("softcapping"), "{r}");

    // sliding window without a pattern on a non-gemma family.
    let mut o = Opts::default();
    o.sliding_window = true;
    let r = rejected(&build_dense(&o)).expect("unpatterned window must be rejected");
    assert!(r.contains("sliding_window"), "{r}");

    // A dense model missing ffn_gate is a structural failure.
    let mut o = Opts::default();
    o.drop_tensors = vec!["blk.0.ffn_gate.weight"];
    let r = rejected(&build_dense(&o)).expect("missing ffn_gate must fail");
    assert!(r.contains("ffn_gate.weight"), "{r}");

    // Router correction bias is a different operation from an FFN bias.
    let mut o = Opts::default();
    o.extra_tensors = vec!["blk.0.ffn_gate_inp.bias"];
    let r = rejected(&build_dense(&o)).expect("router bias must be rejected");
    assert!(r.contains("router correction bias"), "{r}");
}
