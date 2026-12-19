//! Offline safetensors→GGUF converter (W0 maximal slice). Architectural
//! rationale: the engine is GGUF-native by construction (tiering, shard
//! arithmetic, rope semantics all key off ggml names), so instead of a
//! runtime adaptation layer the converter does what llama.cpp does — a
//! pure bytes→bytes transformation that is independently testable, and the
//! result is a first-class artifact the passport (C09) and recipe (C10)
//! machinery already understand.
//!
//! Scope honesty:
//! - dtypes: all float weights normalize to F16 (BF16→F16 is exact —
//!   bf16's 8 mantissa bits fit f16's 10); norms/router/bias stay F32.
//!   This is a correctness path, not a performance one: F16 decode uses
//!   reference kernels, the dp4a pipeline is quantized-only.
//! - quantization formats of the HF ecosystem (GPTQ/AWQ/bnb) are NOT
//!   safetensors-the-container and are out of scope entirely.
//! - rope permutation for the llama family replicates llama.cpp exactly —
//!   q/k weights are interleaved at conversion so the runtime rope pairing
//!   matches every other llama GGUF. qwen-family ships unpermuted.

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;

use crate::safetensors::{StDtype, StModel};

// ---------------------------------------------------------------------------
// config.json → canonical family facts (ST2)
// ---------------------------------------------------------------------------

/// Flattened view over HF config.json — dense models are flat, multimodal
/// ones (qwen3.5) nest the language model under `text_config`.
#[derive(Debug, Clone)]
pub struct HfConfig {
    pub model_type: String,
    pub hidden_size: u64,
    pub num_layers: u64,
    pub num_heads: u64,
    pub num_kv_heads: u64,
    pub intermediate_size: u64,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub max_positions: u64,
    pub head_dim: Option<u64>,
    pub vocab_size: u64,
    pub num_experts: u64,
    pub experts_per_tok: u64,
    pub moe_intermediate: u64,
    pub shared_expert_intermediate: u64,
    pub first_k_dense: u64,
    pub sliding_window: u64,
    /// HF qwen-family configs treat sliding_window as inert unless this
    /// flag is true — qwen2moe carries a vestigial value with the flag
    /// false. Mistral-family configs predate the flag entirely: for them
    /// the value alone is authoritative. None = key absent.
    pub use_sliding_window: Option<bool>,
    pub tie_embeddings: bool,
    pub eos_token_id: Option<u64>,
    pub bos_token_id: Option<u64>,
    pub raw: serde_json::Value,
}

impl HfConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("config.json"))
            .context("reading config.json")?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let j: serde_json::Value = serde_json::from_str(text).context("config.json json")?;
        // Nested text_config wins when present — the outer object of a
        // multimodal config describes the composite, not the LM.
        let c = if j["text_config"].is_object() { &j["text_config"] } else { &j };
        let g = |k: &str| c[k].as_u64();
        let gf = |k: &str| c[k].as_f64().map(|v| v as f32);
        Ok(Self {
            model_type: j["model_type"]
                .as_str()
                .or_else(|| c["model_type"].as_str())
                .unwrap_or("")
                .to_string(),
            hidden_size: g("hidden_size").context("config: no hidden_size")?,
            num_layers: g("num_hidden_layers").context("config: no num_hidden_layers")?,
            num_heads: g("num_attention_heads").context("config: no num_attention_heads")?,
            num_kv_heads: g("num_key_value_heads").unwrap_or_else(|| g("num_attention_heads").unwrap_or(0)),
            intermediate_size: g("intermediate_size").unwrap_or(0),
            rope_theta: gf("rope_theta").unwrap_or(10_000.0),
            rms_norm_eps: gf("rms_norm_eps").unwrap_or(1e-5),
            max_positions: g("max_position_embeddings").unwrap_or(0),
            head_dim: g("head_dim"),
            vocab_size: g("vocab_size").unwrap_or(0),
            num_experts: g("num_experts")
                .or_else(|| g("n_routed_experts"))
                .or_else(|| g("num_local_experts"))
                .unwrap_or(0),
            experts_per_tok: g("num_experts_per_tok")
                .or_else(|| g("num_selected_experts"))
                .unwrap_or(0),
            moe_intermediate: g("moe_intermediate_size").unwrap_or(0),
            shared_expert_intermediate: g("shared_expert_intermediate_size").unwrap_or(0),
            first_k_dense: g("first_k_dense_replace").unwrap_or(0),
            sliding_window: g("sliding_window").unwrap_or(0),
            use_sliding_window: c.get("use_sliding_window").and_then(|v| v.as_bool()),
            tie_embeddings: c["tie_word_embeddings"].as_bool().unwrap_or(false),
            eos_token_id: g("eos_token_id"),
            bos_token_id: g("bos_token_id"),
            raw: c.clone(),
        })
    }

    pub fn is_moe(&self) -> bool {
        self.num_experts > 0 && self.experts_per_tok > 0
    }
}

/// HF model_type → gguf arch string. None means the converter does not
/// claim the family — guessing is worse than refusing.
pub fn gguf_arch(model_type: &str) -> Option<&'static str> {
    Some(match model_type {
        "llama" | "mistral" | "mixtral" => "llama",
        "qwen2" => "qwen2",
        "qwen3" => "qwen3",
        "qwen2_moe" => "qwen2moe",
        "qwen3_moe" => "qwen3moe",
        _ => return None,
    })
}

/// True for families whose GGUF layout interleaves rope halves of q/k at
/// conversion time (llama.cpp behavior). qwen/gptneox-style pairing ships
/// unpermuted — the engine's rope_neox mode handles them.
pub fn needs_rope_permutation(gguf_arch: &str) -> bool {
    matches!(gguf_arch, "llama")
}

// ---------------------------------------------------------------------------
// Name mapping (ST3)
// ---------------------------------------------------------------------------

/// Where a converted tensor lands in the ggml namespace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// Direct 1:1 rename, bytes copied in place.
    Direct(String),
    /// Row content goes into the fused expert superblock for layer `layer`,
    /// expert slot `expert` — assembled after all shards are read.
    ExpertPart { layer: usize, expert: usize, kind: ExpertKind },
    /// Not part of the text graph (vision tower, multimodal projector) —
    /// excluded with a report entry, never silently dropped.
    Skip(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExpertKind {
    Gate,
    Up,
    Down,
}

impl ExpertKind {
    fn ggml(self) -> &'static str {
        match self {
            Self::Gate => "ffn_gate_exps.weight",
            Self::Up => "ffn_up_exps.weight",
            Self::Down => "ffn_down_exps.weight",
        }
    }
}

/// Map one HF tensor name to its ggml target. Family differences (mixtral's
/// w1/w2/w3 vs qwen's gate/up/down naming) are explicit here — this table
/// is the conversion's contract, lifted from HF transformers module layout.
pub fn map_name(hf: &str, model_type: &str) -> Target {
    // Global (non-layer) tensors first.
    match hf {
        "model.embed_tokens.weight" => return Target::Direct("token_embd.weight".into()),
        "model.norm.weight" => return Target::Direct("output_norm.weight".into()),
        "lm_head.weight" => return Target::Direct("output.weight".into()),
        _ => {}
    }
    // Everything under model.layers.N.*
    let Some(rest) = hf.strip_prefix("model.layers.") else {
        return Target::Skip(format!("{hf}: outside the text layer graph"));
    };
    let Some((lnum, tail)) = rest.split_once('.') else {
        return Target::Skip(format!("{hf}: malformed layer path"));
    };
    let Ok(layer) = lnum.parse::<usize>() else {
        return Target::Skip(format!("{hf}: non-numeric layer"));
    };
    let d = |suffix: &str| Target::Direct(format!("blk.{layer}.{suffix}"));

    // Attention projections — identical across llama/qwen/mistral families.
    if let Some(t) = tail.strip_prefix("self_attn.") {
        return match t {
            "q_proj.weight" => d("attn_q.weight"),
            "k_proj.weight" => d("attn_k.weight"),
            "v_proj.weight" => d("attn_v.weight"),
            "o_proj.weight" => d("attn_output.weight"),
            "q_proj.bias" => d("attn_q.bias"),
            "k_proj.bias" => d("attn_k.bias"),
            "v_proj.bias" => d("attn_v.bias"),
            // qwen3 per-head norms.
            "q_norm.weight" => d("attn_q_norm.weight"),
            "k_norm.weight" => d("attn_k_norm.weight"),
            _ => Target::Skip(format!("{hf}: unrecognized attention piece")),
        };
    }
    if tail == "input_layernorm.weight" {
        return d("attn_norm.weight");
    }
    if tail == "post_attention_layernorm.weight" {
        return d("ffn_norm.weight");
    }

    // MoE blocks: qwen names them mlp.experts.E.{gate,up,down}_proj with the
    // router at mlp.gate.weight; mixtral uses block_sparse_moe.experts.E.w1
    // (gate) / w2 (down) / w3 (up) with router block_sparse_moe.gate.weight.
    let moe_prefixes: &[(&str, &str)] = if model_type == "mixtral" {
        &[("block_sparse_moe.", ""), ("mlp.", "")]
    } else {
        &[("mlp.", "")]
    };
    for (prefix, _) in moe_prefixes {
        if let Some(t) = tail.strip_prefix(prefix) {
            if model_type == "mixtral" {
                match t {
                    "gate.weight" => return d("ffn_gate_inp.weight"),
                    _ => {}
                }
                if let Some(exp) = t.strip_prefix("experts.") {
                    if let Some((enum_, kind)) = exp.split_once('.') {
                        if let Ok(expert) = enum_.parse::<usize>() {
                            let kind = match kind.trim_end_matches(".weight") {
                                "w1" => Some(ExpertKind::Gate),
                                "w2" => Some(ExpertKind::Down),
                                "w3" => Some(ExpertKind::Up),
                                _ => None,
                            };
                            if let Some(kind) = kind {
                                return Target::ExpertPart { layer, expert, kind };
                            }
                        }
                    }
                }
            } else {
                match t {
                    // qwen-style router.
                    "gate.weight" => return d("ffn_gate_inp.weight"),
                    // qwen2moe shared expert pieces.
                    "shared_expert.gate_proj.weight" => return d("ffn_gate_shexp.weight"),
                    "shared_expert.up_proj.weight" => return d("ffn_up_shexp.weight"),
                    "shared_expert.down_proj.weight" => return d("ffn_down_shexp.weight"),
                    "shared_expert_gate.weight" => return d("ffn_gate_inp_shexp.weight"),
                    _ => {}
                }
                if let Some(exp) = t.strip_prefix("experts.") {
                    if let Some((enum_, kind)) = exp.split_once('.') {
                        if let Ok(expert) = enum_.parse::<usize>() {
                            let kind = match kind.trim_end_matches(".weight") {
                                "gate_proj" => Some(ExpertKind::Gate),
                                "up_proj" => Some(ExpertKind::Up),
                                "down_proj" => Some(ExpertKind::Down),
                                _ => None,
                            };
                            if let Some(kind) = kind {
                                return Target::ExpertPart { layer, expert, kind };
                            }
                        }
                    }
                }
            }
            // Dense MLP inside the same prefix.
            return match t {
                "gate_proj.weight" => d("ffn_gate.weight"),
                "up_proj.weight" => d("ffn_up.weight"),
                "down_proj.weight" => d("ffn_down.weight"),
                _ => Target::Skip(format!("{hf}: unrecognized mlp piece")),
            };
        }
    }
    Target::Skip(format!("{hf}: no mapping rule"))
}

// ---------------------------------------------------------------------------
// Dtype conversion (ST4)
// ---------------------------------------------------------------------------

/// Byte-exact bf16→f16 conversion via f32 (bf16 mantissa ⊂ f16 mantissa).
pub fn bf16_to_f16_bytes(src: &[u8]) -> Result<Vec<u8>> {
    if src.len() % 2 != 0 {
        bail!("bf16 buffer has odd length");
    }
    let mut out = Vec::with_capacity(src.len());
    for b in src.chunks_exact(2) {
        let v = half::bf16::from_le_bytes([b[0], b[1]]).to_f32();
        out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
    }
    Ok(out)
}

pub fn f32_to_f16_bytes(src: &[u8]) -> Result<Vec<u8>> {
    if src.len() % 4 != 0 {
        bail!("f32 buffer length not a multiple of 4");
    }
    let mut out = Vec::with_capacity(src.len() / 2);
    for b in src.chunks_exact(4) {
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
    }
    Ok(out)
}

pub fn bf16_to_f32_bytes(src: &[u8]) -> Result<Vec<u8>> {
    if src.len() % 2 != 0 {
        bail!("bf16 buffer has odd length");
    }
    let mut out = Vec::with_capacity(src.len() * 2);
    for b in src.chunks_exact(2) {
        let v = half::bf16::from_le_bytes([b[0], b[1]]).to_f32();
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// llama.cpp rope permutation for the llama family: q/k rows are grouped
/// per head and the two halves of each head interleaved. Operates on the
/// f16 byte stream of a [rows, cols] matrix (row-major, cols = input dim).
pub fn permute_rope_rows(data: &[u8], rows: usize, cols: usize, n_heads: usize, elem: usize) -> Result<Vec<u8>> {
    if rows % n_heads != 0 {
        bail!("rows {rows} not divisible by n_heads {n_heads}");
    }
    let hd = rows / n_heads;
    if hd == 1 {
        // Degenerate tiny-test models: a single element per head cannot be
        // interleaved, and the permutation is mathematically the identity.
        return Ok(data.to_vec());
    }
    if hd % 2 != 0 {
        bail!("head dim {hd} is odd — rope pairing impossible, refusing to guess");
    }
    let row_bytes = cols * elem;
    if data.len() != rows * row_bytes {
        bail!("permute input {} != rows*cols*elem {}", data.len(), rows * row_bytes);
    }
    let mut out = vec![0u8; data.len()];
    let half_rows = hd / 2;
    for h in 0..n_heads {
        for r in 0..half_rows {
            for (half, dst_r) in [(0usize, r * 2), (1usize, r * 2 + 1)] {
                let src_row = h * hd + half * half_rows + r;
                let dst_row = h * hd + dst_r;
                let s = src_row * row_bytes;
                let dpos = dst_row * row_bytes;
                out[dpos..dpos + row_bytes].copy_from_slice(&data[s..s + row_bytes]);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// GGUF writing (ST4 output side)
// ---------------------------------------------------------------------------

pub enum OutMeta {
    U32(u32),
    U64(u64),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArr(Vec<String>),
    F32Arr(Vec<f32>),
}

fn wstr(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_meta(out: &mut Vec<u8>, key: &str, v: &OutMeta) {
    wstr(out, key);
    match v {
        OutMeta::U32(x) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        OutMeta::U64(x) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        OutMeta::F32(x) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        OutMeta::Bool(x) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(*x as u8);
        }
        OutMeta::Str(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            wstr(out, s);
        }
        OutMeta::StrArr(xs) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes()); // element type string
            out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
            for s in xs {
                wstr(out, s);
            }
        }
        OutMeta::F32Arr(xs) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&6u32.to_le_bytes()); // element type f32
            out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
            for x in xs {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

/// A converted tensor ready to write: ggml name, ggml-order dims, ggml
/// dtype id, and the final byte payload.
pub struct OutTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: u32,
    pub data: Vec<u8>,
}

/// Write the GGUF file: metadata + tensor table + 32-aligned data section.
pub fn write_gguf(path: &Path, meta: &[(String, OutMeta)], tensors: &[OutTensor]) -> Result<()> {
    let align: u64 = 32;
    // Layout pass: each tensor's data offset in input order.
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut off = 0u64;
    for t in tensors {
        offsets.push(off);
        off += t.data.len() as u64;
        off = off.div_ceil(align) * align;
    }

    let mut out = Vec::new();
    out.extend_from_slice(&crate::gguf::GGUF_MAGIC.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes()); // version
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
        write_meta(&mut out, k, v);
    }
    for (i, t) in tensors.iter().enumerate() {
        wstr(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.dtype.to_le_bytes());
        out.extend_from_slice(&offsets[i].to_le_bytes());
    }
    while (out.len() as u64) % align != 0 {
        out.push(0);
    }
    let data_start = out.len() as u64;
    for (i, t) in tensors.iter().enumerate() {
        while (out.len() as u64) < data_start + offsets[i] {
            out.push(0);
        }
        out.extend_from_slice(&t.data);
    }
    std::fs::write(path, &out).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The conversion itself
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct ConvertReport {
    pub tensors_written: usize,
    pub skipped: Vec<String>,
    pub warnings: Vec<String>,
    pub bytes_written: u64,
    pub arch: String,
}

/// Decide ggml dtype + payload for a direct tensor. Policy: matrices and
/// embeddings → F16; 1-dim tensors (norms, biases) and the router → F32.
/// Integer tensors are not part of the float graph — refused loudly.
fn convert_payload(
    name: &str,
    dtype: StDtype,
    shape: &[u64],
    bytes: &[u8],
) -> Result<(u32, Vec<u8>)> {
    use crate::quant::{GGML_TYPE_F16, GGML_TYPE_F32};
    let keep_f32 = shape.len() <= 1
        || name.contains("norm.weight")
        || name.ends_with(".bias")
        || name.contains("ffn_gate_inp");
    Ok(match (dtype, keep_f32) {
        (StDtype::F32, true) => (GGML_TYPE_F32, bytes.to_vec()),
        (StDtype::F32, false) => (GGML_TYPE_F16, f32_to_f16_bytes(bytes)?),
        (StDtype::F16, true) => {
            // widening f16→f32 is exact
            let mut out = Vec::with_capacity(bytes.len() * 2);
            for b in bytes.chunks_exact(2) {
                let v = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
                out.extend_from_slice(&v.to_le_bytes());
            }
            (GGML_TYPE_F32, out)
        }
        (StDtype::F16, false) => (GGML_TYPE_F16, bytes.to_vec()),
        (StDtype::BF16, true) => (GGML_TYPE_F32, bf16_to_f32_bytes(bytes)?),
        (StDtype::BF16, false) => (GGML_TYPE_F16, bf16_to_f16_bytes(bytes)?),
        (other, _) => bail!("{name}: dtype {other:?} is not part of the float graph — refusing to guess"),
    })
}

pub fn convert_dir(src: &Path, out_path: &Path) -> Result<ConvertReport> {
    let cfg = HfConfig::load(src)?;
    let arch = gguf_arch(&cfg.model_type)
        .with_context(|| format!("model_type '{}' has no conversion mapping — refusing to guess", cfg.model_type))?;
    let model = StModel::open_dir(src)?;
    convert_impl(&cfg, arch, &model, src, out_path)
}

fn convert_impl(
    cfg: &HfConfig,
    arch: &str,
    model: &StModel,
    src: &Path,
    out_path: &Path,
) -> Result<ConvertReport> {
    let mut skipped: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let permute = needs_rope_permutation(arch);

    // Pass 1: direct tensors and expert-part collection.
    struct ExpertAcc {
        dims_hf: Vec<u64>,
        dtype: StDtype,
        parts: BTreeMap<usize, Vec<u8>>, // expert index -> raw bytes
    }
    let mut direct: Vec<(String, Vec<u64>, StDtype, Vec<u8>)> = Vec::new();
    let mut experts: BTreeMap<(usize, ExpertKind), ExpertAcc> = BTreeMap::new();
    for name in model.tensor_names() {
        let (info, bytes) = model.tensor(name).unwrap();
        match map_name(name, &cfg.model_type) {
            Target::Direct(ggml) => {
                direct.push((ggml, info.shape.clone(), info.dtype, bytes.to_vec()));
            }
            Target::ExpertPart { layer, expert, kind } => {
                let acc = experts.entry((layer, kind)).or_insert_with(|| ExpertAcc {
                    dims_hf: info.shape.clone(),
                    dtype: info.dtype,
                    parts: BTreeMap::new(),
                });
                if acc.dims_hf != info.shape {
                    bail!("{name}: expert shape {:?} disagrees with earlier {:?}", info.shape, acc.dims_hf);
                }
                acc.parts.insert(expert, bytes.to_vec());
            }
            Target::Skip(reason) => skipped.push(reason),
        }
    }

    // Assemble fused expert superblocks: validate completeness, concatenate
    // in expert order (ggml ne2-major layout = expert-major bytes).
    let mut out_tensors: Vec<OutTensor> = Vec::new();
    for ((layer, kind), acc) in experts {
        let n_exp = cfg.num_experts as usize;
        let present: Vec<usize> = acc.parts.keys().copied().collect();
        if present.len() != n_exp || present.first() != Some(&0) || present.last() != Some(&(n_exp - 1)) {
            bail!(
                "blk.{layer}.{}: {} experts present of {n_exp} — incomplete expert set",
                kind.ggml(),
                present.len()
            );
        }
        let mut data = Vec::new();
        for e in 0..n_exp {
            data.extend_from_slice(&acc.parts[&e]);
        }
        let (dtype, conv) = convert_payload(kind.ggml(), acc.dtype, &acc.dims_hf, &data)?;
        // ggml dims: reverse HF shape and append the expert axis.
        let mut dims: Vec<u64> = acc.dims_hf.iter().rev().copied().collect();
        dims.push(n_exp as u64);
        out_tensors.push(OutTensor {
            name: format!("blk.{layer}.{}", kind.ggml()),
            dims,
            dtype,
            data: conv,
        });
    }

    // Direct tensors.
    for (ggml, shape, sdtype, bytes) in &direct {
        let (dtype, mut conv) = convert_payload(ggml, *sdtype, shape, bytes)?;
        // Rope permutation for the llama family, applied AFTER dtype
        // conversion, on rows of the [out,in] matrix. elem size 2 (f16) —
        // permutation only applies to matrices, which are never f32 here.
        if permute && (ggml.ends_with("attn_q.weight") || ggml.ends_with("attn_k.weight")) {
            let rows = shape[0] as usize;
            let cols = shape.get(1).copied().unwrap_or(1) as usize;
            let heads = if ggml.ends_with("attn_q.weight") {
                cfg.num_heads as usize
            } else {
                cfg.num_kv_heads as usize
            };
            conv = permute_rope_rows(&conv, rows, cols, heads, 2)?;
        }
        let dims: Vec<u64> = shape.iter().rev().copied().collect();
        out_tensors.push(OutTensor { name: ggml.clone(), dims, dtype, data: conv });
    }

    // Tied embeddings: no separate output.weight — replicate llama.cpp,
    // the output projection IS the embedding table and the engine's GGUFs
    // of tied models simply omit it.
    if cfg.tie_embeddings && direct.iter().any(|(n, _, _, _)| n == "output.weight") {
        warnings.push("tie_word_embeddings but lm_head.weight present — writing it anyway".into());
    }

    out_tensors.sort_by(|a, b| a.name.cmp(&b.name));

    // Metadata (ST2 output side).
    let mut meta: Vec<(String, OutMeta)> = vec![
        ("general.architecture".into(), OutMeta::Str(arch.into())),
        ("general.name".into(), OutMeta::Str(
            src.file_name().unwrap_or_default().to_string_lossy().to_string(),
        )),
        (format!("{arch}.block_count"), OutMeta::U32(cfg.num_layers as u32)),
        (format!("{arch}.embedding_length"), OutMeta::U32(cfg.hidden_size as u32)),
        (format!("{arch}.attention.head_count"), OutMeta::U32(cfg.num_heads as u32)),
        (format!("{arch}.attention.head_count_kv"), OutMeta::U32(cfg.num_kv_heads as u32)),
        (format!("{arch}.feed_forward_length"), OutMeta::U32(cfg.intermediate_size as u32)),
        (format!("{arch}.rope.freq_base"), OutMeta::F32(cfg.rope_theta)),
        (format!("{arch}.attention.layer_norm_rms_epsilon"), OutMeta::F32(cfg.rms_norm_eps)),
        (format!("{arch}.context_length"), OutMeta::U32(cfg.max_positions as u32)),
    ];
    if let Some(hd) = cfg.head_dim {
        meta.push((format!("{arch}.attention.key_length"), OutMeta::U32(hd as u32)));
        meta.push((format!("{arch}.attention.value_length"), OutMeta::U32(hd as u32)));
    }
    if cfg.is_moe() {
        meta.push((format!("{arch}.expert_count"), OutMeta::U32(cfg.num_experts as u32)));
        meta.push((format!("{arch}.expert_used_count"), OutMeta::U32(cfg.experts_per_tok as u32)));
        if cfg.moe_intermediate > 0 {
            meta.push((format!("{arch}.expert_feed_forward_length"), OutMeta::U32(cfg.moe_intermediate as u32)));
        }
        if cfg.shared_expert_intermediate > 0 {
            meta.push((format!("{arch}.expert_shared_feed_forward_length"), OutMeta::U32(cfg.shared_expert_intermediate as u32)));
        }
    }
    // Write sliding_window only when it is semantically live: either the
    // family predates the use_sliding_window flag (mistral — value alone is
    // authoritative) or the flag explicitly enables it (qwen).
    let swa_live = cfg.sliding_window > 0 && cfg.use_sliding_window.unwrap_or(true);
    if swa_live {
        meta.push((format!("{arch}.attention.sliding_window"), OutMeta::U32(cfg.sliding_window as u32)));
    }

    // Tokenizer (ST5): extract from tokenizer.json when present. The vocab
    // array length must equal the embedding rows — models like qwen3 carry
    // padding rows with no tokens at all, and reference conversions fill the
    // gap with [PAD{id}] placeholders (verified against a production GGUF).
    let embd_rows = direct
        .iter()
        .find(|(n, _, _, _)| n == "token_embd.weight")
        .and_then(|(_, shape, _, _)| shape.first().copied())
        .unwrap_or(cfg.vocab_size);
    let tok_path = src.join("tokenizer.json");
    if tok_path.is_file() {
        match extract_tokenizer(&tok_path, cfg, arch, embd_rows) {
            Ok(tok_meta) => meta.extend(tok_meta),
            Err(e) => warnings.push(format!("tokenizer.json present but not converted: {e}")),
        }
    } else {
        warnings.push("no tokenizer.json in source — GGUF has no tokenizer, inference will refuse".into());
    }
    meta.sort_by(|a, b| a.0.cmp(&b.0));

    let bytes_written: u64 = out_tensors.iter().map(|t| t.data.len() as u64).sum();
    write_gguf(out_path, &meta, &out_tensors)?;
    Ok(ConvertReport {
        tensors_written: out_tensors.len(),
        skipped,
        warnings,
        bytes_written,
        arch: arch.into(),
    })
}

/// tokenizer.json → gguf tokenizer metadata. The HF file carries BPE vocab
/// and merges; specials come from added_tokens and config ids. The output
/// vocab is padded with [PAD{id}] entries up to `embd_rows` — the embedding
/// matrix is authoritative for vocab size, and rows without tokens are a
/// real feature of production models (qwen3: 267 padding rows).
fn extract_tokenizer(path: &Path, cfg: &HfConfig, arch: &str, embd_rows: u64) -> Result<Vec<(String, OutMeta)>> {
    let j: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let vocab = j["model"]["vocab"].as_object().context("tokenizer model.vocab missing")?;
    let mut tokens: Vec<(u64, String)> = vocab
        .iter()
        .filter_map(|(tok, id)| id.as_u64().map(|i| (i, tok.clone())))
        .collect();
    // added_tokens (specials) live outside the vocab map.
    let mut special_ids: Vec<u64> = Vec::new();
    if let Some(added) = j["added_tokens"].as_array() {
        for a in added {
            if let (Some(id), Some(content)) = (a["id"].as_u64(), a["content"].as_str()) {
                tokens.push((id, content.to_string()));
                if a["special"].as_bool().unwrap_or(false) {
                    special_ids.push(id);
                }
            }
        }
    }
    tokens.sort_by_key(|(i, _)| *i);
    tokens.dedup_by_key(|(i, _)| *i);
    let max_id = tokens.last().map(|(i, _)| *i).unwrap_or(0) as usize;
    let len = (max_id + 1).max(embd_rows as usize);
    let mut arr: Vec<String> = vec![String::new(); len];
    for (i, tok) in tokens {
        arr[i as usize] = tok;
    }
    for (i, tok) in arr.iter_mut().enumerate() {
        // An empty-string token is never legitimate — gaps inside the vocab
        // and padding rows beyond it are filled the way llama.cpp does.
        if tok.is_empty() {
            *tok = format!("[PAD{i}]");
        }
    }
    let merges: Vec<String> = j["model"]["merges"]
        .as_array()
        .map(|ms| {
            ms.iter()
                .filter_map(|m| {
                    if let Some(s) = m.as_str() {
                        Some(s.to_string())
                    } else if let Some(pair) = m.as_array() {
                        // older format: ["A","B"] pairs
                        let a = pair.first()?.as_str()?;
                        let b = pair.get(1)?.as_str()?;
                        Some(format!("{a} {b}"))
                    } else {
                        None
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let pre = match arch {
        a if a.starts_with("qwen") => "qwen2",
        _ => "gpt-2",
    };
    let mut out: Vec<(String, OutMeta)> = vec![
        ("tokenizer.ggml.model".into(), OutMeta::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), OutMeta::Str(pre.into())),
        ("tokenizer.ggml.tokens".into(), OutMeta::StrArr(arr)),
        ("tokenizer.ggml.merges".into(), OutMeta::StrArr(merges)),
    ];
    if let Some(id) = cfg.bos_token_id {
        out.push(("tokenizer.ggml.bos_token_id".into(), OutMeta::U32(id as u32)));
    }
    if let Some(id) = cfg.eos_token_id {
        out.push(("tokenizer.ggml.eos_token_id".into(), OutMeta::U32(id as u32)));
    }
    Ok(out)
}
