//! Graph recipe compiler (C10): turns streamed metadata + tensor inventory
//! into the typed family recipe and validates it against the engine's
//! support registry — without loading weights. This module is the single
//! source of truth for the runnable-surface rules: `Model::check_runnable`
//! (load time, mmap'd weights) and the passport inspector (offline, streamed
//! headers or HTTP range probes) both compile through here, so a kit gets
//! the same verdict in every tool.
//!
//! Statuses follow the spec axes — they are NOT inherited by name:
//! - inspection: the passport/recipe was assembled (says nothing about running)
//! - executable: every required operation resolves and no structural blocker
//! - semantics_verified: external-reference comparison — never set here,
//!   this module only knows what the engine *claims* to implement.

use std::collections::BTreeSet;

use crate::capreg::{self, Backend, DType, Op, Shape};
use crate::gguf::MetaValue;
use crate::passport::GgufHead;

/// Metadata + tensor-inventory view shared by the streaming header
/// inspector (`GgufHead`) and the fully mapped `Gguf`.
pub trait HeadMeta {
    fn meta(&self, key: &str) -> Option<&MetaValue>;
    /// (name, dims, dtype) per tensor — the inventory the graph is built from.
    fn tensor_inventory(&self) -> Vec<(String, Vec<u64>, u32)>;

    fn get_u64(&self, key: &str) -> Option<u64> {
        self.meta(key).and_then(|v| v.as_u64())
    }
    fn get_f32(&self, key: &str) -> Option<f32> {
        self.meta(key).and_then(|v| v.as_f32())
    }
    fn get_str(&self, key: &str) -> Option<&str> {
        self.meta(key).and_then(|v| v.as_str())
    }
}

impl HeadMeta for GgufHead {
    fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }
    fn tensor_inventory(&self) -> Vec<(String, Vec<u64>, u32)> {
        self.tensors
            .iter()
            .map(|(n, d, t, _)| (n.clone(), d.clone(), *t))
            .collect()
    }
}

impl HeadMeta for crate::gguf::Gguf {
    fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }
    fn tensor_inventory(&self) -> Vec<(String, Vec<u64>, u32)> {
        self.tensors
            .iter()
            .map(|t| (t.name.clone(), t.dims.clone(), t.dtype))
            .collect()
    }
}

/// Typed family recipe — the structural graph description of C10. Field
/// extraction mirrors `Config::from_gguf` exactly (same keys, same
/// fallbacks); divergence would produce different verdicts offline vs at
/// load time, which is precisely the defect class this module exists to kill.
#[derive(Debug, Clone)]
pub struct Recipe {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_ff: usize,
    pub vocab: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_ff: usize,
    pub rope_theta: f32,
    pub rope_theta_swa: f32,
    pub rope_scale_type: String,
    pub sliding_window: usize,
    pub swa_pattern: usize,
    pub activation: String,
    pub embedding_scale: f32,
    pub key_len: Option<usize>,
    pub value_len: Option<usize>,
    /// Tensor presence inventory, sorted unique names.
    pub tensor_names: BTreeSet<String>,
    /// Dtypes of matmul-weight tensors (the operator plan input).
    pub matmul_dtypes: BTreeSet<u32>,
    /// gemma2-style logit softcapping keys present with non-zero values —
    /// full metadata key paths, because rejection messages must name the key.
    pub softcap_keys: Vec<String>,
    /// Structural family classification.
    pub family: Family,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Dense,
    Moe,
    /// Attention tensors absent from layer 0 — hybrid SSM/GDN/linear or
    /// nonstandard graph. Never runnable in this engine today.
    HybridLike,
}

impl Recipe {
    pub fn is_moe(&self) -> bool {
        self.n_expert > 0 && self.n_expert_used > 0
    }
    pub fn has(&self, name: &str) -> bool {
        self.tensor_names.contains(name)
    }
    /// Sliding-window (local) layer — same `il % pattern < pattern - 1`
    /// semantics as Config::is_swa.
    pub fn is_swa(&self, l: usize) -> bool {
        self.sliding_window > 0
            && self.swa_pattern > 0
            && l % self.swa_pattern < self.swa_pattern - 1
    }
}

/// Compile the recipe from any metadata view. Extraction logic must stay
/// byte-equivalent to `Config::from_gguf` — when editing one side, edit the
/// other (the load-time path delegates validation here, so drift shows as
/// disagreements in tests, not silent behavior change).
pub fn compile(head: &dyn HeadMeta) -> Recipe {
    let arch = head
        .get_str("general.architecture")
        .unwrap_or("llama")
        .to_string();
    let get = |k: &str| -> Option<u64> { head.get_u64(&format!("{arch}.{k}")) };
    let n_layer = get("block_count").unwrap_or(0) as usize;
    let n_embd = get("embedding_length").unwrap_or(0) as usize;
    let n_head = get("attention.head_count").unwrap_or(0) as usize;
    let n_head_kv = get("attention.head_count_kv").unwrap_or(n_head as u64) as usize;
    let n_ff = get("feed_forward_length")
        .or_else(|| get("expert_shared_feed_forward_length"))
        .or_else(|| get("expert_feed_forward_length"))
        .unwrap_or(0) as usize;
    let n_expert = get("expert_count").unwrap_or(0) as usize;
    let n_expert_used = get("expert_used_count").unwrap_or(0) as usize;
    let expert_ff = get("expert_feed_forward_length").unwrap_or(n_ff as u64) as usize;
    let rope_theta = head
        .get_f32(&format!("{arch}.rope.freq_base"))
        .or_else(|| get("rope.freq_base").map(|v| v as f32))
        .unwrap_or(10_000.0);
    let sliding_window = get("attention.sliding_window").unwrap_or(0) as usize;
    let swa_pattern = get("attention.sliding_window_pattern")
        .unwrap_or(if sliding_window > 0 && arch.starts_with("gemma") {
            6
        } else if sliding_window > 0 && arch == "muse-glimmer" {
            // Muse stores the repeating local/global assignment as a bool
            // array; the scalar fallback is the semantic period.
            4
        } else {
            0
        }) as usize;
    let rope_theta_swa = head
        .get_f32(&format!("{arch}.rope.freq_base_swa"))
        .unwrap_or(10_000.0);
    let activation = if arch.starts_with("gemma") { "gelu" } else { "silu" }.to_string();
    let embedding_scale = if arch.starts_with("gemma") {
        (n_embd as f32).sqrt()
    } else {
        1.0
    };
    let rope_scale_type = head
        .get_str(&format!("{arch}.rope.scaling.type"))
        .unwrap_or("none")
        .to_string();

    let inventory = head.tensor_inventory();
    let mut tensor_names = BTreeSet::new();
    let mut matmul_dtypes = BTreeSet::new();
    let mut q_dims: Option<Vec<u64>> = None;
    let mut v_dims: Option<Vec<u64>> = None;
    let mut vocab = 0usize;
    for (name, dims, dtype) in &inventory {
        if name == "token_embd.weight" {
            vocab = dims.get(1).copied().unwrap_or(0) as usize;
        }
        if name == "blk.0.attn_q.weight" {
            q_dims = Some(dims.clone());
        }
        if name == "blk.0.attn_v.weight" {
            v_dims = Some(dims.clone());
        }
        let norm_vector = name.contains("attn_q_norm") || name.contains("attn_k_norm");
        let is_matmul_weight = (name.contains("attn_q")
            || name.contains("attn_k")
            || name.contains("attn_v")
            || name.contains("attn_output")
            || name.contains("attn_gate")
            || name.contains("ffn_gate")
            || name.contains("ffn_up")
            || name.contains("ffn_down")
            || name == "output.weight")
            && name.ends_with(".weight")
            && !norm_vector;
        if is_matmul_weight {
            matmul_dtypes.insert(*dtype);
        }
        tensor_names.insert(name.clone());
    }
    let key_len = get("attention.key_length")
        .map(|v| v as usize)
        .or_else(|| {
            q_dims
                .as_ref()
                .and_then(|d| d.get(1).copied())
                .map(|d| d as usize / n_head.max(1))
        })
        .filter(|v| *v > 0);
    let value_len = get("attention.value_length")
        .map(|v| v as usize)
        .or_else(|| {
            v_dims
                .as_ref()
                .and_then(|d| d.get(1).copied())
                .map(|d| d as usize / n_head_kv.max(1))
        })
        .filter(|v| *v > 0);

    let hybrid = !tensor_names.contains("blk.0.attn_q.weight")
        && tensor_names.contains("blk.0.attn_norm.weight");
    let family = if hybrid {
        Family::HybridLike
    } else if n_expert > 0 && n_expert_used > 0 {
        Family::Moe
    } else {
        Family::Dense
    };

    // Final-logit softcapping is implemented in the shared forward paths.
    // Attention-score softcapping is a different operator and remains outside
    // the validated surface, so only that key is a semantic blocker here.
    let softcap_keys: Vec<String> = ["attention.logit_softcapping"]
        .iter()
        .map(|key| format!("{arch}.{key}"))
        .filter(|full| {
            head.get_f32(full)
                .map(|v| v != 0.0)
                .unwrap_or(false)
        })
        .collect();

    Recipe {
        arch,
        n_layer,
        n_embd,
        n_head,
        n_head_kv,
        n_ff,
        vocab,
        n_expert,
        n_expert_used,
        expert_ff,
        rope_theta,
        rope_theta_swa,
        rope_scale_type,
        sliding_window,
        swa_pattern,
        activation,
        embedding_scale,
        key_len,
        value_len,
        tensor_names,
        matmul_dtypes,
        softcap_keys,
        family,
    }
}

/// The engine's semantic registry — architectures whose activation, norm
/// type, rope pairing and embedding scaling are actually implemented.
/// Mirror of the table in the C07 scan; unknown archs are a semantic gap,
/// not a structural blocker (TENSORHIVE_UNSAFE_RUN downgrades them).
pub const KNOWN_ARCHS: &[&str] = &[
    "llama", "mistral", "mixtral", "qwen2", "qwen2moe", "qwen2vl", "qwen3",
    "qwen3moe", "gemma", "gemma2", "gemma3", "gptneox", "gptj", "gpt2",
    "falcon", "phi", "phi2", "phi3", "stablelm", "openelm", "olmo", "olmo2",
    "grok", "muse-glimmer",
    // NOTE: "deepseek2" was removed — it passed semantic validation as
    // "known" while MLA (multi-head latent attention, the defining feature
    // of the architecture) is implemented nowhere in this engine. Running it
    // through generic attention is not deepseek2 and produces silently wrong
    // logits. validate() below carries an explicit defect with the reason.
];

/// ggml dtype ids the operator plan can lower to a registry dtype. Mirror
/// of the `operator_plan` mapping — anything absent never reaches a kernel.
pub fn plan_dtype(t: u32) -> Option<DType> {
    match crate::quant::type_name(t) {
        "F32" => Some(DType::F32),
        "F16" => Some(DType::F16),
        "Q4_0" => Some(DType::Q4_0),
        "Q4_1" => Some(DType::Q4_1),
        "Q5_0" => Some(DType::Q5_0),
        "Q5_1" => Some(DType::Q5_1),
        "Q8_0" => Some(DType::Q8_0),
        "Q2_K" => Some(DType::Q2K),
        "Q3_K" => Some(DType::Q3K),
        "Q4_K" => Some(DType::Q4K),
        "Q5_K" => Some(DType::Q5K),
        "Q6_K" => Some(DType::Q6K),
        _ => None,
    }
}

/// Validation verdict — the C10 compat report. `structural` defects make
/// the forward pass impossible (missing tensors, hybrid graph); `semantic`
/// defects mean output would be wrong rather than absent (downgradeable to
/// warnings by TENSORHIVE_UNSAFE_RUN for research, never silent).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct CompatReport {
    pub structural: Vec<String>,
    pub semantic: Vec<String>,
    /// Matmul-weight dtypes with no kernel-dtype mapping at all (IQ-quants
    /// and friends) — these tensors cannot be multiplied by anything.
    pub unmapped_dtypes: BTreeSet<String>,
    /// First non-accelerated operator-plan entry per backend family, for
    /// the speed axis. Informational only — never a blocker.
    pub first_cpu_gap: Option<String>,
    pub first_cuda_gap: Option<String>,
}

impl CompatReport {
    pub fn runnable(&self) -> bool {
        self.structural.is_empty() && self.semantic.is_empty()
    }
    /// The single most important problem, for one-line reporting.
    pub fn first_blocker(&self) -> Option<&str> {
        self.structural
            .first()
            .or_else(|| self.semantic.first())
            .map(|s| s.as_str())
    }
}

/// Validate a compiled recipe against the support registry. Rules mirror
/// `Model::check_runnable`; that function delegates here, so there is one
/// rule set. Ordering matches the load-time scan so the "first blocker" is
/// the same defect offline and at load.
pub fn validate(r: &Recipe) -> CompatReport {
    let mut rep = CompatReport::default();

    if r.arch == "deepseek2" {
        rep.semantic.push(
            "deepseek2 requires MLA (multi-head latent attention) with absorbed \
             projections; this engine implements no MLA path — generic attention \
             over these weights is not deepseek2 and its logits are wrong by \
             construction"
                .to_string(),
        );
    }
    if r.arch == "qwen4exp" {
        rep.structural.push(
            "qwen4exp combines hybrid SSM/GDN layers, QSA compressed attention, \
             hyper-connections and PLE n-gram embeddings; the generic forward \
             pass cannot execute that graph — use the dedicated qwen4exp engine \
             (the engine implements it; this validator guards the generic path)"
                .to_string(),
        );
    }
    if r.family == Family::HybridLike {
        rep.structural.push(format!(
            "architecture '{}' is a hybrid (no blk.0.attn_q.weight); dense/MoE \
             transformer attention only",
            r.arch
        ));
    }

    // Per-layer tensor contract — every layer, not just layer 0: a plain
    // first layer with an unsupported operation deeper in must be caught.
    for l in 0..r.n_layer {
        for required in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"] {
            if !r.has(&format!("blk.{l}.{required}")) {
                rep.structural.push(format!(
                    "layer {l} is missing blk.{l}.{required}: hybrid or nonstandard architecture"
                ));
            }
        }
        if r.arch == "muse-glimmer" {
            // These tensors are not optional decoration in Muse: omitting any
            // one changes the graph semantics (QK norm, output gate, or the
            // sandwich norms), so a partial inventory is structural corruption.
            for required in [
                "attn_gate.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "post_attention_norm.weight",
                "post_ffw_norm.weight",
            ] {
                if !r.has(&format!("blk.{l}.{required}")) {
                    rep.structural.push(format!(
                        "layer {l} is missing blk.{l}.{required}: incomplete Muse Glimmer layer"
                    ));
                }
            }
        }
        // FFN contract per layer: EITHER a complete dense gated FFN OR a
        // complete MoE block (router + expert superblocks). DeepSeek-style
        // models mix both — first layers dense, the rest MoE — so requiring
        // one shape globally would reject them falsely; requiring nothing
        // per-layer would let fragments through.
        if r.family != Family::HybridLike {
            let dense_missing: Vec<String> = ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]
                .iter()
                .map(|s| format!("blk.{l}.{s}"))
                .filter(|n| !r.has(n))
                .collect();
            let moe_missing: Vec<String> = ["ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
                .iter()
                .map(|s| format!("blk.{l}.{s}"))
                .filter(|n| !r.has(n))
                .collect();
            if !dense_missing.is_empty() && !moe_missing.is_empty() {
                // Neither shape complete. Name the gap of the shape the layer
                // was evidently meant to have: the one with pieces present.
                // A bare layer in an MoE model defaults to the MoE reading —
                // in a pure-MoE family most layers are experts.
                let dense_present = 3 - dense_missing.len();
                let moe_present = 4 - moe_missing.len();
                let meant_moe = moe_present > 0 || (dense_present == 0 && r.is_moe());
                if meant_moe {
                    rep.structural.push(format!(
                        "layer {l} is missing MoE pieces: {}",
                        moe_missing.join(", ")
                    ));
                } else {
                    rep.structural.push(format!(
                        "layer {l} is missing {}: ungated or nonstandard FFN",
                        dense_missing.join(", ")
                    ));
                }
            }
        }
        // Biases no forward path applies.
        for suffix in ["ffn_gate.bias", "ffn_up.bias", "ffn_down.bias", "attn_output.bias"] {
            if r.has(&format!("blk.{l}.{suffix}")) {
                rep.semantic.push(format!(
                    "blk.{l}.{suffix}: FFN/output-projection biases are not applied by any forward path"
                ));
            }
        }
        for suffix in ["ffn_gate_inp.bias", "exp_weights_b.weight"] {
            if r.has(&format!("blk.{l}.{suffix}")) {
                rep.semantic.push(format!(
                    "blk.{l}.{suffix}: router correction bias is not implemented (routing would ignore it)"
                ));
            }
        }
    }

    if !matches!(r.rope_scale_type.as_str(), "none" | "linear" | "llama3" | "") {
        rep.semantic.push(format!(
            "{}.rope.scaling.type='{}': only none/linear/llama3 are implemented \
             (yarn and others would silently misrotate past the original context)",
            r.arch, r.rope_scale_type
        ));
    }
    if !KNOWN_ARCHS.contains(&r.arch.as_str()) {
        rep.semantic.push(format!(
            "general.architecture='{}' is not in the semantics registry: activation, \
             norm type, rope pairing and embedding scaling would be guessed",
            r.arch
        ));
    }
    for key in &r.softcap_keys {
        rep.semantic.push(format!(
            "{key}: softcapped attention/final logits are not implemented"
        ));
    }
    if r.sliding_window > 0 && r.swa_pattern == 0 {
        rep.semantic.push(format!(
            "{}.attention.sliding_window={} without sliding_window_pattern: \
             the local/global layer assignment is unknown for this family",
            r.arch, r.sliding_window
        ));
    }

    // Operator plan vs the kernel registry: which matmul dtypes exist at
    // all, and where the first non-accelerated combination sits.
    let mut dtypes: Vec<DType> = Vec::new();
    for &t in &r.matmul_dtypes {
        match plan_dtype(t) {
            Some(dt) => {
                if !dtypes.contains(&dt) {
                    dtypes.push(dt);
                }
            }
            None => {
                rep.unmapped_dtypes.insert(crate::passport::dtype_label(t));
            }
        }
    }
    if !rep.unmapped_dtypes.is_empty() {
        rep.semantic.push(format!(
            "matmul-weight dtypes {:?} have no kernel mapping — those tensors \
             cannot be multiplied by any forward path",
            rep.unmapped_dtypes
        ));
    }
    let mut plan: Vec<(Op, DType, Shape)> = Vec::new();
    for dt in &dtypes {
        plan.push((Op::Matvec, *dt, Shape::Decode1));
        plan.push((Op::Matmul, *dt, Shape::WideBatch));
    }
    plan.push((Op::Attention, DType::F32, Shape::Decode1));
    plan.push((Op::Attention, DType::F32, Shape::WideBatch));
    plan.push((Op::RmsNorm, DType::F32, Shape::Decode1));
    plan.push((Op::Rope, DType::F32, Shape::Decode1));
    plan.push((Op::KvStore, DType::F32, Shape::Decode1));

    let cpu_family: &[Backend] = &[Backend::CpuVnni, Backend::CpuSimd, Backend::CpuScalar];
    let cuda_family: &[Backend] = &[
        Backend::CudaDp4a,
        Backend::CudaCustom,
        Backend::CudaMmq,
        Backend::CudaCublas,
    ];
    rep.first_cpu_gap = capreg::first_missing_any(&plan, cpu_family)
        .map(|(op, dt, shape, st)| format!("{op:?}/{dt:?}/{shape:?} is {st:?}"));
    rep.first_cuda_gap = capreg::first_missing_any(&plan, cuda_family)
        .map(|(op, dt, shape, st)| format!("{op:?}/{dt:?}/{shape:?} is {st:?}"));
    rep
}
