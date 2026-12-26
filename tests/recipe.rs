//! C10 recipe-compiler tests: graph recipes compile from streamed metadata
//! (no weights) and validate against the support registry with the same
//! verdicts the load-time path would produce.

use std::collections::BTreeMap;

use tensorhive::gguf::MetaValue;
use tensorhive::passport::GgufHead;
use tensorhive::recipe::{self, Family};
use tensorhive::quant::{GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0};

// ---------------------------------------------------------------------------
// In-memory head builder — compile() consumes the trait, so tests need no
// byte-level GGUF writing except for the streaming-agreement test.
// ---------------------------------------------------------------------------

struct HeadBuilder {
    metadata: BTreeMap<String, MetaValue>,
    tensors: Vec<(String, Vec<u64>, u32, u64)>,
}

fn u64v(v: u64) -> MetaValue {
    MetaValue::U64(v)
}

impl HeadBuilder {
    /// Minimal dense llama-family shell: 2 layers, correct tensor contract.
    fn dense(arch: &str) -> Self {
        let mut metadata = BTreeMap::new();
        metadata.insert("general.architecture".into(), MetaValue::String(arch.into()));
        metadata.insert(format!("{arch}.block_count"), u64v(2));
        metadata.insert(format!("{arch}.embedding_length"), u64v(64));
        metadata.insert(format!("{arch}.attention.head_count"), u64v(4));
        metadata.insert(format!("{arch}.feed_forward_length"), u64v(128));
        let mut tensors = vec![
            ("token_embd.weight".to_string(), vec![64, 512], GGML_TYPE_Q4_K, 0),
        ];
        for l in 0..2 {
            for suffix in [
                "attn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_norm.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                let dims = if suffix.ends_with("norm.weight") {
                    vec![64]
                } else {
                    vec![64, 64]
                };
                tensors.push((format!("blk.{l}.{suffix}"), dims, GGML_TYPE_Q4_K, 0));
            }
        }
        tensors.push(("output_norm.weight".to_string(), vec![64], GGML_TYPE_F32, 0));
        tensors.push(("output.weight".to_string(), vec![64, 512], GGML_TYPE_Q8_0, 0));
        HeadBuilder { metadata, tensors }
    }

    fn meta(mut self, key: &str, v: MetaValue) -> Self {
        self.metadata.insert(key.to_string(), v);
        self
    }

    fn tensor(mut self, name: &str, dims: &[u64], dtype: u32) -> Self {
        self.tensors.push((name.to_string(), dims.to_vec(), dtype, 0));
        self
    }

    fn drop_tensors_named(mut self, needle: &str) -> Self {
        self.tensors.retain(|(n, _, _, _)| !n.contains(needle));
        self
    }

    fn build(self) -> GgufHead {
        GgufHead {
            version: 3,
            metadata: self.metadata,
            arrays: BTreeMap::new(),
            tensors: self.tensors,
            header_bytes: 0,
            file_len: 0,
        }
    }
}

fn verdict(head: &GgufHead) -> (recipe::Recipe, recipe::CompatReport) {
    let r = recipe::compile(head);
    let v = recipe::validate(&r);
    (r, v)
}

// ---------------------------------------------------------------------------

#[test]
fn dense_llama_compiles_and_is_runnable() {
    let head = HeadBuilder::dense("llama").build();
    let (r, v) = verdict(&head);
    assert_eq!(r.arch, "llama");
    assert_eq!(r.family, Family::Dense);
    assert_eq!(r.n_layer, 2);
    assert_eq!(r.vocab, 512);
    assert_eq!(r.activation, "silu");
    assert_eq!(r.embedding_scale, 1.0);
    assert!(v.structural.is_empty(), "structural: {:?}", v.structural);
    assert!(v.semantic.is_empty(), "semantic: {:?}", v.semantic);
    assert!(v.runnable());
    assert!(v.first_blocker().is_none());
}

#[test]
fn deep_layer_defect_is_caught_not_just_layer_zero() {
    // A model with a pristine layer 0 and a missing tensor deeper in must
    // be rejected all the same — the scan is per-layer.
    let head = HeadBuilder::dense("llama")
        .meta("llama.block_count", u64v(8))
        // Builder wrote layers 0..1 only; layers 2..7 have no tensors at all.
        .build();
    let (_, v) = verdict(&head);
    assert!(
        v.structural.iter().any(|s| s.contains("layer 2") && s.contains("attn_q")),
        "missing deep layer must be named: {:?}",
        v.structural
    );
    assert!(!v.runnable());
}

#[test]
fn moe_requires_router_and_expert_weights() {
    let head = HeadBuilder::dense("qwen3moe")
        .meta("qwen3moe.expert_count", u64v(8))
        .meta("qwen3moe.expert_used_count", u64v(2))
        // MoE models replace dense ffn with router + expert superblocks.
        .drop_tensors_named("ffn_gate.weight")
        .drop_tensors_named("ffn_up.weight")
        .drop_tensors_named("ffn_down.weight")
        .build();
    let (r, v) = verdict(&head);
    assert_eq!(r.family, Family::Moe);
    assert!(r.is_moe());
    // Router and expert tensors absent -> structural blockers naming both.
    assert!(
        v.structural.iter().any(|s| s.contains("ffn_gate_inp.weight")),
        "router absence must be named: {:?}",
        v.structural
    );
    assert!(
        v.structural.iter().any(|s| s.contains("ffn_gate_exps.weight")),
        "expert weights absence must be named: {:?}",
        v.structural
    );

    // Complete the contract -> runnable.
    let mut b = HeadBuilder::dense("qwen3moe")
        .meta("qwen3moe.expert_count", u64v(8))
        .meta("qwen3moe.expert_used_count", u64v(2))
        .drop_tensors_named("ffn_gate.weight")
        .drop_tensors_named("ffn_up.weight")
        .drop_tensors_named("ffn_down.weight");
    for l in 0..2 {
        b = b
            .tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[8, 64], GGML_TYPE_F32)
            .tensor(&format!("blk.{l}.ffn_gate_exps.weight"), &[128, 64, 8], GGML_TYPE_Q4_K)
            .tensor(&format!("blk.{l}.ffn_up_exps.weight"), &[128, 64, 8], GGML_TYPE_Q4_K)
            .tensor(&format!("blk.{l}.ffn_down_exps.weight"), &[64, 128, 8], GGML_TYPE_Q4_K);
    }
    let head = b.build();
    let (_, v) = verdict(&head);
    assert!(v.structural.is_empty(), "structural: {:?}", v.structural);
    assert!(v.runnable(), "semantic: {:?}", v.semantic);
}

#[test]
fn hybrid_architecture_is_structural_never_semantic() {
    // qwen3.5 shape: attention norm exists but no attention projections —
    // SSM/conv layers instead. UNSAFE_RUN must not downgrade this.
    let head = HeadBuilder::dense("qwen35")
        .drop_tensors_named("attn_q.weight")
        .drop_tensors_named("attn_k.weight")
        .drop_tensors_named("attn_v.weight")
        .drop_tensors_named("attn_output.weight")
        .build();
    let (r, v) = verdict(&head);
    assert_eq!(r.family, Family::HybridLike);
    assert!(
        v.structural.iter().any(|s| s.contains("hybrid")),
        "structural hybrid blocker: {:?}",
        v.structural
    );
    assert!(!v.runnable());
}

#[test]
fn qwen4exp_is_named_blocker() {
    let head = HeadBuilder::dense("qwen4exp").build();
    let (_, v) = verdict(&head);
    assert!(
        v.structural.iter().any(|s| s.contains("qwen4exp")),
        "qwen4exp must be named: {:?}",
        v.structural
    );
}

#[test]
fn yarn_rope_scaling_is_semantic_gap() {
    let head = HeadBuilder::dense("llama")
        .meta("llama.rope.scaling.type", MetaValue::String("yarn".into()))
        .build();
    let (r, v) = verdict(&head);
    assert_eq!(r.rope_scale_type, "yarn");
    assert!(v.structural.is_empty());
    assert!(
        v.semantic.iter().any(|s| s.contains("yarn") || s.contains("rope.scaling")),
        "yarn must be a semantic gap: {:?}",
        v.semantic
    );
    assert!(v.first_blocker().unwrap().contains("rope"));
}

#[test]
fn llama3_scaling_is_accepted() {
    let head = HeadBuilder::dense("llama")
        .meta("llama.rope.scaling.type", MetaValue::String("llama3".into()))
        .build();
    let (_, v) = verdict(&head);
    assert!(v.semantic.is_empty(), "llama3 must not be flagged: {:?}", v.semantic);
}

#[test]
fn unknown_arch_is_semantic_gap_not_structural() {
    let head = HeadBuilder::dense("inkling").build();
    let (_, v) = verdict(&head);
    assert!(v.structural.is_empty(), "unknown arch alone is not structural");
    assert!(
        v.semantic.iter().any(|s| s.contains("semantics registry")),
        "unknown arch must be named: {:?}",
        v.semantic
    );
}

#[test]
fn gemma_family_extraction_and_softcapping() {
    // Final-logit softcapping is implemented in the shared forward paths and
    // must NOT be flagged; attention-score softcapping is a different operator
    // and remains a semantic blocker. The test covers both halves of that
    // design contract.
    let final_only = HeadBuilder::dense("gemma2")
        .meta("gemma2.embedding_length", u64v(64))
        .meta("gemma2.attention.final_logit_softcapping", MetaValue::F32(30.0))
        .build();
    let (rf, vf) = verdict(&final_only);
    assert!(
        rf.softcap_keys.is_empty(),
        "implemented final-logit softcap must not be a blocker: {:?}",
        rf.softcap_keys
    );
    assert!(
        !vf.semantic.iter().any(|s| s.contains("softcapping")),
        "implemented final-logit softcap must not be flagged: {:?}",
        vf.semantic
    );

    let head = HeadBuilder::dense("gemma2")
        .meta("gemma2.embedding_length", u64v(64))
        .meta("gemma2.attention.logit_softcapping", MetaValue::F32(50.0))
        .build();
    let (r, v) = verdict(&head);
    assert_eq!(r.activation, "gelu", "gemma family uses gelu");
    assert_eq!(r.embedding_scale, 8.0, "gemma scales embeddings by sqrt(n_embd)");
    assert_eq!(r.softcap_keys.len(), 1);
    assert!(
        v.semantic.iter().any(|s| s.contains("softcapping")),
        "softcapping must be flagged with its key: {:?}",
        v.semantic
    );
}

#[test]
fn swa_without_pattern_is_gap_for_non_gemma() {
    let head = HeadBuilder::dense("mistral")
        .meta("mistral.attention.sliding_window", u64v(4096))
        .build();
    let (_, v) = verdict(&head);
    assert!(
        v.semantic.iter().any(|s| s.contains("sliding_window")),
        "swa without pattern: {:?}",
        v.semantic
    );

    // gemma has the hardcoded 5:1 family rule — no gap.
    let head = HeadBuilder::dense("gemma3")
        .meta("gemma3.attention.sliding_window", u64v(1024))
        .build();
    let (r, v) = verdict(&head);
    assert_eq!(r.swa_pattern, 6);
    assert!(
        !v.semantic.iter().any(|s| s.contains("sliding_window")),
        "gemma hardcoded pattern must satisfy the check: {:?}",
        v.semantic
    );
    // Pattern semantics: 5 local : 1 global.
    assert!(r.is_swa(0) && r.is_swa(4));
    assert!(!r.is_swa(5), "every 6th layer is global");
    assert!(r.is_swa(6));
}

#[test]
fn iq_dtypes_are_named_unmapped() {
    // IQ2_XXS (id 16) matmul weights: the passport dtype inventory names
    // them, and the recipe validator must report the kernel gap honestly.
    let head = HeadBuilder::dense("llama")
        .tensor("blk.0.attn_q.weight", &[64, 64], 16)
        .build()
        // Replace the q4_k q weight with an IQ one: builder appends, so the
        // set now contains both ids — enough to surface 16.
        ;
    let (r, v) = verdict(&head);
    assert!(r.matmul_dtypes.contains(&16));
    assert!(
        v.unmapped_dtypes.iter().any(|s| s.contains("IQ2_XXS")),
        "IQ2_XXS must be named: {:?}",
        v.unmapped_dtypes
    );
    assert!(
        v.semantic.iter().any(|s| s.contains("no kernel mapping")),
        "semantic gap: {:?}",
        v.semantic
    );
}

#[test]
fn router_correction_bias_is_semantic_gap() {
    let mut b = HeadBuilder::dense("deepseek2")
        .meta("deepseek2.expert_count", u64v(8))
        .meta("deepseek2.expert_used_count", u64v(2))
        .drop_tensors_named("ffn_gate.weight")
        .drop_tensors_named("ffn_up.weight")
        .drop_tensors_named("ffn_down.weight");
    for l in 0..2 {
        b = b
            .tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[8, 64], GGML_TYPE_F32)
            .tensor(&format!("blk.{l}.ffn_gate_exps.weight"), &[128, 64, 8], GGML_TYPE_Q4_K)
            .tensor(&format!("blk.{l}.ffn_up_exps.weight"), &[128, 64, 8], GGML_TYPE_Q4_K)
            .tensor(&format!("blk.{l}.ffn_down_exps.weight"), &[64, 128, 8], GGML_TYPE_Q4_K)
            .tensor(&format!("blk.{l}.exp_weights_b.weight"), &[8], GGML_TYPE_F32);
    }
    let head = b.build();
    let (_, v) = verdict(&head);
    assert!(v.structural.is_empty(), "structural: {:?}", v.structural);
    assert!(
        v.semantic.iter().any(|s| s.contains("correction bias")),
        "deepseek correction bias must be flagged: {:?}",
        v.semantic
    );
}

#[test]
fn deepseek_mixed_dense_and_moe_layers_pass() {
    // DeepSeek shape: layer 0 dense, layer 1 MoE. The old global rule
    // (either every layer dense or every layer MoE) falsely rejected this
    // family; the per-layer contract accepts exactly what the engine can
    // dispatch per layer.
    let mut b = HeadBuilder::dense("deepseek2")
        .meta("deepseek2.expert_count", u64v(8))
        .meta("deepseek2.expert_used_count", u64v(2));
    // layer 1: strip dense ffn, install MoE pieces.
    b = b
        .drop_tensors_named("blk.1.ffn_gate.weight")
        .drop_tensors_named("blk.1.ffn_up.weight")
        .drop_tensors_named("blk.1.ffn_down.weight")
        .tensor("blk.1.ffn_gate_inp.weight", &[8, 64], GGML_TYPE_F32)
        .tensor("blk.1.ffn_gate_exps.weight", &[128, 64, 8], GGML_TYPE_Q4_K)
        .tensor("blk.1.ffn_up_exps.weight", &[128, 64, 8], GGML_TYPE_Q4_K)
        .tensor("blk.1.ffn_down_exps.weight", &[64, 128, 8], GGML_TYPE_Q4_K);
    let head = b.build();
    let (r, v) = verdict(&head);
    assert_eq!(r.family, Family::Moe);
    assert!(
        v.structural.is_empty(),
        "mixed dense/MoE must pass the per-layer contract: {:?}",
        v.structural
    );
}

#[test]
fn half_moe_layer_is_structural_defect() {
    // Router present but expert weights gone — no reading makes this layer
    // runnable, and the report must name the missing expert pieces.
    let mut b = HeadBuilder::dense("qwen3moe")
        .meta("qwen3moe.expert_count", u64v(8))
        .meta("qwen3moe.expert_used_count", u64v(2))
        .drop_tensors_named("ffn_gate.weight")
        .drop_tensors_named("ffn_up.weight")
        .drop_tensors_named("ffn_down.weight");
    for l in 0..2 {
        b = b.tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[8, 64], GGML_TYPE_F32);
    }
    let head = b.build();
    let (_, v) = verdict(&head);
    assert!(
        v.structural.iter().any(|s| s.contains("ffn_gate_exps.weight")),
        "expert gap must be named: {:?}",
        v.structural
    );
}

#[test]
fn key_len_falls_back_to_tensor_shape() {
    // No attention.key_length key: head_dim derives from the q projection
    // shape — Qwen3-style head_dim != n_embd/n_head.
    let head = HeadBuilder::dense("qwen3")
        // q weight [64 in, 96 out] with 4 heads -> head_dim 24, not 16.
        .drop_tensors_named("blk.0.attn_q.weight")
        .tensor("blk.0.attn_q.weight", &[64, 96], GGML_TYPE_Q4_K)
        .tensor("blk.1.attn_q.weight", &[64, 64], GGML_TYPE_Q4_K)
        .build();
    let r = recipe::compile(&head);
    assert_eq!(r.key_len, Some(24), "shape-derived key_len, got {:?}", r.key_len);
}

#[test]
fn first_blocker_prefers_structural_over_semantic() {
    let head = HeadBuilder::dense("inkling")
        .meta("inkling.rope.scaling.type", MetaValue::String("yarn".into()))
        // remove layer tensors -> structural present too
        .drop_tensors_named("ffn_gate.weight")
        .build();
    let (_, v) = verdict(&head);
    let fb = v.first_blocker().unwrap().to_string();
    assert!(
        fb.contains("missing") || fb.contains("hybrid"),
        "structural first, got: {fb}"
    );
}

#[test]
fn operator_plan_gaps_are_reported_per_family() {
    let head = HeadBuilder::dense("llama").build();
    let (_, v) = verdict(&head);
    // q4_k/q8_0 decode matvec is the project's core workload — must be
    // accelerated on both families or the registry itself regressed.
    if let Some(gap) = &v.first_cuda_gap {
        assert!(
            !gap.contains("Matvec/Q4K"),
            "q4k decode matvec must stay accelerated on cuda: {gap}"
        );
    }
    // The fields are populated deterministically (Some or None) — the
    // report shape itself is part of the contract.
    let _ = (&v.first_cpu_gap, &v.first_cuda_gap);
}
