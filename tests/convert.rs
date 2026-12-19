//! W0 converter tests: synthetic safetensors kits → GGUF → verification
//! through the engine's own loader and the C10 rule set. The strongest
//! artifact test available: a converted kit must pass Model::open and
//! check_runnable exactly like a natively-converted GGUF.

use tensorhive::convert::{self, HfConfig};
use tensorhive::safetensors::StModel;

// ---------------------------------------------------------------------------
// Fixture builders
// ---------------------------------------------------------------------------

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
        .collect()
}

/// Serialize a safetensors file: name -> (dtype, shape, payload).
fn write_safetensors(
    path: &std::path::Path,
    tensors: &[(&str, &str, &[u64], Vec<u8>)],
) {
    let mut header = String::from("{");
    let mut data: Vec<u8> = Vec::new();
    let mut entries = Vec::new();
    for (name, dtype, shape, payload) in tensors {
        let begin = data.len() as u64;
        data.extend_from_slice(payload);
        let end = data.len() as u64;
        let shape_str = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_str}],\"data_offsets\":[{begin},{end}]}}"
        ));
    }
    header.push_str(&entries.join(","));
    header.push('}');
    let mut out = Vec::new();
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

fn write_config(dir: &std::path::Path, model_type: &str, extra: &str) {
    let base = format!(
        r#"{{"model_type":"{model_type}","hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":16,"rope_theta":10000.0,"rms_norm_eps":1e-5,"max_position_embeddings":128,"vocab_size":8,"bos_token_id":1,"eos_token_id":2{extra}}}"#
    );
    std::fs::write(dir.join("config.json"), base).unwrap();
}

fn write_tokenizer(dir: &std::path::Path) {
    let j = r#"{
      "model": {"type":"BPE","vocab":{"<unk>":0,"<s>":1,"</s>":2,"a":3,"b":4,"c":5,"ab":6,"abc":7},"merges":["a b","ab c"]},
      "added_tokens": [
        {"id":0,"content":"<unk>","special":true},
        {"id":1,"content":"<s>","special":true},
        {"id":2,"content":"</s>","special":true}
      ]
    }"#;
    std::fs::write(dir.join("tokenizer.json"), j).unwrap();
}

/// Dense 1-layer llama-family kit: every tensor the engine contract needs.
fn dense_kit() -> Vec<(&'static str, &'static str, &'static [u64], Vec<u8>)> {
    vec![
        ("model.embed_tokens.weight", "F32", &[8, 8], f32_bytes(&[0.01; 64])),
        ("model.layers.0.input_layernorm.weight", "F32", &[8], f32_bytes(&[1.0; 8])),
        ("model.layers.0.self_attn.q_proj.weight", "F32", &[8, 8], f32_bytes(&[0.02; 64])),
        ("model.layers.0.self_attn.k_proj.weight", "F32", &[8, 8], f32_bytes(&[0.03; 64])),
        ("model.layers.0.self_attn.v_proj.weight", "F32", &[8, 8], f32_bytes(&[0.04; 64])),
        ("model.layers.0.self_attn.o_proj.weight", "F32", &[8, 8], f32_bytes(&[0.05; 64])),
        ("model.layers.0.post_attention_layernorm.weight", "F32", &[8], f32_bytes(&[1.0; 8])),
        ("model.layers.0.mlp.gate_proj.weight", "F32", &[16, 8], f32_bytes(&[0.06; 128])),
        ("model.layers.0.mlp.up_proj.weight", "F32", &[16, 8], f32_bytes(&[0.07; 128])),
        ("model.layers.0.mlp.down_proj.weight", "F32", &[8, 16], f32_bytes(&[0.08; 128])),
        ("model.norm.weight", "F32", &[8], f32_bytes(&[1.0; 8])),
        ("lm_head.weight", "F32", &[8, 8], f32_bytes(&[0.09; 64])),
    ]
}

// ---------------------------------------------------------------------------

#[test]
fn parses_minimal_file_and_validates_structure() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("model.safetensors");
    write_safetensors(&p, &[("t", "F32", &[2, 2], f32_bytes(&[1.0, 2.0, 3.0, 4.0]))]);
    let m = StModel::open_dir(dir.path()).unwrap();
    let (info, bytes) = m.tensor("t").unwrap();
    assert_eq!(info.shape, vec![2, 2]);
    assert_eq!(bytes.len(), 16);
    assert_eq!(f32::from_le_bytes(bytes[0..4].try_into().unwrap()), 1.0);
}

#[test]
fn corrupt_shape_dtype_mismatch_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("model.safetensors");
    // shape says 4 f32 = 16 bytes, payload is 12 — must fail at open.
    write_safetensors(&p, &[("t", "F32", &[2, 2], f32_bytes(&[1.0, 2.0, 3.0]))]);
    assert!(StModel::open_dir(dir.path()).is_err());
}

#[test]
fn name_mapping_rules() {
    use tensorhive::convert::{map_name, Target};
    assert_eq!(
        map_name("model.layers.3.self_attn.q_proj.weight", "qwen3"),
        Target::Direct("blk.3.attn_q.weight".into())
    );
    assert_eq!(
        map_name("model.layers.0.mlp.experts.5.gate_proj.weight", "qwen3_moe"),
        Target::ExpertPart { layer: 0, expert: 5, kind: convert::ExpertKind::Gate }
    );
    // mixtral w1/w2/w3 = gate/down/up — NOT the qwen order.
    assert_eq!(
        map_name("model.layers.2.block_sparse_moe.experts.1.w2.weight", "mixtral"),
        Target::ExpertPart { layer: 2, expert: 1, kind: convert::ExpertKind::Down }
    );
    assert_eq!(
        map_name("model.layers.2.block_sparse_moe.gate.weight", "mixtral"),
        Target::Direct("blk.2.ffn_gate_inp.weight".into())
    );
    // Vision tower is skipped, never mapped.
    assert!(matches!(
        map_name("model.vision_tower.encoder.weight", "qwen3"),
        Target::Skip(_)
    ));
}

#[test]
fn bf16_to_f16_is_exact() {
    // bf16 values are exactly representable in f16 (8 vs 10 mantissa bits),
    // so the conversion must round-trip through f32 without drift.
    let vals: Vec<f32> = vec![0.5, -1.25, 3.0, 100.0, 0.001];
    let bf16 = bf16_bytes(&vals);
    let f16 = convert::bf16_to_f16_bytes(&bf16).unwrap();
    for (i, v) in vals.iter().enumerate() {
        let got = half::f16::from_le_bytes([f16[i * 2], f16[i * 2 + 1]]).to_f32();
        let expect = half::bf16::from_f32(*v).to_f32();
        assert_eq!(got, expect, "value {v} drifted");
    }
}

#[test]
fn rope_permutation_interleaves_halves() {
    // 2 heads × 4 dim: rows per head [a0 a1 a2 a3] become [a0 a2 a1 a3] —
    // first-half and second-half rows interleaved (llama.cpp logic).
    let rows = 8usize; // 2 heads × hd 4
    let cols = 1usize;
    let mut data = Vec::new();
    for r in 0..rows {
        data.extend_from_slice(&(r as u16).to_le_bytes());
    }
    let out = convert::permute_rope_rows(&data, rows, cols, 2, 2).unwrap();
    let row = |i: usize| u16::from_le_bytes([out[i * 2], out[i * 2 + 1]]);
    // head 0 source rows 0..3 (halves 0,1 | 2,3) → dst interleave 0,2,1,3
    assert_eq!((row(0), row(1), row(2), row(3)), (0, 2, 1, 3));
    // head 1 source rows 4..7 → same relative order
    assert_eq!((row(4), row(5), row(6), row(7)), (4, 6, 5, 7));
}

#[test]
fn converts_dense_kit_and_passes_engine_gate() {
    let dir = tempfile::tempdir().unwrap();
    write_config(dir.path(), "llama", "");
    write_tokenizer(dir.path());
    write_safetensors(&dir.path().join("model.safetensors"), &dense_kit());
    let out = dir.path().join("out.gguf");
    let rep = convert::convert_dir(dir.path(), &out).unwrap();
    assert!(rep.skipped.is_empty(), "skipped: {:?}", rep.skipped);
    assert_eq!(rep.arch, "llama");

    // The artifact must be a valid GGUF for the ENGINE's own loader.
    let g = tensorhive::gguf::Gguf::open(&out).unwrap();
    assert_eq!(g.get_str("general.architecture"), Some("llama"));
    assert_eq!(g.get_u64("llama.block_count"), Some(1));
    assert!(g.tensor("blk.0.attn_q.weight").is_some());
    assert!(g.tensor("blk.0.ffn_gate.weight").is_some());
    assert!(g.tensor("output.weight").is_some());
    // Tokenizer metadata present.
    assert!(g.get_array("tokenizer.ggml.tokens").is_some());

    // Dim reversal: hf q_proj [8,8] is square — use the mlp gate [16,8]:
    // ggml dims must be [in=8, out=16].
    let gate = g.tensor("blk.0.ffn_gate.weight").unwrap();
    assert_eq!(gate.dims, vec![8, 16], "ggml dims reverse the HF shape");

    // C10 verdict through the production rule path.
    let recipe = tensorhive::recipe::compile(&g);
    let rep2 = tensorhive::recipe::validate(&recipe);
    assert!(rep2.structural.is_empty(), "structural: {:?}", rep2.structural);
    assert!(rep2.runnable(), "semantic: {:?}", rep2.semantic);

    // And the load-time gate itself — same rules, live path.
    let m = tensorhive::model::Model::open(&out).unwrap();
    m.check_runnable().unwrap();
}

#[test]
fn moe_experts_fuse_in_order() {
    let dir = tempfile::tempdir().unwrap();
    write_config(
        dir.path(),
        "qwen3_moe",
        r#","num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":16"#,
    );
    write_tokenizer(dir.path());
    let mut kit: Vec<_> = dense_kit();
    // Replace dense mlp with router + 2 experts, distinct byte patterns.
    kit.retain(|(n, _, _, _)| !n.contains("mlp."));
    kit.push(("model.layers.0.mlp.gate.weight", "F32", &[2, 8], f32_bytes(&[0.5; 16])));
    for e in 0..2u8 {
        let v = 0.1 + e as f32;
        kit.push(("model.layers.0.mlp.experts.0.gate_proj.weight", "F32", &[16, 8], f32_bytes(&[v; 128])));
        let _ = e;
    }
    // build explicitly: expert 0 = 0.1, expert 1 = 0.2 pattern in gate only
    kit.retain(|(n, _, _, _)| !n.contains("experts"));
    kit.push(("model.layers.0.mlp.experts.0.gate_proj.weight", "F32", &[16, 8], f32_bytes(&[0.1; 128])));
    kit.push(("model.layers.0.mlp.experts.1.gate_proj.weight", "F32", &[16, 8], f32_bytes(&[0.2; 128])));
    kit.push(("model.layers.0.mlp.experts.0.up_proj.weight", "F32", &[16, 8], f32_bytes(&[0.1; 128])));
    kit.push(("model.layers.0.mlp.experts.1.up_proj.weight", "F32", &[16, 8], f32_bytes(&[0.2; 128])));
    kit.push(("model.layers.0.mlp.experts.0.down_proj.weight", "F32", &[8, 16], f32_bytes(&[0.1; 128])));
    kit.push(("model.layers.0.mlp.experts.1.down_proj.weight", "F32", &[8, 16], f32_bytes(&[0.2; 128])));
    write_safetensors(&dir.path().join("model.safetensors"), &kit);

    let out = dir.path().join("moe.gguf");
    convert::convert_dir(dir.path(), &out).unwrap();
    let g = tensorhive::gguf::Gguf::open(&out).unwrap();
    let fused = g.tensor("blk.0.ffn_gate_exps.weight").expect("fused gate experts");
    // ggml dims [embd=8, ff=16, experts=2].
    assert_eq!(fused.dims, vec![8, 16, 2], "fused dims: {:?}", fused.dims);

    // Byte order: expert 0 block then expert 1 block (expert-major).
    // Weights are f16 after conversion; 0.1f32 → f16 bits.
    let bytes = g.tensor_bytes(fused).unwrap();
    let h0 = half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
    let first_of_e1 = 128 * 2; // 128 elems × 2 bytes
    let h1 = half::f16::from_le_bytes([bytes[first_of_e1], bytes[first_of_e1 + 1]]).to_f32();
    assert!((h0 - 0.1).abs() < 0.001, "expert0 first half: {h0}");
    assert!((h1 - 0.2).abs() < 0.001, "expert1 first half: {h1}");

    // Router present and f32 (norm/router policy).
    let router = g.tensor("blk.0.ffn_gate_inp.weight").unwrap();
    assert_eq!(router.dtype, tensorhive::quant::GGML_TYPE_F32);

    let recipe = tensorhive::recipe::compile(&g);
    let rep = tensorhive::recipe::validate(&recipe);
    assert!(rep.runnable(), "moe kit must pass: {:?}", rep.semantic);
}

#[test]
fn sharded_kit_converts_like_single_file() {
    // The 8-shard HF layout is the norm for real models — the conversion
    // must assemble the same artifact as if the tensors were in one file.
    let dir = tempfile::tempdir().unwrap();
    write_config(dir.path(), "llama", "");
    write_tokenizer(dir.path());
    let kit = dense_kit();
    let half = kit.len() / 2;
    let mut wm = String::new();
    for (i, (name, _, _, _)) in kit.iter().enumerate() {
        let shard = if i < half { "model-00001-of-00002.safetensors" } else { "model-00002-of-00002.safetensors" };
        wm.push_str(&format!("\"{name}\":\"{shard}\","));
    }
    let index = format!("{{\"metadata\":{{\"total_size\":0}},\"weight_map\":{{{}}}}}", wm.trim_end_matches(','));
    std::fs::write(dir.path().join("model.safetensors.index.json"), index).unwrap();
    write_safetensors(&dir.path().join("model-00001-of-00002.safetensors"), &kit[..half]);
    write_safetensors(&dir.path().join("model-00002-of-00002.safetensors"), &kit[half..]);

    let out = dir.path().join("sharded.gguf");
    let rep = convert::convert_dir(dir.path(), &out).unwrap();
    assert!(rep.skipped.is_empty(), "skipped: {:?}", rep.skipped);
    let g = tensorhive::gguf::Gguf::open(&out).unwrap();
    assert!(g.tensor("blk.0.attn_q.weight").is_some());
    assert!(g.tensor("output.weight").is_some());
    let recipe = tensorhive::recipe::compile(&g);
    assert!(tensorhive::recipe::validate(&recipe).runnable());
}

#[test]
fn sharded_index_missing_tensor_is_loud() {
    let dir = tempfile::tempdir().unwrap();
    let kit = dense_kit();
    write_safetensors(&dir.path().join("model-00001-of-00002.safetensors"), &kit);
    // index references a tensor the shard does not physically hold
    let index = r#"{"metadata":{"total_size":0},"weight_map":{"phantom.weight":"model-00001-of-00002.safetensors"}}"#;
    std::fs::write(dir.path().join("model.safetensors.index.json"), index).unwrap();
    std::fs::write(
        dir.path().join("model-00002-of-00002.safetensors"),
        std::fs::read(dir.path().join("model-00001-of-00002.safetensors")).unwrap(),
    )
    .unwrap();
    assert!(StModel::open_dir(dir.path()).is_err(), "phantom assignment must fail");
}

#[test]
fn incomplete_expert_set_refused() {
    let dir = tempfile::tempdir().unwrap();
    write_config(
        dir.path(),
        "qwen3_moe",
        r#","num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":16"#,
    );
    let mut kit: Vec<_> = dense_kit();
    kit.retain(|(n, _, _, _)| !n.contains("mlp."));
    kit.push(("model.layers.0.mlp.gate.weight", "F32", &[2, 8], f32_bytes(&[0.5; 16])));
    // only expert 0 of 2 — incomplete must be loud
    kit.push(("model.layers.0.mlp.experts.0.gate_proj.weight", "F32", &[16, 8], f32_bytes(&[0.1; 128])));
    write_safetensors(&dir.path().join("model.safetensors"), &kit);
    let out = dir.path().join("bad.gguf");
    let err = convert::convert_dir(dir.path(), &out).unwrap_err();
    assert!(format!("{err:#}").contains("incomplete expert set"), "{err:#}");
}

#[test]
fn unknown_model_type_refused_not_guessed() {
    let cfg_text = r#"{"model_type":"inkling","hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2}"#;
    let cfg = HfConfig::parse(cfg_text).unwrap();
    assert_eq!(cfg.model_type, "inkling");
    assert!(convert::gguf_arch(&cfg.model_type).is_none());
}

#[test]
fn nested_text_config_is_unwrapped() {
    let cfg = HfConfig::parse(
        r#"{"model_type":"qwen3_5","text_config":{"hidden_size":2560,"num_hidden_layers":36,"num_attention_heads":16,"model_type":"qwen3_5"}}"#,
    )
    .unwrap();
    assert_eq!(cfg.hidden_size, 2560);
    assert_eq!(cfg.num_layers, 36);
}

#[test]
fn tied_embeddings_omit_output_weight() {
    let dir = tempfile::tempdir().unwrap();
    write_config(dir.path(), "qwen3", r#","tie_word_embeddings":true"#);
    write_tokenizer(dir.path());
    let mut kit = dense_kit();
    kit.retain(|(n, _, _, _)| *n != "lm_head.weight");
    write_safetensors(&dir.path().join("model.safetensors"), &kit);
    let out = dir.path().join("tied.gguf");
    convert::convert_dir(dir.path(), &out).unwrap();
    let g = tensorhive::gguf::Gguf::open(&out).unwrap();
    assert!(g.tensor("output.weight").is_none(), "tied model must not write output.weight");
    assert_eq!(g.get_str("general.architecture"), Some("qwen3"));
}
