fn main() {
    let g = tensorhive::gguf::Gguf::open(std::path::Path::new("D:/models/qwen4/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")).unwrap();
    for n in [
        "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
        "blk.0.hc_ffn_down_inject.weight", "blk.0.hc_ffn_up.weight",
        "output_hc_down.weight", "output_hc_up.weight",
        "blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight", "blk.0.ssm_out.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight", "blk.3.attn_out.weight",
        "blk.3.indexer.q_proj.weight", "blk.3.indexer.k_proj.weight",
        "output.weight",
    ] {
        match g.tensor(n) {
            Some(t) => println!("{n}: dtype {} dims {:?}",
                tensorhive::quant::type_name(t.dtype), t.dims),
            None => println!("{n}: MISSING"),
        }
    }
}
