fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let model = tensorhive::model::Model::open(std::path::Path::new(&path)).expect("load");
    let cfg = &model.cfg;
    println!("arch {:?} layers {} moe {}", cfg.arch, cfg.n_layer, cfg.is_moe());
    let moe_ffn = cfg.is_moe() && model.has("blk.0.ffn_gate_exps.weight");
    println!("moe_ffn {}", moe_ffn);
    let supported = |t: &tensorhive::gguf::TensorInfo| {
        t.dims.len() >= 2 && matches!(t.dtype,
            tensorhive::quant::GGML_TYPE_Q4_K | tensorhive::quant::GGML_TYPE_Q6_K
            | tensorhive::quant::GGML_TYPE_Q8_0 | tensorhive::quant::GGML_TYPE_Q2_K
            | tensorhive::quant::GGML_TYPE_Q3_K | tensorhive::quant::GGML_TYPE_Q5_K
            | tensorhive::quant::GGML_TYPE_Q4_0 | tensorhive::quant::GGML_TYPE_Q5_0
            | tensorhive::quant::GGML_TYPE_Q5_1 | tensorhive::quant::GGML_TYPE_F16)
    };
    let mut bad = 0;
    for l in 0..cfg.n_layer {
        let mut names = vec![
            format!("blk.{l}.attn_q.weight"), format!("blk.{l}.attn_k.weight"),
            format!("blk.{l}.attn_v.weight"), format!("blk.{l}.attn_output.weight"),
        ];
        if !moe_ffn {
            names.push(format!("blk.{l}.ffn_gate.weight"));
            names.push(format!("blk.{l}.ffn_up.weight"));
            names.push(format!("blk.{l}.ffn_down.weight"));
        }
        for name in names {
            match model.tensor(&name) {
                Ok(t) if supported(t) => {}
                Ok(t) => { println!("UNSUPPORTED dtype {} dims {:?}: {}", t.dtype, t.dims, name); bad += 1; }
                Err(e) => { println!("MISSING {}: {}", name, e); bad += 1; }
            }
        }
    }
    match model.tensor("output.weight").or_else(|_| model.tensor("token_embd.weight")) {
        Ok(t) if supported(t) => println!("output ok dtype {}", t.dtype),
        Ok(t) => { println!("OUTPUT UNSUPPORTED dtype {} dims {:?}", t.dtype, t.dims); bad += 1; }
        Err(e) => { println!("OUTPUT MISSING: {}", e); bad += 1; }
    }
    println!("bad count: {}", bad);
}
