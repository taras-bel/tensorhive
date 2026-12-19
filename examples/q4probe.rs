fn main() {
    let g = tensorhive::gguf::Gguf::open(std::path::Path::new("D:/models/qwen4/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")).unwrap();
    for l in [0usize, 1, 2, 3] {
        for k in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"] {
            let n = format!("blk.{l}.{k}");
            if let Some(t) = g.tensor(&n) {
                let rb = tensorhive::quant::nbytes(t.dtype, t.dims[0] as usize).unwrap_or(0);
                println!("{n}: dtype {} dims {:?} rb {rb} rb%16 {}", tensorhive::quant::type_name(t.dtype), t.dims, rb % 16);
            }
        }
    }
}
