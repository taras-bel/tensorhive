fn main() {
    let g = tensorhive::gguf::Gguf::open(std::path::Path::new("D:/models/qwen4/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")).unwrap();
    for n in ["blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_inp_shexp.weight"] {
        let t = g.tensor(n).unwrap();
        println!("{n}: dtype {} dims {:?}", tensorhive::quant::type_name(t.dtype), t.dims);
    }
}
