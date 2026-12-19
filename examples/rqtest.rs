fn main() {
    let g = tensorhive::gguf::Gguf::open(std::path::Path::new("D:/models/qwen4/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")).unwrap();
    for l in 0..40 {
        let n = format!("blk.{l}.ffn_gate_exps.weight");
        let t = g.tensor(&n).unwrap();
        if t.dtype == tensorhive::quant::GGML_TYPE_IQ4_XS {
            let cols = t.dims[0] as usize;
            let rows = t.dims[1] as usize;
            let rb = tensorhive::quant::nbytes(t.dtype, cols).unwrap();
            let full = g.tensor_bytes(t).unwrap();
            let one = &full[..rows * rb];
            let q8 = tensorhive::quant::requant_to_q8_0(t.dtype, one, cols).unwrap();
            let q8rb = cols / 32 * 34;
            let mut worst = 0f32;
            let mut amax_all = 0f32;
            for r in 0..rows {
                let mut a = vec![0f32; cols];
                let mut b = vec![0f32; cols];
                tensorhive::quant::dequant(t.dtype, &one[r*rb..(r+1)*rb], &mut a).unwrap();
                tensorhive::quant::dequant(tensorhive::quant::GGML_TYPE_Q8_0, &q8[r*q8rb..(r+1)*q8rb], &mut b).unwrap();
                for i in 0..cols {
                    worst = worst.max((a[i]-b[i]).abs());
                    amax_all = amax_all.max(a[i].abs());
                }
            }
            println!("layer {l} full-expert maxdiff {worst} amax {amax_all}");
            return;
        }
    }
}
