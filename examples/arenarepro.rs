// stage 2: the down-projection q6k rows (production crash candidate)
fn main() {
    let path = std::path::Path::new("D:/models/qwen4/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf");
    let g = tensorhive::gguf::Gguf::open(path).unwrap();
    for (name, cols) in [("blk.0.ffn_down_exps.weight", 512usize), ("blk.35.ffn_gate_exps.weight", 2048usize), ("blk.35.ffn_up_exps.weight", 2048)] {
        let t = g.tensor(name).unwrap().clone();
        let len = g.tensor_nbytes(&t).unwrap() as usize;
        let mm = g.tensor_bytes(&t).unwrap();
        println!("{name}: dtype {} len {len} cols {cols}", t.dtype);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 % 31.0) / 31.0).collect();
        let act = tensorhive::quant::quantize_act(&x);
        let rows = t.dims[1] as usize;
        let rb = len / (rows * 256);
        println!("  rows {rows} rb {rb} — running all rows of 3 experts from mmap");
        for e in [0usize, 100, 255] {
            let esz = rows * rb;
            let mut acc = 0f32;
            for r in 0..rows {
                let row = &mm[e * esz + r * rb..e * esz + r * rb + rb];
                acc += tensorhive::quant::dot_q8(t.dtype, row, &act).unwrap_or(f32::NAN);
            }
            println!("  expert {e} ok acc {acc}");
        }
    }
    println!("DONE-NO-CRASH");
}
