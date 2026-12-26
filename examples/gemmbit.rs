//! Bitwise GEMM probe: is the batch GEMV row output bit-identical to the
//! single-token GEMV for the same inputs? Extracts a real q4_k weight tensor
//! from the model, runs single / batch-width-1 / batch-width-4 and compares
//! row bits exactly. Any divergence here invalidates the "batchv3 bitwise"
//! design claim and explains prefill noise entering upstream of attention.

use tensorhive::cuda::Cuda;
use tensorhive::gguf::Gguf;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn main() {
    unsafe {
        std::env::set_var("TENSORHIVE_NO_MMQ", "1");
    }
    let path = std::path::Path::new(r"D:\rust_projects\llm\data\models\qwen2.5-coder-7b-q4_k_m.gguf");
    if !path.exists() {
        eprintln!("model missing");
        return;
    }
    let Some(cu) = Cuda::load() else {
        eprintln!("no cuda");
        return;
    };
    if !cu.device_ready() {
        eprintln!("cuda not ready");
        return;
    }
    let g = Gguf::open(path).unwrap();
    for name in ["blk.0.attn_q.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"] {
        let Some(t) = g.tensors.iter().find(|t| t.name == name) else {
            eprintln!("{name}: missing");
            continue;
        };
        let dtype = t.dtype;
        let rows = t.dims[1] as usize;
        let cols = t.dims[0] as usize;
        let bytes = g.tensor_bytes(t).unwrap();
        eprintln!("{name}: dtype {dtype} rows {rows} cols {cols} bytes {}", bytes.len());
        // deterministic input activation
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).sin()).collect();
        let w = 4usize;
        // batched x: row 0 = x, other rows garbage-ish distinct data
        let mut xb = vec![0f32; cols * w];
        xb[..cols].copy_from_slice(&x);
        for r in 1..w {
            for i in 0..cols {
                xb[r * cols + i] = ((i as f32) * 0.017 + r as f32).cos();
            }
        }
        let dev_x1 = cu.alloc_buf(cols * 4).unwrap();
        let dev_xb = cu.alloc_buf(cols * 4 * w).unwrap();
        let dev_y1 = cu.alloc_buf(rows * 4).unwrap();
        let dev_yb = cu.alloc_buf(rows * 4 * w).unwrap();
        assert!(cu.upload(&dev_x1, &x));
        assert!(cu.upload(&dev_xb, &xb));
        // single-token reference — engine-realistic: dp4a (q8 activations)
        // first, float GEMV fallback, exactly dev_gemv()'s order
        let single_ok = cu.gemv_dev_dp4a(name, rows, cols, dtype, bytes, &dev_x1, &dev_y1)
            || cu.gemv_dev(name, rows, cols, dtype, bytes, &dev_x1, &dev_y1);
        if !single_ok {
            eprintln!("  single gemv unavailable");
            continue;
        }
        assert!(cu.sync_dev());
        let mut y_single = vec![0f32; rows];
        assert!(cu.download(&dev_y1, &mut y_single));
        // batch width 1
        if !cu.gemv_dev_batch(name, rows, cols, dtype, bytes, &dev_x1, &dev_yb, 1) {
            eprintln!("  batch1 unavailable");
            continue;
        }
        assert!(cu.sync_dev());
        let mut y_b1 = vec![0f32; rows];
        assert!(cu.download(&dev_yb, &mut y_b1));
        // batch width 4
        if !cu.gemv_dev_batch(name, rows, cols, dtype, bytes, &dev_xb, &dev_yb, w) {
            eprintln!("  batch4 unavailable");
            continue;
        }
        assert!(cu.sync_dev());
        let mut y_b4 = vec![0f32; rows * w];
        assert!(cu.download(&dev_yb, &mut y_b4));
        let cmp = |a: &[f32], b: &[f32], tag: &str| {
            let abit = bits(a);
            let bbit = bits(b);
            let mut ndiff = 0usize;
            let mut worst = 0f32;
            let mut first = None;
            for i in 0..a.len().min(b.len()) {
                if abit[i] != bbit[i] {
                    ndiff += 1;
                    let d = (a[i] - b[i]).abs();
                    if first.is_none() {
                        first = Some((i, a[i], b[i], d));
                    }
                    worst = worst.max(d);
                }
            }
            if ndiff == 0 {
                eprintln!("  {tag}: BIT-IDENTICAL");
            } else {
                let (i, av, bv, d) = first.unwrap();
                eprintln!("  {tag}: {ndiff}/{} rows differ, worst {worst:.3e}, first at {i}: {av} vs {bv} (d={d:.3e})", a.len());
            }
        };
        cmp(&y_single, &y_b1, "batch-width-1 vs single");
        cmp(&y_single, &y_b4[..rows], "batch-width-4 row0 vs single");
        // row 1 of width4 batch vs single-gemv of row1 input — same-row independence
        let x1: Vec<f32> = xb[cols..2 * cols].to_vec();
        assert!(cu.upload(&dev_x1, &x1));
        assert!(cu.gemv_dev_dp4a(name, rows, cols, dtype, bytes, &dev_x1, &dev_y1)
            || cu.gemv_dev(name, rows, cols, dtype, bytes, &dev_x1, &dev_y1));
        assert!(cu.sync_dev());
        assert!(cu.download(&dev_y1, &mut y_single));
        cmp(&y_single, &y_b4[rows..2 * rows], "batch-width-4 row1 vs single-row1");
    }
}
