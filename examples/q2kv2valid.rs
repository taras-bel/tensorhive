// Validate + benchmark the dp4a q2_k gemv kernel against the float fallback.
// Loads a real q2_k tensor, runs both kernels on the same input, compares
// numerically and times both.
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) if c.device_ready() => c,
        _ => { println!("no cuda"); return; }
    };
    let g = tensorhive::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    // pick a mid-size q2k tensor: attn_q of layer 5
    let mut chosen = None;
    for t in &g.tensors {
        if t.name == "blk.5.ffn_gate_exps.weight" {
            chosen = Some(t);
            break;
        }
    }
    let t = match chosen {
        Some(t) => t,
        None => { println!("tensor not found"); return; }
    };
    println!("{} dtype {} dims {:?}", t.name, t.dtype, t.dims);
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let full = g.tensor_bytes(t).unwrap();
    let row_bytes = tensorhive::quant::nbytes(t.dtype, cols).unwrap() / tensorhive::quant::type_size(t.dtype).unwrap_or(1).max(1);
    let _ = row_bytes;
    let per_expert = full.len() / t.dims[2].max(1) as usize;
    let data = &full[..per_expert];
    println!("bytes {} row_bytes {}", data.len(), data.len() / rows);

    let wptr = cu.upload_raw_unmanaged(data).expect("weight upload");
    let mut seed = 7u32;
    let mut rnd = move || { seed = seed.wrapping_mul(1103515245).wrapping_add(12345); ((seed >> 16) as i32 % 1000) as f32 / 1000.0 - 0.5 };
    let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();
    let xbuf = cu.alloc_buf(cols * 4).expect("xbuf");
    if !cu.upload(&xbuf, &x) { println!("x upload failed"); return; }
    let ybuf = cu.alloc_buf(rows * 4).expect("ybuf");

    let nblocks = cols / 256;
    // old float kernel
    if !cu.gemv_dev_raw_float(wptr, rows, cols, t.dtype, &xbuf, &ybuf) { println!("float gemv failed"); return; }
    let mut y_float = vec![0f32; rows];
    cu.sync_dev();
    cu.download(&ybuf, &mut y_float);

    // new dp4a kernel
    if !cu.gemv_dev_dp4a_raw(wptr, data.len() / rows, nblocks, rows, cols, t.dtype, &xbuf, &ybuf) { println!("dp4a gemv failed"); return; }
    cu.sync_dev();
    let mut y_dp4a = vec![0f32; rows];
    cu.download(&ybuf, &mut y_dp4a);

    // compare
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    let mut sumsq = 0f64;
    let mut refs = 0f64;
    for i in 0..rows {
        let d = (y_float[i] - y_dp4a[i]).abs();
        max_abs = max_abs.max(d);
        let r = d / y_float[i].abs().max(1e-3);
        max_rel = max_rel.max(r);
        sumsq += (d * d) as f64;
        refs += (y_float[i] * y_float[i]) as f64;
    }
    println!("max_abs {:.5} max_rel {:.5} rel_l2 {:.6}", max_abs, max_rel, (sumsq / refs.max(1e-9)).sqrt());

    // timing: float
    for (name, use_dp4a) in [("float", false), ("dp4a-v2", true)] {
        // warmup
        for _ in 0..20 {
            if use_dp4a { cu.gemv_dev_dp4a_raw(wptr, data.len() / rows, nblocks, rows, cols, t.dtype, &xbuf, &ybuf); }
            else { cu.gemv_dev_raw_float(wptr, rows, cols, t.dtype, &xbuf, &ybuf); }
        }
        cu.sync_dev();
        let iters = 200;
        let t0 = Instant::now();
        for _ in 0..iters {
            if use_dp4a { cu.gemv_dev_dp4a_raw(wptr, data.len() / rows, nblocks, rows, cols, t.dtype, &xbuf, &ybuf); }
            else { cu.gemv_dev_raw_float(wptr, rows, cols, t.dtype, &xbuf, &ybuf); }
        }
        cu.sync_dev();
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        let gb = data.len() as f64 / 1e9;
        println!("{name}: {:.3} ms/gemv = {:.1} GB/s", dt * 1e3, gb / dt);
    }
    cu.free_raw(wptr);
}
