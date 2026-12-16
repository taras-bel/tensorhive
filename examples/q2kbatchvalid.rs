// Validate the batchv3 token-grouped kernels against per-token single-token
// dp4a runs, and measure the throughput ratio at prefill widths.
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) if c.device_ready() => c,
        _ => { println!("no cuda"); return; }
    };
    let g = tensorhive::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    for name in ["blk.5.ffn_gate_exps.weight", "blk.5.ffn_down_exps.weight"] {
        let t = g.tensors.iter().find(|t| t.name == name).expect("tensor");
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        let full = g.tensor_bytes(t).unwrap();
        let per_expert = full.len() / t.dims.get(2).copied().unwrap_or(1).max(1) as usize;
        let data = &full[..per_expert];
        let rb = data.len() / rows;
        let nblocks = rb / tensorhive::quant::type_size(t.dtype).unwrap_or(1).max(1);
        println!("{name} dtype {} rows {rows} cols {cols} rb {rb} nb {nblocks}", t.dtype);

        let wptr = cu.upload_raw_unmanaged(data).expect("weight upload");
        let batch = std::env::var("BW").ok().and_then(|v| v.parse().ok()).unwrap_or(16usize);
        let mut seed = 7u32;
        let mut rnd = move || { seed = seed.wrapping_mul(1103515245).wrapping_add(12345); ((seed >> 16) as i32 % 1000) as f32 / 1000.0 - 0.5 };
        let x: Vec<f32> = (0..batch * cols).map(|_| rnd()).collect();
        let xbuf = cu.alloc_buf(batch * cols * 4).expect("xbuf");
        if !cu.upload(&xbuf, &x) { println!("x upload failed"); return; }
        let ybuf = cu.alloc_buf(batch * rows * 4).expect("ybuf");

        // batched
        if !cu.gemv_batch_dp4a_raw(wptr, rb, nblocks, rows, cols, t.dtype, &xbuf, &ybuf, batch, std::ptr::null_mut()) {
            println!("batch gemv failed");
            return;
        }
        cu.sync_dev();
        let mut y_batch = vec![0f32; batch * rows];
        cu.download(&ybuf, &mut y_batch);

        // reference: single-token dp4a per token
        let mut y_ref = vec![0f32; batch * rows];
        for tok in 0..batch {
            let xv = tensorhive::cuda::DevBuf::view(
                (xbuf.ptr() as usize + tok * cols * 4) as *mut std::ffi::c_void,
                cols * 4,
            );
            let yv = tensorhive::cuda::DevBuf::view(
                (ybuf.ptr() as usize + tok * rows * 4) as *mut std::ffi::c_void,
                rows * 4,
            );
            let nb1 = cols / 256;
            if !cu.gemv_dev_dp4a_raw(wptr, rb, nb1, rows, cols, t.dtype, &xv, &yv) {
                println!("ref gemv failed");
                return;
            }
        }
        cu.sync_dev();
        cu.download(&ybuf, &mut y_ref);

        let mut max_rel = 0f32;
        let mut sumsq = 0f64;
        let mut refs = 0f64;
        for i in 0..batch * rows {
            let d = (y_ref[i] - y_batch[i]).abs();
            let r = d / y_ref[i].abs().max(1e-2);
            max_rel = max_rel.max(r);
            sumsq += (d * d) as f64;
            refs += (y_ref[i] * y_ref[i]) as f64;
        }
        println!("  batchv3 vs single: max_rel {:.5} rel_l2 {:.6}", max_rel, (sumsq / refs.max(1e-9)).sqrt());

        // timing compare: batched vs per-token loop
        for (label, batched) in [("per-token", false), ("batchv3", true)] {
            for _ in 0..10 {
                if batched {
                    cu.gemv_batch_dp4a_raw(wptr, rb, nblocks, rows, cols, t.dtype, &xbuf, &ybuf, batch, std::ptr::null_mut());
                } else {
                    for tok in 0..batch {
                        let xv = tensorhive::cuda::DevBuf::view(
                            (xbuf.ptr() as usize + tok * cols * 4) as *mut std::ffi::c_void,
                            cols * 4,
                        );
                        let yv = tensorhive::cuda::DevBuf::view(
                            (ybuf.ptr() as usize + tok * rows * 4) as *mut std::ffi::c_void,
                            rows * 4,
                        );
                        cu.gemv_dev_dp4a_raw(wptr, rb, cols / 256, rows, cols, t.dtype, &xv, &yv);
                    }
                }
            }
            cu.sync_dev();
            let iters = 50;
            let t0 = Instant::now();
            for _ in 0..iters {
                if batched {
                    cu.gemv_batch_dp4a_raw(wptr, rb, nblocks, rows, cols, t.dtype, &xbuf, &ybuf, batch, std::ptr::null_mut());
                } else {
                    for tok in 0..batch {
                        let xv = tensorhive::cuda::DevBuf::view(
                            (xbuf.ptr() as usize + tok * cols * 4) as *mut std::ffi::c_void,
                            cols * 4,
                        );
                        let yv = tensorhive::cuda::DevBuf::view(
                            (ybuf.ptr() as usize + tok * rows * 4) as *mut std::ffi::c_void,
                            rows * 4,
                        );
                        cu.gemv_dev_dp4a_raw(wptr, rb, cols / 256, rows, cols, t.dtype, &xv, &yv);
                    }
                }
            }
            cu.sync_dev();
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            let traffic = if batched { data.len() } else { data.len() * batch } as f64 / 1e9;
            println!("  {label}: {:.3} ms/iter, weight-traffic-equivalent {:.1} GB/s", dt * 1e3, traffic / dt);
        }
        cu.free_raw(wptr);
    }
}
