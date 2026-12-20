// Decisive kernel-level measurement: gemv_q8_0_v2 vs rb2 at production shapes.
use std::time::Instant;

fn main() {
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) if c.device_ready() => c,
        _ => { println!("no cuda"); return; }
    };
    let cols = 2048usize;
    for rows in [12288usize, 4096, 2048] {
        let rb = cols / 32 * 34;
        let w_host = vec![0x3cu8; rb * rows];
        let x_host = vec![0.01f32; cols];
        let w = cu.alloc_buf(w_host.len()).unwrap();
        let x = cu.alloc_buf(cols * 4).unwrap();
        let y = cu.alloc_buf(rows * 4).unwrap();
        assert!(cu.upload_async_dev(w.ptr(), &w_host));
        assert!(cu.upload_async_dev(x.ptr(), unsafe {
            std::slice::from_raw_parts(x_host.as_ptr() as *const u8, cols * 4)
        }));
        cu.sync_dev();
        for (variant, pairs) in [("gemv_q8_0_v2", false), ("gemv_q8_0_v2_rb2", true)] {
            let units = if pairs { rows / 2 } else { rows };
            let run = |block: u32| {
                let wpb = block / 32;
                let grid = ((units + wpb as usize - 1) / wpb as usize) as u32;
                let mut a_w = w.ptr();
                let mut a_x = x.ptr();
                let mut a_y = y.ptr();
                let mut a_rows = rows as i32;
                let mut a_cols = cols as i32;
                let mut a_rb = rb as i32;
                let mut a_nb = (rb / 34) as i32;
                let mut args = [
                    tensorhive::cuda::Cuda::arg_ptr(&mut a_w),
                    tensorhive::cuda::Cuda::arg_ptr(&mut a_x),
                    tensorhive::cuda::Cuda::arg_ptr(&mut a_y),
                    tensorhive::cuda::Cuda::arg_i32(&mut a_rows),
                    tensorhive::cuda::Cuda::arg_i32(&mut a_cols),
                    tensorhive::cuda::Cuda::arg_i32(&mut a_rb),
                    tensorhive::cuda::Cuda::arg_i32(&mut a_nb),
                ];
                cu.launch(variant, grid, block, 0, &mut args)
            };
            for block in [128u32, 256, 512] {
                for _ in 0..3 { assert!(run(block)); }
                cu.sync_dev();
                let t0 = Instant::now();
                let iters = 300;
                for _ in 0..iters { assert!(run(block)); }
                cu.sync_dev();
                let dt = t0.elapsed().as_secs_f64() / iters as f64;
                let bytes = rb * rows;
                println!("rows {rows} {variant} blk{block}: {:.1}us {:.0} GB/s", dt * 1e6, bytes as f64 / dt / 1e9);
            }
        }
    }
}
