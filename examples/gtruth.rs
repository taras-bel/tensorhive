// Graph-of-N truth measurement with rotating weight copies (defeats L2):
// capture 50 launches cycling through distinct weight slabs — measures the
// true HBM-cold serial node cost the dense chain pays in production.
use std::time::Instant;

fn main() {
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) if c.device_ready() => c,
        _ => { println!("no cuda"); return; }
    };
    if !cu.graphs_available() { println!("no graphs"); return; }
    let cols = 2048usize;
    for (rows, label) in [(12288usize, "qkv"), (4096, "ssmout"), (2048, "m2048"), (512, "m512")] {
        let rb = cols / 32 * 34;
        let slab = rb * rows;
        // copies sized so total ~250MB+: always L2-exceeding
        let copies = (250_000_000usize / slab.max(1)).clamp(4, 50);
        let w_host = vec![0x3cu8; slab * copies];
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
            for block in [128u32, 256] {
                let units = if pairs { rows / 2 } else { rows };
                let wpb = (block / 32) as usize;
                let grid = ((units + wpb - 1) / wpb) as u32;
                let mut launch_at = |copy: usize| {
                    let mut a_w = unsafe { w.ptr().add(copy * slab) };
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
                let _g = cu.capture_lock();
                if !cu.begin_capture() { println!("capture begin fail"); return; }
                for i in 0..50 { assert!(launch_at(i % copies)); }
                let graph = cu.end_capture_instantiate();
                drop(_g);
                let Some(graph) = graph else { println!("capture fail {label}"); return; };
                for _ in 0..3 { assert!(cu.launch_graph(graph)); }
                cu.sync_dev();
                let t0 = Instant::now();
                let iters = 20;
                for _ in 0..iters { assert!(cu.launch_graph(graph)); }
                cu.sync_dev();
                let dt = t0.elapsed().as_secs_f64() / (iters * 50) as f64;
                let bytes = slab;
                println!("{label} rows{rows} {variant} blk{block}: {:.2}us/node {:.0} GB/s (grid {grid} copies {copies})",
                    dt * 1e6, bytes as f64 / dt / 1e9);
            }
        }
    }
}
