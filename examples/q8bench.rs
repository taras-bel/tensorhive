//! Microbench: gemv_q8_0 effective bandwidth on qwen4exp-sized weights.
//! The attention chain traffic is dominated by Q8_0 projections
//! (qkvz 26.7MB + ssm_out 8.9MB per GDN layer) — if the kernel runs far
//! below DRAM bandwidth the sync floor is kernel inefficiency, not latency.
use std::time::Instant;

fn main() {
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) => c,
        None => {
            eprintln!("no cuda");
            return;
        }
    };
    // qkvz geometry: rows 16384, cols 2048 Q8_0 — 34 bytes per 32 values
    let rows = 16384usize;
    let cols = 2048usize;
    let rb = cols / 32 * 34;
    let bytes = rows * rb;
    let host = vec![0u8; bytes];
    let Some(w) = cu.upload_raw(&host) else {
        eprintln!("upload failed");
        return;
    };
    let x = vec![1.0f32; cols];
    let xb = cu.alloc_buf(cols * 4).unwrap();
    cu.upload_bytes(&xb, unsafe {
        std::slice::from_raw_parts(x.as_ptr() as *const u8, cols * 4)
    });
    let yb = cu.alloc_buf(rows * 4).unwrap();

    // direct kernel launch through the raw float ptr path
    use std::ffi::c_void;
    let wp = w as *mut c_void;
    for wtag in [4u32] {
        std::env::set_var("TENSORHIVE_GEMV_WARPS", wtag.to_string());
        // warmup
        for _ in 0..3 {
            cu.gemv_dev_raw_float_ptr(wp, rows, cols, 8, xb.ptr(), yb.ptr());
        }
        cu.sync_dev();
        let t = Instant::now();
        let n = 200;
        for _ in 0..n {
            cu.gemv_dev_raw_float_ptr(wp, rows, cols, 8, xb.ptr(), yb.ptr());
        }
        cu.sync_dev();
        let dt = t.elapsed().as_secs_f64() / n as f64;
        eprintln!(
            "q8_0 gemv [{rows}x{cols}] warps{wtag}: {:.1}us — {:.0} GB/s effective",
            dt * 1e6,
            bytes as f64 / dt / 1e9
        );
    }
    // continuous back-to-back throughput: launch 200 then sync once
    let t = Instant::now();
    let n = 400;
    for _ in 0..n {
        cu.gemv_dev_raw_float_ptr(wp, rows, cols, 8, xb.ptr(), yb.ptr());
    }
    cu.sync_dev();
    let dt = t.elapsed().as_secs_f64() / n as f64;
    eprintln!(
        "pipelined: {:.1}us — {:.0} GB/s",
        dt * 1e6,
        bytes as f64 / dt / 1e9
    );
}
