// Decisive probe for GPU-assisted expert compute: does the production
// Q2_K GEMV kernel sustain PCIe bandwidth when its weight pointer is
// host-pinned memory (UVA) instead of device memory? Copy-engine HtoD
// measured 54.8 GB/s; kernels usually reach 80-95% of that with enough
// loads in flight. Anything above ~30 GB/s is additive bandwidth the CPU
// lane cannot produce by itself (production achieves only ~30 there).
use std::time::Instant;

fn main() {
    let model_path = std::env::args().nth(1).unwrap_or_else(|| {
        r"D:\models\dolphin-mixtral-8x22b-q2k-local\dolphin-2.9.2-mixtral-8x22b-Q2_K.gguf".into()
    });
    let model = match tensorhive::model::Model::open_device_shares(std::path::Path::new(&model_path), tensorhive::gpu::Device::Cuda, 1.0, 0.85) {
        Ok(m) => m,
        Err(e) => {
            println!("model open failed: {e}");
            return;
        }
    };
    let cu = match model.gpu.as_ref() {
        Some(tensorhive::gpu::Gpu::Cuda(c)) if c.device_ready() => c.clone(),
        _ => {
            println!("no cuda");
            return;
        }
    };
    // Real Q2_K gate rows of expert 0, layer 0: 16384 rows x 6144 cols.
    let name = "blk.0.ffn_gate_exps.weight";
    let (off, len) = model.expert_byte_range(name, 0).unwrap();
    let t = model.tensor(name).unwrap();
    let (shard, start, rlen) = model.gguf.abs_range(t, off, len);
    let bytes = model.gguf.map_slice(shard).unwrap()[start as usize..(start + rlen) as usize].to_vec();
    let cols = 6144usize;
    let rows = 16384usize;
    println!("expert gate matrix: {} bytes, {rows} rows x {cols} cols", bytes.len());

    let host = cu.alloc_pinned(bytes.len()).expect("pinned alloc");
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), host as *mut u8, bytes.len());
    }
    let x = cu.alloc_buf(cols * 4).expect("x buf");
    let y = cu.alloc_buf(rows * 4).expect("y buf");
    // Nonzero input so nothing gets constant-folded by denormal quirks.
    let xv = vec![0.01f32; cols];
    cu.upload(&x, &xv);

    let dtype = tensorhive::quant::GGML_TYPE_Q2_K;
    // warmup + correctness smoke (does it even run with a host pointer?)
    let ok = cu.gemv_dev_raw_float(host, rows, cols, dtype, &x, &y);
    cu.sync_dev();
    println!("host-ptr gemv launch ok={ok}");
    if !ok {
        return;
    }
    let n = 20usize;
    let t0 = Instant::now();
    for _ in 0..n {
        cu.gemv_dev_raw_float(host, rows, cols, dtype, &x, &y);
    }
    cu.sync_dev();
    let dt = t0.elapsed().as_secs_f64() / n as f64;
    let gbs = bytes.len() as f64 / 1e9 / dt;
    println!("UVA host-memory gemv: {:.2} ms/matvec = {:.1} GB/s", dt * 1000.0, gbs);

    // Baseline: same kernel on device-resident weights.
    let dev = cu.upload_raw_unmanaged(&bytes).expect("dev upload");
    cu.sync_dev();
    let t0 = Instant::now();
    for _ in 0..n {
        cu.gemv_dev_raw_float(dev, rows, cols, dtype, &x, &y);
    }
    cu.sync_dev();
    let dt = t0.elapsed().as_secs_f64() / n as f64;
    let gbs = bytes.len() as f64 / 1e9 / dt;
    println!("device-memory gemv:   {:.2} ms/matvec = {:.1} GB/s (HBM baseline)", dt * 1000.0, gbs);
    cu.free_raw(dev);
    cu.free_pinned(host);
}
