// PCIe bandwidth probe: pinned-memory copy-engine throughput HtoD/DtoH.
// Decides whether GPU-assisted expert compute over UVA is worth building:
// anything above ~25 GB/s is additive bandwidth the CPU cores cannot
// supply themselves (production CPU lane achieves only ~30 GB/s).
use std::time::Instant;

fn main() {
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) if c.device_ready() => c,
        _ => {
            println!("no cuda");
            return;
        }
    };
    let size = 512usize << 20; // 512MB
    let host = match cu.alloc_pinned(size) {
        Some(p) => p,
        None => {
            println!("pinned alloc failed");
            return;
        }
    };
    // touch pages
    unsafe {
        for i in (0..size).step_by(1 << 20) {
            (host as *mut u8).add(i).write_volatile(1u8);
        }
    }
    let dev = match cu.alloc_raw(size) {
        Some(p) => p,
        None => {
            println!("dev alloc failed");
            return;
        }
    };
    let stream = cu.create_stream().unwrap_or(std::ptr::null_mut());

    // HtoD — the direction expert streaming would use
    for round in 0..3 {
        let t0 = Instant::now();
        let ok = cu.memcpy_async_htod(dev, host, size, stream);
        cu.sync_stream(stream);
        let dt = t0.elapsed().as_secs_f64();
        println!("HtoD round {round}: {:.1} GB/s (ok={})", size as f64 / 1e9 / dt, ok);
    }
    cu.free_raw(dev);
    cu.free_pinned(host);
}
