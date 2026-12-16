// Bandwidth of the production overlapped loader, one expert at a time
// (the decode-path shape: 1-2 misses per layer).
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("usage: ovlbench <model.gguf>");
    let n: usize = std::env::args().nth(2).and_then(|v| v.parse().ok()).unwrap_or(24);
    let dev = tensorhive::gpu::Device::parse("cpu").expect("cpu device");
    let model = std::sync::Arc::new(
        tensorhive::model::Model::open_device_shares(std::path::Path::new(&path), dev, 0.0, 0.0)
            .expect("model open"),
    );
    let mut rng: u64 = 0xABCDEF;
    let mut total_bytes = 0usize;
    let t0 = Instant::now();
    let mut worst = 0f64;
    let mut best = 1e9f64;
    for _ in 0..n {
        rng ^= rng << 13; rng ^= rng >> 7;
        let layer = (rng as usize) % 56;
        rng ^= rng << 13; rng ^= rng >> 7;
        let expert = (rng as usize) % 8;
        let te = Instant::now();
        let w = tensorhive::tier::load_expert_copy_direct(&model, layer, expert).expect("direct load");
        let ms = te.elapsed().as_secs_f64() * 1000.0;
        worst = worst.max(ms); best = best.min(ms);
        total_bytes += w.gate.data.len() + w.up.data.len() + w.down.data.len();
        std::hint::black_box(&w);
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("{} experts, {:.1} MB total in {:.2}s = {:.2} GB/s | per-expert best {:.0}ms worst {:.0}ms",
        n, total_bytes as f64 / 1e6, dt, total_bytes as f64 / dt / 1e9, best, worst);
}
