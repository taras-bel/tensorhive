// Honest DRAM bandwidth: stream large buffers with no reuse.
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let threads: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(24);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    // 8 GB buffer: far beyond any L3, pure DRAM traffic.
    let len = 8usize << 30;
    let buf: Vec<u8> = vec![7u8; len];
    // Parallel read benchmark: each thread XOR-sums a contiguous chunk.
    for round in 0..3 {
        let t = Instant::now();
        let chunk = len / threads;
        let acc: u64 = (0..threads)
            .into_par_iter()
            .map(|i| {
                let mut a = 0u64;
                let slice = &buf[i * chunk..(i + 1) * chunk];
                // Read as u64 lanes.
                let words = chunk / 8;
                let p = slice.as_ptr() as *const u64;
                for w in 0..words {
                    a = a.wrapping_add(unsafe { p.add(w).read_volatile() });
                }
                a
            })
            .sum();
        let dt = t.elapsed().as_secs_f64();
        eprintln!("round {round}: {:.1} GB/s (acc {acc})", len as f64 / dt / 1e9);
    }
}
