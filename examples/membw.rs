// quick DRAM streaming bandwidth probe: parallel u64-sum over a big region
use std::time::Instant;
fn main() {
    let size = 2usize << 30; // 2GB — well beyond L3
    let mut v = vec![0u8; size];
    // touch once so pages exist
    for i in (0..size).step_by(1 << 20) { v[i] = 1; }
    let region: std::sync::Arc<Vec<u8>> = std::sync::Arc::new(v);
    for threads in [8usize, 12, 16, 24] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let mut best = 0f64;
        for _ in 0..3 {
            let t0 = Instant::now();
            let total: u64 = pool.install(|| {
                use rayon::prelude::*;
                let nchunk = threads * 8;
                (0..nchunk).into_par_iter().map(|c| {
                    let chunk_size = size / nchunk;
                    let slice = &region[c * chunk_size..(c + 1) * chunk_size];
                    let mut acc = 0u64;
                    // u64-wise streaming sum
                    let words = chunk_size / 8;
                    let ptr = slice.as_ptr() as *const u64;
                    let mut s = 0u64;
                    for i in 0..words {
                        s = s.wrapping_add(unsafe { ptr.add(i).read_volatile() });
                    }
                    acc = acc.wrapping_add(s);
                    acc
                }).sum()
            });
            let dt = t0.elapsed().as_secs_f64();
            let gbs = size as f64 / 1e9 / dt;
            if gbs > best { best = gbs; }
            std::hint::black_box(total);
        }
        println!("threads {threads}: best {best:.1} GB/s");
    }
}
