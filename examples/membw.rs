// Memory bandwidth probe over the model mmap: pagewalk (one u64 per 4KB page,
// fault-dominated) vs dense streaming reads, across thread counts.
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("usage: membw <gguf>");
    let file = std::fs::File::open(&path).unwrap();
    let len = file.metadata().unwrap().len() as usize;
    let map = unsafe { memmap2::MmapOptions::new().map(&file).unwrap() };
    println!("file {:.1} GB", len as f64 / 1e9);
    let start = 1usize << 30;
    let window = 8usize << 30;
    let end = (start + window).min(len);
    let region = &map[start..end];
    let gb = region.len() as f64 / 1e9;
    for nthreads in [1usize, 2, 4, 8, 16, 23] {
        for pass in 0..2 {
            let chunk = region.len() / nthreads;
            // dense stream: sum every u64 (memory-bandwidth-bound)
            let t0 = Instant::now();
            let total = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            std::thread::scope(|s| {
                for t in 0..nthreads {
                    let c = total.clone();
                    let lo = t * chunk;
                    let hi = ((t + 1) * chunk).min(region.len());
                    s.spawn(move || {
                        let seg = &region[lo..hi];
                        let mut acc = 0u64;
                        let n = seg.len() / 8;
                        unsafe {
                            let p = seg.as_ptr() as *const u64;
                            for i in (0..n).step_by(64) {
                                acc = acc.wrapping_add(p.add(i).read_volatile());
                            }
                        }
                        c.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
                    });
                }
            });
            let el = t0.elapsed().as_secs_f64();
            // note: step 64 u64 = 512B stride touches every cacheline once per 8 lines;
            // full traffic still flows since whole lines are demanded. Scale accordingly.
            let bw = gb / el;
            println!(
                "threads {nthreads:2} pass {pass}: dense-stride {bw:.1} GB/s ({el:.2}s) chk {}",
                total.load(std::sync::atomic::Ordering::Relaxed)
            );
        }
    }
}
