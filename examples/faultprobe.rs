// Parallel mmap-fault throughput probe: N threads fault+read disjoint regions
// of the model file, aggregate GB/s. Decides warming-thread design.
use std::time::Instant;
fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let nthreads: usize = std::env::args().nth(2).map(|v| v.parse().unwrap()).unwrap_or(4);
    let gb: usize = std::env::args().nth(3).map(|v| v.parse().unwrap()).unwrap_or(4);
    let f = std::fs::File::open(&path).unwrap();
    let len = f.metadata().unwrap().len() as usize;
    let map = unsafe {
        memmap2::MmapOptions::new().len(len).map(&f).unwrap()
    };
    let region = gb << 30;
    let start_off = 8usize << 30; // expert region roughly
    let slice_len = region / nthreads;
    let t0 = Instant::now();
    let mut total = 0u64;
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..nthreads {
            let m = &map;
            let off = start_off + t * slice_len;
            let sl = slice_len.min(len - off);
            handles.push(s.spawn(move || {
                // simulate copy-like sequential read: sum one u64 per 4KB page stride, dense
                let mut acc = 0u64;
                let mut p = off;
                let end = off + sl;
                while p + 4096 <= end {
                    unsafe { acc = acc.wrapping_add((m.as_ptr().add(p) as *const u64).read_volatile()) };
                    p += 4096;
                }
                acc
            }));
        }
        for h in handles { total = total.wrapping_add(h.join().unwrap()); }
    });
    let dt = t0.elapsed().as_secs_f64();
    let bytes = (slice_len.min(len - start_off) * nthreads) as f64;
    println!("threads {} read {:.2} GB in {:.2}s = {:.2} GB/s (acc {})", nthreads, bytes / 1e9, dt, bytes / dt / 1e9, total & 1);
}
