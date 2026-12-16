// What does the copy+first-touch side cost? Alloc 3 fresh vecs per "expert",
// memcpy 109MB into them from a warm source, time it. Then the same with
// reused (recycled) destination buffers.
use std::time::Instant;
fn main() {
    let src = vec![7u8; 109 << 20];
    std::hint::black_box(&src);
    for round in 0..2 {
        let n = 8;
        let t0 = Instant::now();
        if round == 0 {
            // fresh allocation each time: first-touch faults included
            for _ in 0..n {
                let mut a = Vec::with_capacity(33 << 20);
                let mut b = Vec::with_capacity(33 << 20);
                let mut c = Vec::with_capacity(43 << 20);
                unsafe {
                    a.set_len(33 << 20); b.set_len(33 << 20); c.set_len(43 << 20);
                }
                a.copy_from_slice(&src[..33 << 20]);
                b.copy_from_slice(&src[..33 << 20]);
                c.copy_from_slice(&src[..43 << 20]);
                std::hint::black_box((&a, &b, &c));
            }
        } else {
            // recycled: same buffers reused
            let mut a = vec![0u8; 33 << 20];
            let mut b = vec![0u8; 33 << 20];
            let mut c = vec![0u8; 43 << 20];
            for _ in 0..n {
                a.copy_from_slice(&src[..33 << 20]);
                b.copy_from_slice(&src[..33 << 20]);
                c.copy_from_slice(&src[..43 << 20]);
                std::hint::black_box((&a, &b, &c));
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let label = if round == 0 { "fresh-alloc " } else { "recycled   " };
        println!("{label}: {} x 109MB copy in {:.2}s = {:.2} GB/s ({:.0} ms/expert)",
            n, dt, n as f64 * 0.109 / dt, dt / n as f64 * 1000.0);
    }
}
