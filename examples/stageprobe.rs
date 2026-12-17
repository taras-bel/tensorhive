// Decisive probe for the WDDM staging-cap theory: HtoD copy throughput from
// (a) warm file-mmap pageable pages vs (b) pinned memory. If (a) caps far
// below (b) even when warm, the streaming wall is driver staging, not faults.
use std::time::Instant;
fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) if c.device_ready() => c,
        _ => { println!("no cuda"); return; }
    };
    let f = std::fs::File::open(&path).unwrap();
    let len = f.metadata().unwrap().len() as usize;
    let map = unsafe { memmap2::MmapOptions::new().len(len).map(&f).unwrap() };
    let sz = 256usize << 20;
    let off = 10usize << 30;
    // warm the region: fault every page
    let t0 = Instant::now();
    let mut acc = 0u64;
    for i in (off..off + sz).step_by(4096) {
        unsafe { acc = acc.wrapping_add((map.as_ptr().add(i) as *const u64).read_volatile()) };
    }
    std::hint::black_box(acc);
    println!("warmed 256MB in {:.2}s", t0.elapsed().as_secs_f64());

    let dev = cu.alloc_raw(sz).expect("dev");
    let stream = cu.create_stream().unwrap();
    // (a) copies of 43MB chunks from warm mmap, like production expert matrices
    for round in 0..3 {
        let t0 = Instant::now();
        let mut o = off;
        while o + (43 << 20) <= off + sz {
            cu.memcpy_async_htod(dev, unsafe { map.as_ptr().add(o) } as *const std::ffi::c_void, 43 << 20, stream);
            o += 43 << 20;
        }
        cu.sync_stream(stream);
        let dt = t0.elapsed().as_secs_f64();
        let total = (o - off) as f64 / 1e9;
        println!("mmap-pageable round {round}: {:.1} GB/s ({} MB in {:.2}s)", total / dt, total, dt);
    }
    // (b) pinned control
    let host = cu.alloc_pinned(sz).expect("pinned");
    unsafe { for i in (0..sz).step_by(1 << 20) { (host as *mut u8).add(i).write_volatile(1u8); } }
    for round in 0..2 {
        let t0 = Instant::now();
        let mut o = 0usize;
        while o + (43 << 20) <= sz {
            unsafe { cu.memcpy_async_htod(dev, (host as *const std::ffi::c_void).add(o), 43 << 20, stream) };
            o += 43 << 20;
        }
        cu.sync_stream(stream);
        let dt = t0.elapsed().as_secs_f64();
        let total = o as f64 / 1e9;
        println!("pinned        round {round}: {:.1} GB/s", total / dt);
    }
}
