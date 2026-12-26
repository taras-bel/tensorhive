// Isolate: is a 43MB DMA copy slow per-se (submission latency / mechanism)
// or only under CPU-memory contention? Copies the same size as the expert
// down-projection, no compute running.
use std::time::Instant;

#[cfg(windows)]
fn main() {
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) if c.device_ready() => c,
        _ => { println!("no cuda"); return; }
    };
    tensorhive::tier::enable_lock_memory_privilege();
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE,
    };
    let total = 4usize << 30;
    let lpmin = unsafe { windows_sys::Win32::System::Memory::GetLargePageMinimum() } as usize;
    let total = (total + lpmin - 1) / lpmin * lpmin;
    let p = unsafe {
        VirtualAlloc(std::ptr::null(), total, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE)
    };
    if p.is_null() { println!("alloc fail"); return; }
    unsafe {
        let mut q = p as *mut u8;
        for _ in 0..total / (1 << 20) { q.write_volatile(1u8); q = q.add(1 << 20); }
    }
    let rc = cu.host_register(p, total);
    println!("register rc={rc}");
    let dev = cu.alloc_raw(256 << 20).expect("dev");
    let stream = cu.create_stream().unwrap();
    for &sz_mb in &[43usize, 43, 109, 256, 43, 43] {
        let bytes = sz_mb << 20;
        let src = p as *const std::ffi::c_void;
        let t0 = Instant::now();
        cu.memcpy_async_htod(dev, src, bytes, stream);
        let enq = t0.elapsed().as_secs_f64();
        cu.sync_stream(stream);
        let tot = t0.elapsed().as_secs_f64();
        println!("{sz_mb}MB solo: {:.1} GB/s total {:.2}ms (enqueue {:.3}ms)", bytes as f64 / 1e9 / tot, tot * 1e3, enq * 1e3);
    }
    // enqueue now, sync later — measure pure execution by overlapping the wait
    let bytes = 43usize << 20;
    let t0 = Instant::now();
    cu.memcpy_async_htod(dev, p as *const std::ffi::c_void, bytes, stream);
    // host does unrelated work for 1ms before syncing
    let mut x = 0u64;
    while t0.elapsed().as_secs_f64() < 0.001 { x = x.wrapping_add(1); }
    std::hint::black_box(x);
    cu.sync_stream(stream);
    let tot = t0.elapsed().as_secs_f64();
    println!("43MB with 1ms delayed sync: total {:.2}ms", tot * 1e3);
    println!("dmasz-done");
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
