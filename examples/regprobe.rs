// DMA HtoD throughput: cudaHostRegister'ed REGULAR 4KB pages vs pinned large pages.
// Production arena lost large pages (err 1450) — if registered regular memory
// copies slowly, that is the streaming wall.
use std::time::Instant;
fn main() {
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) if c.device_ready() => c,
        _ => { println!("no cuda"); return; }
    };
    let sz = 512usize << 20;
    let dev = cu.alloc_raw(sz).expect("dev");
    let stream = cu.create_stream().unwrap();
    // (a) regular anonymous memory, then registered
    let v = vec![1u8; sz];
    let p = v.as_ptr() as *mut std::ffi::c_void;
    let rc = unsafe { cu.host_register(p as *mut std::ffi::c_void, sz) };
    println!("register regular rc={rc}");
    for round in 0..2 {
        let t0 = Instant::now();
        let mut o = 0usize;
        while o + (43 << 20) <= sz {
            unsafe { cu.memcpy_async_htod(dev, (p as *const std::ffi::c_void).add(o), 43 << 20, stream) };
            o += 43 << 20;
        }
        cu.sync_stream(stream);
        let dt = t0.elapsed().as_secs_f64();
        println!("registered-regular round {round}: {:.1} GB/s", o as f64 / 1e9 / dt);
    }
    drop(v);
    // (b) cuda pinned control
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
        println!("pinned            round {round}: {:.1} GB/s", o as f64 / 1e9 / dt);
    }
}
