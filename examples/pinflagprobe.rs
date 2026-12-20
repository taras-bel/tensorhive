// Validate the pinned-host completion-flag design for miss uploads:
//   (a) does cuStreamWriteValue32 accept a PINNED HOST address on this WDDM stack?
//   (b) latency: memcpy_async x3 + write_value32(pinned) + host spin-poll
//       vs memcpy_async x3 + sync_stream (the current worker path)
//
//   cargo run --release --example pinflagprobe
use std::time::Instant;

fn main() {
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) => c,
        None => {
            eprintln!("no cuda");
            return;
        }
    };
    if !cu.memops_supported() {
        eprintln!("memops missing");
        return;
    }
    // pinned host flag slab + registered source memory + device dst
    let flag = cu.pinned_alloc(4096);
    if flag.is_null() {
        eprintln!("pinned alloc failed");
        return;
    }
    unsafe { std::ptr::write_volatile(flag as *mut u32, 0) };
    let src_len = 700usize << 10; // 700KB pieces, production shape
    let src = cu.pinned_alloc(src_len * 3);
    let dst = cu.alloc_raw(src_len * 3).unwrap_or(std::ptr::null_mut());
    if src.is_null() || dst.is_null() {
        eprintln!("alloc failed");
        return;
    }
    unsafe { std::ptr::write_bytes(src as *mut u8, 7, src_len * 3) };
    let stream = cu.create_stream().unwrap_or(std::ptr::null_mut());
    if stream.is_null() {
        eprintln!("no stream");
        return;
    }
    let Some(memcpy_async) = cu.memcpy_async_fn() else {
        eprintln!("no memcpy async");
        return;
    };
    let addr = flag as u64;

    // (a) write_value32 to pinned host — acceptance test
    let rc_ok = cu.stream_write_value32(stream, addr, 42);
    eprintln!("write_value32(pinned) accepted: {rc_ok}");
    if !cu.sync_stream(stream) {
        eprintln!("sync failed after write test");
    }
    let got = unsafe { std::ptr::read_volatile(flag as *mut u32) };
    eprintln!("pinned flag after sync: {got} (want 42)");
    unsafe { std::ptr::write_volatile(flag as *mut u32, 0) };

    // (b) latency race: 3 copies + flag write + host spin  vs  3 copies + sync_stream
    let mut seq = 1u32;
    let mut t_flag = 0f64;
    let mut t_sync = 0f64;
    for round in 0..200 {
        // path A: copies + write_value32(pinned) + host spin
        let t0 = Instant::now();
        for i in 0..3 {
            unsafe {
                memcpy_async(
                    (dst as *mut u8).add(i * src_len) as *mut std::ffi::c_void,
                    (src as *const u8).add(i * src_len) as *const std::ffi::c_void,
                    src_len,
                    1,
                    stream,
                );
            }
        }
        cu.stream_write_value32(stream, addr, seq);
        loop {
            let v = unsafe { std::ptr::read_volatile(flag as *mut u32) };
            if v >= seq { break; }
            std::hint::spin_loop();
        }
        t_flag += t0.elapsed().as_secs_f64() * 1e6;
        seq += 1;

        // path B: copies + sync_stream
        let t0 = Instant::now();
        for i in 0..3 {
            unsafe {
                memcpy_async(
                    (dst as *mut u8).add(i * src_len) as *mut std::ffi::c_void,
                    (src as *const u8).add(i * src_len) as *const std::ffi::c_void,
                    src_len,
                    1,
                    stream,
                );
            }
        }
        cu.sync_stream(stream);
        t_sync += t0.elapsed().as_secs_f64() * 1e6;
        if round == 0 {
            // warm both paths once before measuring
            t_flag = 0.0;
            t_sync = 0.0;
        }
    }
    eprintln!(
        "copies+writeflag+spin mean {:.1}us | copies+sync_stream mean {:.1}us (n199)",
        t_flag / 199.0,
        t_sync / 199.0
    );
}
