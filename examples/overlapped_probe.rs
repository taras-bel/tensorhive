// Overlapped IO depth scaling on the real (time-aged) model file.
// The sync-per-thread pattern caps ~8 GB/s at 8 threads; production
// candidates (llama.cpp, ninfer, weaver) all use overlapped/async reads
// with several requests in flight per thread. This measures the queue-
// depth knee on aged NAND: threads x depth grid, expert-sized blocks.
use std::io::Read as _;
use std::time::Instant;

const BLOCK: usize = 109 << 20; // expert triple

#[cfg(windows)]
fn main() {
    use std::os::windows::ffi::OsStrExt as _;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_IO_PENDING, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, ReadFile, FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_GENERIC_READ,
        FILE_SHARE_READ, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};

    let path = std::env::args().nth(1).expect("usage: overlapped_probe <model.gguf>");
    let wide: Vec<u16> = std::path::Path::new(&path).as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let flen = std::fs::metadata(&path).unwrap().len();
    println!("file {:.1} GB (aged by time — the honest case)", flen as f64 / 1e9);

    for &(threads, depth) in &[(1usize, 4usize), (2, 4), (4, 2), (4, 4), (8, 1), (8, 2), (8, 4)] {
        let bytes_done = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let wide = wide.clone();
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for tid in 0..threads {
                let bd = bytes_done.clone();
                let stop = stop.clone();
                let wide = wide.clone();
                s.spawn(move || unsafe {
                    let h = CreateFileW(
                        wide.as_ptr(), FILE_GENERIC_READ, FILE_SHARE_READ,
                        std::ptr::null(), OPEN_EXISTING,
                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, std::ptr::null_mut(),
                    );
                    if h == INVALID_HANDLE_VALUE { eprintln!("open fail"); return; }
                    let slot_len = BLOCK / depth;
                    let layout = std::alloc::Layout::from_size_align(BLOCK, 4096).unwrap();
                    let buf = std::alloc::alloc(layout);
                    if buf.is_null() { return; }
                    let mut ovs: Vec<OVERLAPPED> = Vec::with_capacity(depth);
                    let mut rng = (tid as u64 + 3).wrapping_mul(0x9E3779B97F4A7C15);
                    // issue depth requests at random expert-aligned offsets, then
                    // continuously re-issue completed slots at fresh offsets.
                    let mut issued = vec![false; depth];
                    loop {
                        if stop.load(std::sync::atomic::Ordering::Relaxed) { break; }
                        for slot in 0..depth {
                            if !issued[slot] {
                                rng ^= rng << 13; rng ^= rng >> 7;
                                let maxoff = flen as usize - BLOCK - 4096;
                                let off = ((rng as usize % maxoff) & !4095) as u64 + (slot * slot_len) as u64;
                                while ovs.len() <= slot { ovs.push(std::mem::zeroed()); }
                                ovs[slot] = std::mem::zeroed();
                                ovs[slot].Anonymous.Anonymous.Offset = (off & 0xFFFF_FFFF) as u32;
                                ovs[slot].Anonymous.Anonymous.OffsetHigh = (off >> 32) as u32;
                                let want = slot_len as u32;
                                let dst = buf.add(slot * slot_len);
                                let ok = ReadFile(h, dst, want, std::ptr::null_mut(), &mut ovs[slot]);
                                let err = GetLastError();
                                if ok == 0 && err != ERROR_IO_PENDING {
                                    issued[slot] = false;
                                    continue;
                                }
                                issued[slot] = true;
                            }
                        }
                        // wait for slot 0 then harvest all completed
                        let mut all = true;
                        for slot in 0..depth {
                            if !issued[slot] { continue; }
                            let mut done = 0u32;
                            let r = GetOverlappedResult(h, &ovs[slot], &mut done, if slot == 0 { 1 } else { 0 });
                            if r != 0 && done > 0 {
                                bd.fetch_add(done as usize, std::sync::atomic::Ordering::Relaxed);
                                issued[slot] = false;
                            } else if slot == 0 && r == 0 {
                                all = false;
                            }
                        }
                        let _ = all;
                    }
                    CloseHandle(h);
                    std::alloc::dealloc(buf, layout);
                });
            }
            // let it run 6 seconds then stop
            s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_secs(6));
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
            });
        });
        let dt = t0.elapsed().as_secs_f64();
        let gb = bytes_done.load(std::sync::atomic::Ordering::Relaxed) as f64 / dt / 1e9;
        println!("t{threads} x depth{depth}: {gb:.2} GB/s");
    }
    // keep stdin pattern simple
    let _ = std::io::stdin().read(&mut []);
}

#[cfg(not(windows))]
fn main() {
    eprintln!("windows only");
}
