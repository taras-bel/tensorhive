// Isolate the single-stream bottleneck: one thread, overlapped IO,
// vary handle count x chunk size. Production shape: sequential chunks
// of one contiguous 109MB region (an expert), recycled aligned memory.
use std::time::Instant;

#[cfg(windows)]
fn main() {
    use std::os::windows::ffi::OsStrExt as _;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_IO_PENDING, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, ReadFile, FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_GENERIC_READ,
        FILE_SHARE_READ, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};

    let path = std::env::args().nth(1).expect("usage: hprobe <model.gguf>");
    let wide: Vec<u16> = std::path::Path::new(&path).as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let flen = std::fs::metadata(&path).unwrap().len();
    const REGION: u64 = 109 << 20;

    for &(nhandle, chunk_kb, depth) in &[
        (1usize, 2048u64, 8usize),
        (2, 2048, 8),
        (4, 2048, 8),
        (2, 8192, 4),
        (1, 8192, 4),
        (4, 4096, 8),
        (8, 2048, 8),
    ] {
        unsafe {
            let hs: Vec<_> = (0..nhandle).map(|_| {
                CreateFileW(wide.as_ptr(), FILE_GENERIC_READ, FILE_SHARE_READ,
                    std::ptr::null(), OPEN_EXISTING,
                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, std::ptr::null_mut())
            }).collect();
            if hs.iter().any(|&h| h == INVALID_HANDLE_VALUE) { eprintln!("open fail"); return; }
            let chunk = chunk_kb << 10;
            let arena_len = depth * chunk as usize;
            let layout = std::alloc::Layout::from_size_align(arena_len, 4096).unwrap();
            let arena = std::alloc::alloc(layout);
            // pre-fault the arena once (recycled-memory case)
            for i in 0..arena_len / 4096 { std::ptr::write_volatile(arena.add(i * 4096), 0); }

            let t0 = Instant::now();
            let iters = 24u64;
            let mut rng: u64 = 0x42;
            for _it in 0..iters {
                rng ^= rng << 13; rng ^= rng >> 7;
                let maxoff = flen - REGION - 8192;
                let base = (rng % maxoff) & !4095;
                let nchunk = REGION / chunk; // integer number of chunks per region
                let mut ovs: Vec<OVERLAPPED> = (0..depth).map(|_| std::mem::zeroed()).collect();
                let mut job_of = vec![0u64; depth];
                let mut active = vec![false; depth];
                let mut next = 0u64;
                let mut harvested = 0u64;
                // prime
                for s in 0..depth.min(nchunk as usize) {
                    let off = base + next * chunk;
                    ovs[s] = std::mem::zeroed();
                    ovs[s].Anonymous.Anonymous.Offset = (off & 0xFFFF_FFFF) as u32;
                    ovs[s].Anonymous.Anonymous.OffsetHigh = (off >> 32) as u32;
                    let h = hs[(next as usize) % nhandle];
                    let ok = ReadFile(h, arena.add(s * chunk as usize), chunk as u32, std::ptr::null_mut(), &mut ovs[s]);
                    let err = GetLastError();
                    if ok == 0 && err != ERROR_IO_PENDING { eprintln!("read fail"); return; }
                    job_of[s] = next; active[s] = true; next += 1;
                }
                while harvested < nchunk {
                    for s in 0..depth.min(nchunk as usize) {
                        if !active[s] { continue; }
                        let mut done = 0u32;
                        let hh = hs[(job_of[s] as usize) % nhandle];
                        let r = GetOverlappedResult(hh, &ovs[s], &mut done, 1);
                        if r == 0 { eprintln!("ovl fail"); return; }
                        active[s] = false; harvested += 1;
                        if next < nchunk {
                            let off = base + next * chunk;
                            ovs[s] = std::mem::zeroed();
                            ovs[s].Anonymous.Anonymous.Offset = (off & 0xFFFF_FFFF) as u32;
                            ovs[s].Anonymous.Anonymous.OffsetHigh = (off >> 32) as u32;
                            let h2 = hs[(next as usize) % nhandle];
                            let ok = ReadFile(h2, arena.add(s * chunk as usize), chunk as u32, std::ptr::null_mut(), &mut ovs[s]);
                            let err = GetLastError();
                            if ok == 0 && err != ERROR_IO_PENDING { eprintln!("read fail2"); return; }
                            job_of[s] = next; active[s] = true; next += 1;
                        }
                    }
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            let gb = iters as f64 * REGION as f64 / dt / 1e9;
            println!("handles{nhandle} chunk{}KB depth{depth}: {gb:.2} GB/s ({:.0} ms/region)", chunk_kb, dt / iters as f64 * 1000.0);
            for h in hs { CloseHandle(h); }
            std::alloc::dealloc(arena, layout);
        }
    }
}

#[cfg(not(windows))]
fn main() { eprintln!("windows only"); }
