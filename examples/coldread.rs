// Cold-streaming comparison: mmap demand-paging vs direct big-buffer reads.
// Uses an uncached region of the model file (high offset, never touched by
// the engine's low-offset tests). For a fair cold comparison we read each
// region only once.
use std::time::Instant;

#[cfg(windows)]
fn main() {
    let path = std::env::args().nth(1).expect("usage: coldread <gguf>");
    // mmap dense streaming over 4GB at offset 20GB (likely cold)
    let file = std::fs::File::open(&path).unwrap();
    let len = file.metadata().unwrap().len() as usize;
    let start = 20usize << 30;
    let window = (4usize << 30).min(len - start - 1);
    // --- direct read test FIRST (before mmap warms anything): 24 threads x 32MB chunks
    {
        use std::sync::mpsc;
        let t0 = Instant::now();
        let nthreads = 8usize;
        let chunk = 32usize << 20;
        let total_chunks = window / chunk;
        let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let path2 = path.clone();
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                let c = counter.clone();
                let p = path2.clone();
                s.spawn(move || {
                    let f = std::fs::File::open(&p).unwrap();
                    use std::os::windows::io::AsRawHandle;
                    use std::io::{Read, Seek, SeekFrom};
                    let mut f2 = f.try_clone().unwrap();
                    let mut buf = vec![0u8; chunk];
                    let mut acc = 0u64;
                    loop {
                        let i = c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= total_chunks { break; }
                        let off = (start + i * chunk) as u64;
                        if f2.seek(SeekFrom::Start(off)).is_err() { break; }
                        if f2.read_exact(&mut buf).is_err() { break; }
                        acc = acc.wrapping_add(buf[0] as u64);
                    }
                    std::hint::black_box(acc);
                });
            }
        });
        let el = t0.elapsed().as_secs_f64();
        println!("direct-read 8th x32MB: {:.1} GB/s ({el:.2}s for {:.1} GB)", window as f64 / 1e9 / el, window as f64 / 1e9);
    }
    // --- mmap dense streaming over 4GB at offset 30GB (different region)
    {
        let start2 = 30usize << 30;
        let window2 = (4usize << 30).min(len - start2 - 1);
        let file2 = std::fs::File::open(&path).unwrap();
        let map = unsafe { memmap2::MmapOptions::new().map(&file2).unwrap() };
        let region = &map[start2..start2 + window2];
        let t0 = Instant::now();
        let nthreads = 8usize;
        let seg = region.len() / nthreads;
        let total = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        std::thread::scope(|s| {
            for t in 0..nthreads {
                let c = total.clone();
                s.spawn(move || {
                    let part = &region[t * seg..((t + 1) * seg).min(region.len())];
                    let mut acc = 0u64;
                    let n = part.len() / 8;
                    unsafe {
                        let p = part.as_ptr() as *const u64;
                        let mut i = 0usize;
                        while i < n {
                            acc = acc.wrapping_add(p.add(i).read_volatile());
                            i += 8; // 64B stride: every cacheline
                        }
                    }
                    c.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
                });
            }
        });
        let el = t0.elapsed().as_secs_f64();
        println!("mmap-stream 8th dense : {:.1} GB/s ({el:.2}s for {:.1} GB) chk {}", window2 as f64 / 1e9 / el, window2 as f64 / 1e9, total.load(std::sync::atomic::Ordering::Relaxed));
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
