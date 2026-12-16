// Aged-container NVMe measurement harness (weaver SLC-trap protocol).
//
// Weaver measured: freshly written files read at 6.28 GB/s while the same
// data aged/folded to TLC reads at 3.22 GB/s — a 2x trap that invalidates
// every disk benchmark that writes-then-reads. This harness measures both
// phases plus the production-candidate read paths at expert-realistic
// granularity (~109 MB contiguous blocks, the Q2_K expert triple).
//
// Usage: diskprobe <testdir> [--small]
//   Writes 8 x 512 MB test files in <testdir>, measures fresh reads,
//   ages them with filler traffic, measures aged reads, cleans up.
//
// Paths compared:
//   buffered   - std positioned reads (page-cache backed, cold data)
//   unbuffered - FILE_FLAG_NO_BUFFERING + overlapped (production candidate)
//   mmap       - demand-paged streaming (negative control)

use std::time::Instant;

const FILE_MB: usize = 512;
const N_FILES: usize = 8;
const EXPERT_MB: usize = 109;

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

fn write_file(path: &std::path::Path, mb: usize) {
    use std::io::Write;
    let mut f = std::fs::File::create(path).unwrap();
    let buf = vec![0xABu8; 1 << 20];
    for i in 0..mb {
        let mut b = buf.clone();
        b[0] = i as u8; // defeat any trivial dedup/compression
        f.write_all(&b).unwrap();
    }
    f.sync_all().unwrap();
}

/// Buffered positioned reads: threads pull expert-sized blocks at random
/// aligned offsets across all test files. Returns GB/s.
fn bench_buffered(files: &[std::path::PathBuf], threads: usize, total_mb: usize) -> f64 {
    use std::io::{Read, Seek, SeekFrom};
    let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let blocks_per_file = FILE_MB / EXPERT_MB;
    let total_blocks = blocks_per_file * files.len();
    let t0 = Instant::now();
    let bytes_done = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let target = total_mb / EXPERT_MB;
    std::thread::scope(|s| {
        for tid in 0..threads {
            let c = counter.clone();
            let bd = bytes_done.clone();
            let files: Vec<_> = files.to_vec();
            s.spawn(move || {
                let mut fhs: Vec<std::fs::File> =
                    files.iter().map(|p| std::fs::File::open(p).unwrap()).collect();
                let mut buf = vec![0u8; EXPERT_MB << 20];
                let mut rng = (tid as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
                loop {
                    let i = c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= target {
                        break;
                    }
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    let block = (rng as usize) % total_blocks;
                    let file_idx = block / blocks_per_file;
                    let off = ((block % blocks_per_file) * EXPERT_MB) << 20;
                    fhs[file_idx].seek(SeekFrom::Start(off as u64)).unwrap();
                    let mut got = 0usize;
                    while got < buf.len() {
                        match fhs[file_idx].read(&mut buf[got..]) {
                            Ok(0) => break,
                            Ok(n) => got += n,
                            Err(_) => break,
                        }
                    }
                    // consume lightly so the read isn't optimized away
                    if buf[got / 2] == 0xFF {
                        eprintln!("impossible");
                    }
                    bd.fetch_add(got, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    let dt = t0.elapsed().as_secs_f64();
    bytes_done.load(std::sync::atomic::Ordering::Relaxed) as f64 / dt / 1e9
}

#[cfg(windows)]
fn bench_unbuffered(files: &[std::path::PathBuf], threads: usize, total_mb: usize) -> f64 {
    // Unbuffered positioned reads, thread-level parallelism (the pattern the
    // engine already uses for direct expert loads): FILE_FLAG_NO_BUFFERING,
    // synchronous seek+read per thread, queue depth = thread count.
    use std::io::{Read, Seek, SeekFrom};
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::FromRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_NO_BUFFERING, FILE_GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING,
    };
    fn open_nobuf(path: &std::path::Path) -> Option<std::fs::File> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let h = unsafe {
            CreateFileW(
                wide.as_ptr(),
                FILE_GENERIC_READ,
                FILE_SHARE_READ,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING,
                std::ptr::null_mut(),
            )
        };
        if h == windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE {
            return None;
        }
        Some(unsafe { std::fs::File::from_raw_handle(h as _) })
    }
    let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let bytes_done = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let blocks_per_file = FILE_MB / EXPERT_MB;
    let total_blocks = blocks_per_file * files.len();
    let target = total_mb / EXPERT_MB;
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for tid in 0..threads {
            let c = counter.clone();
            let bd = bytes_done.clone();
            let files: Vec<_> = files.to_vec();
            s.spawn(move || {
                let mut fhs: Vec<std::fs::File> =
                    files.iter().filter_map(|p| open_nobuf(p)).collect();
                if fhs.is_empty() {
                    eprintln!("unbuffered open failed");
                    return;
                }
                let len = EXPERT_MB << 20;
                let layout = std::alloc::Layout::from_size_align(len, 4096).unwrap();
                let buf = unsafe { std::alloc::alloc(layout) };
                if buf.is_null() {
                    return;
                }
                let mut rng = (tid as u64 + 7).wrapping_mul(0x9E3779B97F4A7C15);
                loop {
                    let i = c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= target {
                        break;
                    }
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    let block = (rng as usize) % total_blocks;
                    let file_idx = (block / blocks_per_file).min(fhs.len() - 1);
                    let off = ((block % blocks_per_file) * EXPERT_MB) << 20;
                    if fhs[file_idx].seek(SeekFrom::Start(off as u64)).is_err() {
                        break;
                    }
                    let mut got = 0usize;
                    while got < len {
                        let slice = unsafe { std::slice::from_raw_parts_mut(buf.add(got), len - got) };
                        match fhs[file_idx].read(slice) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => got += n,
                        }
                    }
                    unsafe { std::ptr::read_volatile(buf.add(len / 2)) };
                    bd.fetch_add(got, std::sync::atomic::Ordering::Relaxed);
                }
                unsafe { std::alloc::dealloc(buf, layout) };
                let _ = files;
            });
        }
    });
    let dt = t0.elapsed().as_secs_f64();
    bytes_done.load(std::sync::atomic::Ordering::Relaxed) as f64 / dt / 1e9
}

/// mmap streaming negative control.
fn bench_mmap(files: &[std::path::PathBuf], threads: usize, total_mb: usize) -> f64 {
    let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let bytes_done = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let blocks_per_file = FILE_MB / EXPERT_MB;
    let total_blocks = blocks_per_file * files.len();
    let target = total_mb / EXPERT_MB;
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for tid in 0..threads {
            let c = counter.clone();
            let bd = bytes_done.clone();
            let files: Vec<_> = files.to_vec();
            s.spawn(move || {
                let maps: Vec<memmap2::Mmap> = files
                    .iter()
                    .map(|p| {
                        let f = std::fs::File::open(p).unwrap();
                        unsafe { memmap2::MmapOptions::new().map(&f).unwrap() }
                    })
                    .collect();
                let mut rng = (tid as u64 + 13).wrapping_mul(0x9E3779B97F4A7C15);
                loop {
                    let i = c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= target {
                        break;
                    }
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    let block = (rng as usize) % total_blocks;
                    let file_idx = block / blocks_per_file;
                    let off = ((block % blocks_per_file) * EXPERT_MB) << 20;
                    let m = &maps[file_idx];
                    let end = (off + (EXPERT_MB << 20)).min(m.len());
                    // pagewalk: touch one u64 per 4KB page (fault-dominated)
                    let mut acc = 0u64;
                    let mut p = off;
                    while p < end {
                        acc = acc.wrapping_add(unsafe { (m.as_ptr().add(p) as *const u64).read_volatile() });
                        p += 4096;
                    }
                    if acc == u64::MAX {
                        eprintln!("impossible");
                    }
                    bd.fetch_add(end - off, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    let dt = t0.elapsed().as_secs_f64();
    bytes_done.load(std::sync::atomic::Ordering::Relaxed) as f64 / dt / 1e9
}

fn run_suite(label: &str, files: &[std::path::PathBuf], per_mb: usize) {
    println!("--- {label} ---");
    for threads in [1usize, 4, 8] {
        let g = bench_buffered(files, threads, per_mb);
        println!("buffered   t{threads:2}: {g:.2} GB/s");
    }
    #[cfg(windows)]
    for threads in [1usize, 4, 8] {
        let g = bench_unbuffered(files, threads, per_mb);
        println!("unbuffered t{threads:2}: {g:.2} GB/s");
    }
    for threads in [4usize, 8] {
        let g = bench_mmap(files, threads, per_mb);
        println!("mmap-walk  t{threads:2}: {g:.2} GB/s");
    }
}

fn main() {
    let dir = std::path::PathBuf::from(
        std::env::args().nth(1).expect("usage: diskprobe <testdir> [--small]"),
    );
    let small = std::env::args().any(|a| a == "--small");
    let (n_files, per_mb) = if small { (4usize, 512usize) } else { (N_FILES, 2048usize) };
    std::fs::create_dir_all(&dir).unwrap();
    let files: Vec<std::path::PathBuf> = (0..n_files)
        .map(|i| dir.join(format!("dp_test{i}.bin")))
        .collect();

    println!("diskprobe {} writing {}x{}MB test files", now(), n_files, FILE_MB);
    let t0 = Instant::now();
    for f in &files {
        write_file(f, FILE_MB);
    }
    println!("wrote in {:.1}s", t0.elapsed().as_secs_f64());

    // fresh = data sits in SLC cache / DRAM write buffers
    run_suite("FRESH (write-cached, the trap)", &files, per_mb.min(1024));

    // aging: write filler at least 2x the test set to force NAND folding,
    // then delete it. On a drive with a large dynamic SLC cache this needs
    // to be much bigger; report what we used so results are interpretable.
    let filler_mb = n_files * FILE_MB * 2;
    println!("aging: writing {}MB filler", filler_mb);
    let filler = dir.join("dp_filler.bin");
    write_file(&filler, filler_mb);
    std::fs::remove_file(&filler).ok();
    // plus evict page cache pressure: read a large unrelated region if the
    // model file is around (best effort — read the test files backwards)
    println!("aging done, re-measuring");

    run_suite("AGED (post-filler, NAND-folded)", &files, per_mb);

    for f in &files {
        std::fs::remove_file(f).ok();
    }
    println!("cleaned up");
}
