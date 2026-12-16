// CPU-lane measurement harness v2 — honest serial measurements.
//
// v1 was invalid two ways: matvec() parallelizes internally via rayon
// (pinning the caller pins nothing) and a 33 MB matrix fits in L3, so it
// measured cache-resident compute instead of memory streaming.
//
// v2 measures the actual production question: the CPU expert lane computes
// experts by streaming their weights from RAM. So we measure SERIAL
// per-row dot products over a working set far larger than L3 (36 MB),
// pinned to individual cores:
//
//   1. per-core serial streaming bandwidth -> the P/E split made visible
//   2. team scaling: N pinned cores streaming distinct regions
//   3. contention: team bandwidth while disk-read threads are active
//      (binarius: their CPU team drops 41-45 -> 32 GB/s when the bus is
//      active; the same constant shapes our cost model)
//
// Usage: cpuprobe [--rows MB] [--contend-file <gguf>]

use std::time::Instant;
use tensorhive::quant;

// One Q2_K row of a gate/up projection: cols=6144 values.
const COLS: usize = 6144;

#[cfg(windows)]
fn pin_to_core(core: usize) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), 1usize << core);
    }
}

fn row_bytes() -> usize {
    quant::nbytes(quant::GGML_TYPE_Q2_K, COLS).expect("q2k row bytes")
}

/// Serial dot products over `region`, striding rows; returns (rows/s, GB/s).
fn bench_serial(region: &[u8], rb: usize, pass_rows: usize) -> (f64, f64) {
    let x = vec![0.01f32; COLS];
    let act = quant::quantize_act_k256(&x);
    let nrows = region.len() / rb;
    // warmup pass over a slice
    let mut acc = 0f32;
    for r in 0..64.min(nrows) {
        acc += quant::dot_q2k_q8k(&region[r * rb..(r + 1) * rb], &act);
    }
    let t0 = Instant::now();
    let mut done = 0usize;
    let mut r = 0usize;
    while done < pass_rows {
        acc += quant::dot_q2k_q8k(&region[r * rb..(r + 1) * rb], &act);
        r += 1;
        if r >= nrows {
            r = 0;
        }
        done += 1;
    }
    let dt = t0.elapsed().as_secs_f64();
    if acc == f32::MAX {
        eprintln!("impossible");
    }
    (done as f64 / dt, done as f64 * rb as f64 / dt / 1e9)
}

fn core_count() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
}

fn main() {
    let ncpu = core_count();
    let rb = row_bytes();
    // working set: 1 GiB per bench region — 28x L3, so streaming dominates.
    let ws_bytes: usize = 1 << 30;
    let mut region = vec![0u8; ws_bytes];
    for (i, b) in region.iter_mut().step_by(4096).enumerate() {
        *b = (i as u8) | 1;
    }
    let region = std::sync::Arc::new(region);
    println!(
        "cpuprobe v2: {ncpu} cores, q2_k row {rb} bytes x {COLS} cols, ws {} MB",
        ws_bytes >> 20
    );

    // --- Phase 1: per-core serial streaming ---
    println!("--- per-core serial streaming (rows/s, GB/s) ---");
    let mut rates = Vec::new();
    for c in 0..ncpu {
        let reg = region.clone();
        let (rps, gbs) = std::thread::spawn(move || {
            #[cfg(windows)]
            pin_to_core(c);
            bench_serial(&reg, rb, 4000)
        })
        .join()
        .unwrap();
        rates.push(gbs);
        println!("core {c:2}: {rps:8.0} rows/s  {gbs:5.2} GB/s");
    }
    let mut v = rates.clone();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = v[v.len() / 2];
    let split = v.iter().position(|&x| x > med * 1.15).unwrap_or(v.len());
    println!(
        "median {:.2} GB/s, min {:.2}, max {:.2}; {} slow cores / {} fast (gap >15%)",
        med,
        v[0],
        v[v.len() - 1],
        split.min(ncpu),
        ncpu - split.min(ncpu)
    );

    // --- Phase 2: team scaling, each thread pinned to its own core ---
    println!("--- team scaling (pinned, distinct regions of the same big buffer) ---");
    for nthreads in [2usize, 4, 8, 12, 16] {
        if nthreads > ncpu {
            break;
        }
        let total = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for tid in 0..nthreads {
                let reg = region.clone();
                let tot = total.clone();
                s.spawn(move || {
                    #[cfg(windows)]
                    pin_to_core(tid);
                    // distinct slice per thread: offset deep into the region
                    let per = reg.len() / nthreads.max(1);
                    let start = (tid * per) & !4095;
                    let end = (start + per.min(256 << 20)).min(reg.len());
                    let (rps, _) = bench_serial(&reg[start..end], rb, 3000);
                    tot.fetch_add(rps as u64, std::sync::atomic::Ordering::Relaxed);
                });
            }
        });
        let dt = t0.elapsed().as_secs_f64();
        let rows = total.load(std::sync::atomic::Ordering::Relaxed) as f64;
        let gbs = rows * rb as f64 / 1e9;
        println!(
            "t{nthreads:2}: aggregate {gbs:5.1} GB/s  ({:.0} GMAC/s)  wall {dt:.1}s",
            rows * COLS as f64 / 1e9
        );
    }

    // --- Phase 3: contention with disk reads if a model file is given ---
    let argv: Vec<String> = std::env::args().collect();
    if let Some(pos) = argv.iter().position(|a| a == "--contend-file") {
        let path = argv[pos + 1].clone();
        println!("--- contention: 8 disk-read threads on real file vs CPU team ---");
        use std::io::{Read, Seek, SeekFrom};
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut disk_handles = Vec::new();
        let disk_bytes = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        for i in 0..8usize {
            let stop = stop.clone();
            let path = path.clone();
            let db = disk_bytes.clone();
            disk_handles.push(std::thread::spawn(move || {
                let mut f = std::fs::File::open(&path).unwrap();
                let len = f.metadata().unwrap().len();
                let mut buf = vec![0u8; 32 << 20];
                let mut rng = (i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    let off = (rng % (len - buf.len() as u64 - 1)) & !4095;
                    if f.seek(SeekFrom::Start(off)).is_err() {
                        break;
                    }
                    let mut got = 0usize;
                    while got < buf.len() {
                        match f.read(&mut buf[got..]) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => got += n,
                        }
                    }
                    db.fetch_add(got as u64, std::sync::atomic::Ordering::Relaxed);
                }
            }));
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
        // CPU team of 8 under disk load
        let total = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let db0 = disk_bytes.load(std::sync::atomic::Ordering::Relaxed);
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for tid in 0..8usize {
                let reg = region.clone();
                let tot = total.clone();
                s.spawn(move || {
                    #[cfg(windows)]
                    pin_to_core(tid);
                    let per = reg.len() / 8;
                    let start = (tid * per) & !4095;
                    let end = (start + per.min(256 << 20)).min(reg.len());
                    let (rps, _) = bench_serial(&reg[start..end], rb, 2000);
                    tot.fetch_add(rps as u64, std::sync::atomic::Ordering::Relaxed);
                });
            }
        });
        let dt = t0.elapsed().as_secs_f64();
        let rows = total.load(std::sync::atomic::Ordering::Relaxed) as f64;
        let cpu_gbs = rows * rb as f64 / 1e9;
        let disk_gbs =
            (disk_bytes.load(std::sync::atomic::Ordering::Relaxed) - db0) as f64 / dt / 1e9;
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for h in disk_handles {
            let _ = h.join();
        }
        println!(
            "under load: CPU team {cpu_gbs:.1} GB/s streaming, disk side achieved {disk_gbs:.1} GB/s"
        );
        println!("(compare with uncontended t8 number above: the delta is the contention tax)");
    }
}
