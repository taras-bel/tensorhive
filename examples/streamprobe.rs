// Feasibility probe for copy-engine streaming out of the RAM tier:
// 1. does cudaHostRegister accept large-page memory at all?
// 2. what copy bandwidth does DMA achieve straight out of large pages?
// 3. does CPU compute + PCIe DMA aggregate above CPU-only bandwidth,
//    or does DRAM contention cap the sum?
use rayon::prelude::*;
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
    let size: usize = std::env::var("STREAMPROBE_GB").ok().and_then(|s| s.parse().ok()).unwrap_or(4usize) << 30;
    let lpmin = unsafe { windows_sys::Win32::System::Memory::GetLargePageMinimum() } as usize;
    let total = (size + lpmin - 1) / lpmin * lpmin;
    let p = unsafe {
        VirtualAlloc(std::ptr::null(), total, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE)
    };
    if p.is_null() { println!("large-page alloc failed"); return; }
    unsafe {
        let mut q = p as *mut u8;
        for _ in 0..total / (1 << 20) {
            q.write_volatile(1u8);
            q = q.add(1 << 20);
        }
    }
    println!("large-page arena {:.1}GB ready", total as f64 / 1e9);

    // 1. registration gate
    let rc = cu.host_register(p, total);
    println!("cudaHostRegister(large pages): rc={rc}");

    let dev = match cu.alloc_raw(512 << 20) {
        Some(d) => d,
        None => { println!("dev alloc failed"); return; }
    };
    let stream = cu.create_stream().unwrap_or(std::ptr::null_mut());

    // 2. DMA bandwidth from large pages
    let chunk = 512usize << 20;
    let mut dma_best = 0.0f64;
    for round in 0..3 {
        let off = (round * chunk) % (total - chunk);
        let src = unsafe { (p as *mut u8).add(off) } as *const std::ffi::c_void;
        let t0 = Instant::now();
        let ok = cu.memcpy_async_htod(dev, src, chunk, stream);
        cu.sync_stream(stream);
        let dt = t0.elapsed().as_secs_f64();
        let bw = chunk as f64 / 1e9 / dt;
        dma_best = dma_best.max(bw);
        println!("DMA-from-LP round {round}: {bw:.1} GB/s (ok={}) ({}ms)", ok, dt * 1e3);
    }

    // 3. CPU-only baseline: parallel read-sum over full arena
    let cpu_read = |bytes: usize| -> f64 {
        let base = p as usize;
        let nthreads = 24usize;
        let per = bytes / nthreads;
        let t0 = Instant::now();
        (0..nthreads).into_par_iter().for_each(|t| {
            let mut acc = 0u64;
            let start = base + t * per;
            unsafe {
                let mut q = start as *const u64;
                let end = start + per;
                while (q as usize) < end {
                    acc = acc.wrapping_add(q.read_volatile());
                    q = q.add(4096 / 8); // stride one cacheline worth per page-ish
                }
            }
            std::hint::black_box(acc);
        });
        let dt = t0.elapsed().as_secs_f64();
        bytes as f64 / 1e9 / dt / 512.0 // rough: only sampled every 512th qword... adjust below
    };
    // simpler dense read benchmark instead
    let dense_read = |bytes: usize| -> f64 {
        let base = p as usize;
        let nthreads = 24usize;
        let per = (bytes / nthreads) & !4095usize;
        let t0 = Instant::now();
        (0..nthreads).into_par_iter().for_each(|t| {
            let mut acc = 0u64;
            let start = base + t * per;
            unsafe {
                let mut q = start as *const u64;
                let end = (start + per) as *const u64;
                while q < end {
                    acc = acc.wrapping_add(q.read_volatile());
                    q = q.add(8); // 64B stride = one qword per cacheline
                }
            }
            std::hint::black_box(acc);
        });
        let dt = t0.elapsed().as_secs_f64();
        bytes as f64 / 1e9 / dt
    };
    let _ = cpu_read;
    let cpu_alone = dense_read(total - lpmin);
    println!("CPU-only dense read over 4GB: {cpu_alone:.1} GB/s");

    // 4. concurrent: CPU reads whole arena while DMA loops copies
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    struct SendPtr(usize);
    unsafe impl Send for SendPtr {}
    let cu_ptr = SendPtr(&cu as *const tensorhive::cuda::Cuda as usize);
    let dev_ptr = SendPtr(dev as usize);
    let stream_ptr = SendPtr(stream as usize);
    let base_ptr = SendPtr(p as usize);
    let dma_thread = std::thread::spawn(move || {
        let cu = unsafe { &*(cu_ptr.0 as *const tensorhive::cuda::Cuda) };
        let dev = dev_ptr.0 as *mut std::ffi::c_void;
        let stream = stream_ptr.0 as *mut std::ffi::c_void;
        let base = base_ptr.0 as *mut u8;
        let mut bytes_moved = 0usize;
        let mut iter = 0usize;
        let t0 = Instant::now();
        while !stop2.load(std::sync::atomic::Ordering::Relaxed) {
            let off = (iter * chunk) % (total - chunk);
            let src = unsafe { base.add(off) } as *const std::ffi::c_void;
            cu.memcpy_async_htod(dev, src, chunk, stream);
            cu.sync_stream(stream);
            bytes_moved += chunk;
            iter += 1;
        }
        (bytes_moved, t0.elapsed().as_secs_f64())
    });
    let cpu_conc = dense_read(total - lpmin);
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let (dma_bytes, dma_secs) = dma_thread.join().unwrap();
    let dma_conc = dma_bytes as f64 / 1e9 / dma_secs.max(1e-6);
    println!("concurrent: cpu {cpu_conc:.1} + dma {dma_conc:.1} = {:.1} GB/s aggregate (cpu-alone {cpu_alone:.1}, dma-alone {dma_best:.1})",
        cpu_conc + dma_conc);
    cu.host_unregister(p);
    println!("streamprobe-done");
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
