// The decisive split-compute measurement: production-pattern rowdot CPU compute
// running SOLO vs CONCURRENT with copy-engine DMA streaming out of the same
// large-page arena. If the rowdot pattern is latency-bound (not DRAM-bandwidth
// bound), the DMA lane should be nearly free -> split-compute justified.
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
    let size = 16usize << 30;
    let lpmin = unsafe { windows_sys::Win32::System::Memory::GetLargePageMinimum() } as usize;
    let total = (size + lpmin - 1) / lpmin * lpmin;
    let p = unsafe {
        VirtualAlloc(std::ptr::null(), total, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE)
    };
    if p.is_null() { println!("alloc fail"); return; }
    unsafe {
        let mut q = p as *mut u8;
        for _ in 0..total / (1 << 20) { q.write_volatile(1u8); q = q.add(1 << 20); }
    }
    println!("arena {:.1}GB", total as f64 / 1e9);
    let rc = cu.host_register(p, total);
    println!("register rc={rc}");
    let dev = cu.alloc_raw(512 << 20).expect("dev");
    let stream = cu.create_stream().unwrap();

    let cols = 6144usize;
    let rowb = 2016usize;
    let h = vec![0.01f32; cols];
    let q8h = tensorhive::quant::quantize_act_k256(&h);
    let rows = 16384usize;
    let mat_bytes = rows * rowb;
    let nmats = total / mat_bytes;
    let base = p as usize;

    // production-pattern cpu pass over 8 matrices; returns GB/s
    let cpu_pass = |label: &str| -> f64 {
        let t0 = Instant::now();
        for mi in 0..8usize {
            let mstart = base + (mi % nmats) * mat_bytes;
            let w = unsafe { std::slice::from_raw_parts(mstart as *const u8, mat_bytes) };
            let nchunk = (rows + 127) / 128;
            (0..nchunk).into_par_iter().for_each(|c| {
                let r0 = c * 128;
                let r1 = (r0 + 128).min(rows);
                let mut acc = 0f32;
                for r in r0..r1 {
                    acc += tensorhive::quant::dot_q2k_q8k(&w[r * rowb..(r + 1) * rowb], &q8h);
                }
                std::hint::black_box(acc);
            });
        }
        let dt = t0.elapsed().as_secs_f64();
        let bw = 8.0 * mat_bytes as f64 / 1e9 / dt;
        println!("{label}: cpu {bw:.1} GB/s");
        bw
    };

    let solo1 = cpu_pass("cpu solo #1        ");
    // concurrent: dma thread streams copies while cpu pass runs
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    struct SendPtr(usize);
    unsafe impl Send for SendPtr {}
    let cu_ptr = SendPtr(&cu as *const tensorhive::cuda::Cuda as usize);
    let dev_ptr = SendPtr(dev as usize);
    let stream_ptr = SendPtr(stream as usize);
    let base_ptr = SendPtr(p as usize);
    let chunk: usize = std::env::var("CONC_CHUNK_MB").ok().and_then(|s| s.parse().ok()).unwrap_or(256usize) << 20;
    let dma_thread = std::thread::spawn(move || {
        let cu = unsafe { &*(cu_ptr.0 as *const tensorhive::cuda::Cuda) };
        let dev = dev_ptr.0 as *mut std::ffi::c_void;
        let stream = stream_ptr.0 as *mut std::ffi::c_void;
        let base = base_ptr.0 as *mut u8;
        let mut moved = 0usize;
        let mut it = 0usize;
        while !stop2.load(std::sync::atomic::Ordering::Relaxed) {
            let off = (it * chunk) % (total - chunk);
            let src = unsafe { base.add(off) } as *const std::ffi::c_void;
            cu.memcpy_async_htod(dev, src, chunk, stream);
            cu.sync_stream(stream);
            moved += chunk;
            it += 1;
        }
        moved
    });
    let t0 = Instant::now();
    let conc = cpu_pass("cpu concurrent-dma ");
    let cpu_secs = t0.elapsed().as_secs_f64();
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let moved = dma_thread.join().unwrap();
    let dma_bw = moved as f64 / 1e9 / cpu_secs;
    println!("concurrent aggregate: cpu {conc:.1} (solo {solo1:.1}) + dma {dma_bw:.1} = {:.1} GB/s", conc + dma_bw);
    println!("concprobe-done");
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
