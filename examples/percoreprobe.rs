// Per-core isolation: streaming-from-DRAM vs hot-cache rowdot rates,
// single-threaded, no rayon noise. Decides whether the kernel is
// latency-exposed (memory) or throughput-bound (ALU).
use std::time::Instant;

#[cfg(windows)]
fn main() {
    tensorhive::tier::enable_lock_memory_privilege();
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE,
    };
    let cols = 6144usize;
    let rowb = 2016usize;
    let h = vec![0.01f32; cols];
    let q8h = tensorhive::quant::quantize_act_k256(&h);

    // 2GB large-page region, never fits cache
    let total = 2usize << 30;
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
    let w = unsafe { std::slice::from_raw_parts(p as *const u8, total) };
    let rows_total = total / rowb;

    // 1. single-core streaming from DRAM (linear through 2GB)
    let t0 = Instant::now();
    let mut acc = 0f32;
    let nrows = rows_total.min(500_000);
    for r in 0..nrows {
        acc += tensorhive::quant::dot_q2k_q8k(&w[r * rowb..(r + 1) * rowb], &q8h);
    }
    std::hint::black_box(acc);
    let dt = t0.elapsed().as_secs_f64();
    println!("1core DRAM-streaming x1 : {:.2} GB/s", nrows as f64 * rowb as f64 / 1e9 / dt);

    // 2. same but rows4 x4-interleaved
    let t0 = Instant::now();
    let mut acc = 0f32;
    let mut r = 0usize;
    let mut cnt = 0usize;
    while r + 3 < nrows {
        let out = tensorhive::quant::dot_q2k_q8k_rows4([
            &w[r * rowb..(r + 1) * rowb],
            &w[(r + 1) * rowb..(r + 2) * rowb],
            &w[(r + 2) * rowb..(r + 3) * rowb],
            &w[(r + 3) * rowb..(r + 4) * rowb],
        ], &q8h);
        acc += out[0] + out[1] + out[2] + out[3];
        r += 4;
        cnt += 4;
    }
    std::hint::black_box(acc);
    let dt = t0.elapsed().as_secs_f64();
    println!("1core DRAM-stream rows4 : {:.2} GB/s", cnt as f64 * rowb as f64 / 1e9 / dt);

    // 3. hot-cache single core over a small window
    let hot_rows = 2000usize; // 4MB
    let t0 = Instant::now();
    let mut acc = 0f32;
    let reps = 300usize;
    for rep in 0..reps {
        let r = rep % hot_rows;
        acc += tensorhive::quant::dot_q2k_q8k(&w[r * rowb..(r + 1) * rowb], &q8h);
    }
    std::hint::black_box(acc);
    let dt = t0.elapsed().as_secs_f64();
    println!("1core hot-cache         : {:.2} GB/s", reps as f64 * rowb as f64 / 1e9 / dt);

    // 4. dense-load-only single core streaming (memory ceiling per core)
    let t0 = Instant::now();
    let mut acc2 = 0u64;
    unsafe {
        let mut q = p as *const u64;
        let end = (p as usize + total) as *const u64;
        while q < end {
            acc2 = acc2.wrapping_add(q.read_volatile());
            q = q.add(8);
        }
    }
    std::hint::black_box(acc2);
    let dt = t0.elapsed().as_secs_f64();
    println!("1core dense-load-stream : {:.2} GB/s", total as f64 / 1e9 / dt);
    println!("percore-done");
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
