
#[cfg(windows)]
fn main() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE,
    };
    unsafe {
        tensorhive::tier::large_pages_available();
        let lpmin = windows_sys::Win32::System::Memory::GetLargePageMinimum() as usize;
        let mut total = 0usize;
        let mut ptrs = Vec::new();
        loop {
            let sz = (4usize << 30) / lpmin * lpmin;
            let p = VirtualAlloc(std::ptr::null(), sz, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
            if p.is_null() { break; }
            total += sz;
            ptrs.push((p, sz));
            if ptrs.len() >= 12 { break; }
        }
        println!("cumulative 4GB chunks: {} total {:.1} GB", ptrs.len(), total as f64 / 1e9);
        for gb in [8usize, 4, 2] {
            let sz = (gb << 30) / lpmin * lpmin;
            let p = VirtualAlloc(std::ptr::null(), sz, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
            println!("after chunks, +{} GB: {}", gb, if p.is_null() { "FAIL".to_string() } else { "OK".to_string() });
            if !p.is_null() { total += sz; break; }
        }
        println!("grand total available now: {:.1} GB", total as f64 / 1e9);
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
