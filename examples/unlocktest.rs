// Does VirtualUnlock drop file-backed mmap pages from the working set?
#[cfg(windows)]
fn main() {
    use std::mem::MaybeUninit;
    let path = std::env::args().nth(1).expect("usage: unlocktest <big-file>");
    let f = std::fs::File::open(&path).unwrap();
    let len = f.metadata().unwrap().len().min(2 * 1024 * 1024 * 1024) as usize;
    let map = unsafe {
        memmap2::MmapOptions::new().len(len).map_copy(&f).unwrap()
    };
    let ws = |tag: &str| {
        unsafe {
            use windows_sys::Win32::System::ProcessStatus::*;
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let mut pmc: PROCESS_MEMORY_COUNTERS_EX = MaybeUninit::zeroed().assume_init();
            pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
            let ok = K32GetProcessMemoryInfo(
                GetCurrentProcess(),
                &mut pmc as *mut _ as *mut _,
                pmc.cb,
            );
            if ok != 0 {
                println!(
                    "{tag}: working-set {:.2}GB private {:.2}GB",
                    pmc.WorkingSetSize as f64 / 1e9,
                    pmc.PrivateUsage as f64 / 1e9
                );
            } else {
                println!("{tag}: query failed");
            }
        }
    };
    ws("before-touch");
    let mut acc = 0u64;
    let mut off = 0usize;
    while off + 4096 <= len {
        acc += map[off] as u64;
        off += 4096;
    }
    println!("touched checksum {acc}");
    ws("after-touch");
    // wait for the trimmer the way the decode loop would
    std::thread::sleep(std::time::Duration::from_millis(500));
    unsafe {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        let r = VirtualUnlock(map.as_ptr() as *const std::ffi::c_void as *mut _, len);
        let err = std::io::Error::last_os_error();
        println!("VirtualUnlock -> {r} err {}", err);
    }
    ws("after-unlock");
    let mut acc2 = 0u64;
    let mut off = 0usize;
    while off + 4096 <= len {
        acc2 += map[off] as u64;
        off += 4096;
    }
    println!("re-touched checksum {acc2}");
    ws("after-retouch");
}
#[cfg(not(windows))]
fn main() {}
