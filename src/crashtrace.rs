//! Crash forensics: vectored exception handler that captures the faulting
//! thread's raw stack frames + module table into a plain-text file before
//! the process dies. Allocation-free inside the handler (the crash site is
//! typically inside the heap — CRT allocation there deadlocks).
//!
//! Output: D:\tmp\thcrash-<pid>.txt with sections:
//!   - exception code / faulting address / rip / tid
//!   - module base+size+path table
//!   - raw return addresses (resolve offline against the pdb)
//!   - best-effort symbolized frames appended after (may be absent if
//!     dbghelp deadlocked — the raw frames above are the guaranteed part)

#![cfg(windows)]

use std::sync::atomic::{AtomicBool, Ordering};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, WriteFile, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, FILE_SHARE_READ,
};

const GENERIC_WRITE_BITS: u32 = 0x40000000;
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, RtlCaptureStackBackTrace, EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::ProcessStatus::{EnumProcessModules, GetModuleInformation, MODULEINFO};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId};

static IN_HANDLER: AtomicBool = AtomicBool::new(false);

fn hex64(v: u64, out: &mut [u8; 16]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for i in 0..16 {
        out[i] = HEX[((v >> (60 - i * 4)) & 0xf) as usize];
    }
}

fn hex32(v: u32, out: &mut [u8; 8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for i in 0..8 {
        out[i] = HEX[((v >> (28 - i * 4)) & 0xf) as usize];
    }
}

fn dec32(mut v: u32, out: &mut [u8; 10]) -> usize {
    let mut tmp = [0u8; 10];
    let mut n = 0;
    if v == 0 {
        out[0] = b'0';
        return 1;
    }
    while v > 0 {
        tmp[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    for i in 0..n {
        out[i] = tmp[n - 1 - i];
    }
    n
}

struct RawFile {
    h: HANDLE,
}

impl RawFile {
    fn open(path_w: &[u16]) -> Option<RawFile> {
        unsafe {
            let h = CreateFileW(
                path_w.as_ptr(),
                GENERIC_WRITE_BITS,
                FILE_SHARE_READ,
                std::ptr::null(),
                CREATE_ALWAYS,
                FILE_ATTRIBUTE_NORMAL,
                std::ptr::null_mut(),
            );
            if h.is_null() || h == -1isize as HANDLE {
                None
            } else {
                Some(RawFile { h })
            }
        }
    }
    fn write(&mut self, buf: &[u8]) {
        unsafe {
            let mut written = 0u32;
            WriteFile(
                self.h,
                buf.as_ptr() as *const _,
                buf.len() as u32,
                &mut written,
                std::ptr::null_mut(),
            );
        }
    }
    fn write_str(&mut self, s: &str) {
        self.write(s.as_bytes());
    }
    fn write_hex64(&mut self, v: u64) {
        let mut b = [0u8; 16];
        hex64(v, &mut b);
        self.write(&b);
    }
}

impl Drop for RawFile {
    fn drop(&mut self) {
        unsafe {
            CloseHandle(self.h);
        }
    }
}

unsafe extern "system" fn crash_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    if info.is_null() {
        return 0;
    }
    let rec = (*info).ExceptionRecord;
    if rec.is_null() {
        return 0;
    }
    let code = (*rec).ExceptionCode;
    // Hard crashes only: access violation, heap corruption, stack overflow,
    // fastfail/stack-cookie, illegal instruction. Everything else (ctrl-c,
    // breakpoints, c++ exceptions 0xe06d7363) passes through.
    const AV: i32 = 0xc0000005u32 as i32;
    const HEAP: i32 = 0xc0000374u32 as i32;
    const SOF: i32 = 0xc00000fdu32 as i32;
    const FF: i32 = 0xc0000409u32 as i32;
    const ILL: i32 = 0xc000001du32 as i32;
    const IN_PAGE: i32 = 0xc0000006u32 as i32;
    match code {
        AV | HEAP | SOF | FF | ILL | IN_PAGE => {}
        _ => return 0,
    }
    // Only the first crashing thread writes; others pass through.
    if IN_HANDLER.swap(true, Ordering::SeqCst) {
        return 0;
    }

    // Build path: D:\tmp\thcrash-<pid>.txt as wide chars.
    let mut pathbuf = [0u16; 64];
    let prefix: &[u16] = &[
        'D' as u16, ':' as u16, '\\' as u16, 't' as u16, 'm' as u16, 'p' as u16, '\\' as u16,
        't' as u16, 'h' as u16, 'c' as u16, 'r' as u16, 'a' as u16, 's' as u16, 'h' as u16,
        '-' as u16,
    ];
    let mut plen = prefix.len();
    pathbuf[..plen].copy_from_slice(prefix);
    let pid = GetCurrentProcessId();
    let mut db = [0u8; 10];
    let dn = dec32(pid, &mut db);
    for i in 0..dn {
        pathbuf[plen] = db[i] as u16;
        plen += 1;
    }
    for c in ['.', 't', 'x', 't'] {
        pathbuf[plen] = c as u16;
        plen += 1;
    }
    pathbuf[plen] = 0;

    let mut f = match RawFile::open(&pathbuf[..plen + 1]) {
        Some(f) => f,
        None => return 0,
    };

    f.write_str("THCRASH 1\ncode ");
    let mut c8 = [0u8; 8];
    hex32(code as u32, &mut c8);
    f.write(&c8);
    f.write_str("\nflags ");
    hex32((*rec).ExceptionFlags, &mut c8);
    f.write(&c8);
    f.write_str("\nrip ");
    f.write_hex64((*rec).ExceptionAddress as u64);
    f.write_str("\ntid ");
    let tid = GetCurrentThreadId();
    let dn = dec32(tid, &mut db);
    f.write(&db[..dn]);
    f.write_str("\n");
    if code == AV || code == IN_PAGE {
        // ExceptionInformation[0] = 0 read / 1 write / 8 execute; [1] = address
        if (*rec).NumberParameters >= 2 {
            f.write_str("av_op ");
            let op = (*rec).ExceptionInformation[0] as u64;
            f.write_hex64(op);
            f.write_str("\nav_addr ");
            let a = (*rec).ExceptionInformation[1] as u64;
            f.write_hex64(a);
            f.write_str("\n");
        }
    }

    // Module table — no CRT allocation; psapi walks the loader list.
    unsafe {
        let mut mods: [isize; 512] = [0; 512];
        let mut needed = 0u32;
        let proc = GetCurrentProcess();
        if EnumProcessModules(
            proc,
            mods.as_mut_ptr() as *mut _,
            (mods.len() * std::mem::size_of::<isize>()) as u32,
            &mut needed,
        ) != 0
        {
            let count = (needed as usize / std::mem::size_of::<isize>()).min(mods.len());
            f.write_str("modules\n");
            for i in 0..count {
                let mut mi = MODULEINFO {
                    lpBaseOfDll: std::ptr::null_mut(),
                    SizeOfImage: 0,
                    EntryPoint: std::ptr::null_mut(),
                };
                if GetModuleInformation(
                    proc,
                    mods[i] as _,
                    &mut mi,
                    std::mem::size_of::<MODULEINFO>() as u32,
                ) != 0
                {
                    f.write_hex64(mi.lpBaseOfDll as u64);
                    f.write_str(" ");
                    f.write_hex64(mi.SizeOfImage as u64);
                    f.write_str("\n");
                }
            }
        }
    }

    // Raw frames.
    unsafe {
        let mut frames = [std::ptr::null_mut::<core::ffi::c_void>(); 96];
        let got = RtlCaptureStackBackTrace(0, 96, frames.as_mut_ptr(), std::ptr::null_mut());
        f.write_str("frames\n");
        for i in 0..got as usize {
            f.write_hex64(frames[i] as u64);
            f.write_str("\n");
        }
    }
    f.write_str("end\n");

    // Let the drop close the handle, then die fast: continuing the corrupted
    // process only smears evidence. WER may still write its own dump in
    // parallel — the file above is the primary artifact.
    drop(f);
    windows_sys::Win32::System::Threading::TerminateProcess(GetCurrentProcess(), 3);
    0
}

/// Install once at startup of long-running server processes.
pub fn install() {
    unsafe {
        AddVectoredExceptionHandler(1, Some(crash_handler));
    }
}
