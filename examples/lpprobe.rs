// Large-pages enablement chain diagnostics.
#[cfg(windows)]
fn main() {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, LUID};
    use windows_sys::Win32::Security::{
        AdjustTokenPrivileges, LookupPrivilegeValueW, SE_PRIVILEGE_ENABLED, TOKEN_ADJUST_PRIVILEGES,
        TOKEN_PRIVILEGES, TOKEN_QUERY,
    };
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    unsafe {
        let mut token: HANDLE = std::ptr::null_mut();
        let ok = OpenProcessToken(
            GetCurrentProcess(),
            TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
            &mut token,
        );
        println!("OpenProcessToken: ok={} err={}", ok, GetLastError());

        let mut luid = LUID { LowPart: 0, HighPart: 0 };
        let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
        let ok2 = LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut luid);
        println!("LookupPrivilegeValue: ok={} err={} luid={:x}/{:x}", ok2, GetLastError(), luid.HighPart, luid.LowPart);

        let mut tp = TOKEN_PRIVILEGES {
            PrivilegeCount: 1,
            Privileges: [windows_sys::Win32::Security::LUID_AND_ATTRIBUTES {
                Luid: luid,
                Attributes: SE_PRIVILEGE_ENABLED,
            }],
        };
        let ret = AdjustTokenPrivileges(token, 0, &mut tp, 0, std::ptr::null_mut(), std::ptr::null_mut());
        println!("AdjustTokenPrivileges: ret={} err={}", ret, GetLastError());
        CloseHandle(token);

        let gb = 2usize;
        let p = VirtualAlloc(
            std::ptr::null(),
            gb << 30,
            MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
            PAGE_READWRITE,
        );
        println!("VirtualAlloc large {}GB: {} err={}", gb, if p.is_null() { "FAIL" } else { "OK" }, GetLastError());
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows-only probe");
}
