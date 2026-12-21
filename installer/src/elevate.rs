//! Windows privilege work, no PowerShell: grant the current user
//! SeLockMemoryPrivilege through LSA directly, and re-launch this binary
//! elevated (`runas`) when the grant needs an admin token we don't hold.
//!
//! The LSA dance mirrors tools/grant-large-pages.ps1 — same calls, native.

#![cfg(windows)]

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::ptr::null_mut;
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Security::*;
use windows_sys::Win32::Security::Authentication::Identity::*;
use windows_sys::Win32::System::SystemServices::{DOMAIN_ALIAS_RID_ADMINS, SECURITY_BUILTIN_DOMAIN_RID};
use windows_sys::Win32::System::Threading::*;
use windows_sys::Win32::UI::Shell::*;
use windows_sys::Win32::UI::WindowsAndMessaging::SW_HIDE;

fn wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
}

/// Is this process running with an elevated (admin) token?
pub fn is_elevated() -> bool {
    unsafe {
        let nt_authority = SID_IDENTIFIER_AUTHORITY { Value: [0, 0, 0, 0, 0, 5] };
        let mut admins: PSID = null_mut();
        if AllocateAndInitializeSid(
            &nt_authority,
            2,
            SECURITY_BUILTIN_DOMAIN_RID as u32,
            DOMAIN_ALIAS_RID_ADMINS as u32,
            0, 0, 0, 0, 0, 0,
            &mut admins,
        ) == 0
        {
            return false;
        }
        let mut member = 0i32;
        let ok = CheckTokenMembership(null_mut(), admins, &mut member) != 0 && member != 0;
        FreeSid(admins);
        ok
    }
}

/// Current user's SID as a raw PSID blob (caller frees the Vec, not the SID
/// contents — we copy the bytes out of the token buffer).
fn current_user_sid() -> Result<Vec<u8>, String> {
    unsafe {
        let mut token: HANDLE = null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
            return Err(format!("OpenProcessToken: {}", GetLastError()));
        }
        let mut len = 0u32;
        GetTokenInformation(token, TokenUser, null_mut(), 0, &mut len);
        if len == 0 {
            CloseHandle(token);
            return Err("GetTokenInformation size probe failed".into());
        }
        let mut buf = vec![0u8; len as usize];
        if GetTokenInformation(token, TokenUser, buf.as_mut_ptr() as _, len, &mut len) == 0 {
            CloseHandle(token);
            return Err(format!("GetTokenInformation: {}", GetLastError()));
        }
        CloseHandle(token);
        let user = &*(buf.as_ptr() as *const TOKEN_USER);
        let sid_len = GetLengthSid(user.User.Sid) as usize;
        let mut sid = vec![0u8; sid_len];
        std::ptr::copy_nonoverlapping(user.User.Sid as *const u8, sid.as_mut_ptr(), sid_len);
        Ok(sid)
    }
}

fn status_err(st: NTSTATUS, what: &str) -> String {
    unsafe { format!("{what}: NTSTATUS 0x{st:08X} (win32 {})", LsaNtStatusToWinError(st)) }
}

/// Grant SeLockMemoryPrivilege to the calling user. Requires elevation.
/// The right lands in the account record but only enters process tokens
/// at next logon — callers must tell the user to reboot or sign out.
pub fn grant_lock_memory_privilege() -> Result<(), String> {
    unsafe {
        let mut sid = current_user_sid()?;
        let mut attrs: LSA_OBJECT_ATTRIBUTES = std::mem::zeroed();
        let mut policy: LSA_HANDLE = 0;
        let st = LsaOpenPolicy(
            null_mut(),
            &mut attrs,
            (POLICY_LOOKUP_NAMES | POLICY_CREATE_ACCOUNT) as u32,
            &mut policy,
        );
        if st != 0 {
            return Err(status_err(st, "LsaOpenPolicy"));
        }

        let mut name = wide("SeLockMemoryPrivilege");
        let mut lus = LSA_UNICODE_STRING {
            Length: (name.len() * 2 - 2) as u16,
            MaximumLength: (name.len() * 2) as u16,
            Buffer: name.as_mut_ptr(),
        };
        let st = LsaAddAccountRights(policy, sid.as_mut_ptr() as *mut _, &mut lus, 1);
        LsaClose(policy);
        if st != 0 {
            return Err(status_err(st, "LsaAddAccountRights"));
        }
        Ok(())
    }
}

/// Re-launch this executable elevated to perform the grant, blocking until
/// the child exits. `runas` triggers the UAC consent prompt.
/// Returns Err when the user declines or the child fails.
pub fn grant_via_elevation() -> Result<(), String> {
    unsafe {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let exe_w = wide(&exe.display().to_string());
        let verb_w = wide("runas");
        let params_w = wide("--grant-priv");
        let mut sei: SHELLEXECUTEINFOW = std::mem::zeroed();
        sei.cbSize = std::mem::size_of::<SHELLEXECUTEINFOW>() as u32;
        sei.fMask = SEE_MASK_NOCLOSEPROCESS;
        sei.lpVerb = verb_w.as_ptr();
        sei.lpFile = exe_w.as_ptr();
        sei.lpParameters = params_w.as_ptr();
        sei.nShow = SW_HIDE;
        if ShellExecuteExW(&mut sei) == 0 {
            return Err(format!("ShellExecuteExW: {}", GetLastError()));
        }
        if sei.hProcess.is_null() {
            return Err("no child process handle".into());
        }
        WaitForSingleObject(sei.hProcess, INFINITE);
        let mut code = 0u32;
        GetExitCodeProcess(sei.hProcess, &mut code);
        CloseHandle(sei.hProcess);
        if code == 0 {
            Ok(())
        } else {
            Err(format!("elevated grant exited with code {code}"))
        }
    }
}

/// The `--grant-priv` headless path of this binary: grant, exit with code.
pub fn headless_grant() -> i32 {
    match grant_lock_memory_privilege() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("grant-priv: {e}");
            1
        }
    }
}
