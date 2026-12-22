//! Offline crash-frame resolver: reads D:\tmp\thcrash-*.txt (raw frames +
//! module table written by crashtrace.rs) and symbolizes frames that fall
//! inside the tensorhive module using dbghelp against the exe+pdb.
//!
//! usage: thsym <crash-file> [exe-path]


#[cfg(windows)]
fn main() {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        SymCleanup, SymFromAddr, SymInitialize, SymSetOptions, SYMOPT_DEFERRED_LOADS,
        SYMOPT_UNDNAME, SYMBOL_INFO,
    };

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: thsym <crash-file> [exe-path]");
        std::process::exit(2);
    }
    let crash = std::fs::read_to_string(&args[1]).expect("read crash file");
    let exe = args.get(2).cloned().unwrap_or_else(|| {
        r"D:\kali_blackarch_tools\implemented\rust\tensorhive\target\release\tensorhive.exe".into()
    });

    let mut modules: Vec<(u64, u64)> = Vec::new();
    let mut frames: Vec<u64> = Vec::new();
    let mut section = "";
    for line in crash.lines() {
        if line == "modules" || line == "frames" || line == "end" {
            section = match line {
                "modules" => "m",
                "frames" => "f",
                _ => "x",
            };
            continue;
        }
        match section {
            "m" => {
                let mut it = line.split_whitespace();
                if let (Some(b), Some(s)) = (it.next(), it.next()) {
                    modules.push((
                        u64::from_str_radix(b, 16).unwrap_or(0),
                        u64::from_str_radix(s, 16).unwrap_or(0),
                    ));
                }
            }
            "f" => {
                if let Ok(a) = u64::from_str_radix(line.trim(), 16) {
                    frames.push(a);
                }
            }
            _ => {
                if !line.starts_with("THCRASH") {
                    println!("{line}");
                }
            }
        }
    }
    if modules.is_empty() {
        eprintln!("no module table");
        std::process::exit(1);
    }
    let exe_base = modules[0].0;
    println!("exe base {exe_base:#x} — {} modules, {} frames", modules.len(), frames.len());

    unsafe {
        let proc = windows_sys::Win32::System::Threading::GetCurrentProcess();
        SymSetOptions(SYMOPT_DEFERRED_LOADS | SYMOPT_UNDNAME);
        // Point dbghelp at the exe so it picks up tensorhive.pdb beside it.
        let dir = std::path::Path::new(&exe).parent().unwrap().to_string_lossy().to_string();
        let dir_c = std::ffi::CString::new(dir.as_str()).unwrap();
        let exe_c = std::ffi::CString::new(exe.as_str()).unwrap();
        if SymInitialize(proc, dir_c.as_ptr() as *const u8, 0) == 0 {
            eprintln!("SymInitialize failed");
            std::process::exit(1);
        }
        // Load the module at the SAME base it had in the crashed process so
        // absolute addresses resolve directly.
        let loaded = windows_sys::Win32::System::Diagnostics::Debug::SymLoadModuleEx(
            proc,
            std::ptr::null_mut(),
            exe_c.as_ptr() as *const u8,
            std::ptr::null(),
            exe_base,
            (modules[0].1 & 0xffffffff) as u32,
            std::ptr::null_mut(),
            0,
        );
        if loaded == 0 {
            eprintln!("SymLoadModuleEx failed (err {})", windows_sys::Win32::Foundation::GetLastError());
        }
        let mut buf = vec![0u8; 512];
        for f in frames {
            let mi = modules.iter().find(|(b, s)| f >= *b && f < b + s);
            let mut out = String::new();
            if let Some((b, _)) = mi {
                out.push_str(&format!("mod+{:#x} ", f - b));
            } else {
                out.push_str("mod? ");
            }
            let mut disp = 0u64;
            let si = buf.as_mut_ptr() as *mut SYMBOL_INFO;
            (*si).SizeOfStruct = std::mem::size_of::<SYMBOL_INFO>() as u32;
            (*si).MaxNameLen = 200;
            if SymFromAddr(proc, f, &mut disp, si) != 0 {
                let name = std::ffi::CStr::from_ptr((*si).Name.as_ptr() as *const i8)
                    .to_string_lossy();
                out.push_str(&format!("{name}+{disp:#x}"));
            } else {
                let e = windows_sys::Win32::Foundation::GetLastError();
                out.push_str(&format!("(symerr {e})"));
            }
            println!("{f:#018x} {out}");
        }
        SymCleanup(proc);
    }

}

#[cfg(not(windows))]
fn main() {
    eprintln!("windows only");
}
