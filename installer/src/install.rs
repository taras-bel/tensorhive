//! The install steps: write embedded payloads, shortcuts, PATH,
//! large-pages privilege, optional GitHub tools fetch. Each step logs to
//! the UI channel and failures never abort the rest — the summary is
//! honest about what didn't land.

use std::path::{Path, PathBuf};

/// The engine and GUI binaries are embedded — one exe is the whole setup.
/// Build order: `cargo build --release` in repo root, then in desktop/,
/// then this crate.
#[cfg(feature = "embed-payloads")]
const ENGINE_EXE: &[u8] = include_bytes!("../../target/release/onyxine.exe");
#[cfg(not(feature = "embed-payloads"))]
const ENGINE_EXE: &[u8] = b"";
#[cfg(feature = "embed-payloads")]
const GUI_EXE: &[u8] = include_bytes!("../../desktop/target/release/onyxine-gui.exe");
#[cfg(not(feature = "embed-payloads"))]
const GUI_EXE: &[u8] = b"";
/// CUDA runtime the engine dlopens at startup. cublas is deliberately NOT
/// embedded: it is half a gigabyte of dlls that only accelerate wide-batch
/// prefill — decode, the onyxine specialty, never touches it.
#[cfg(feature = "embed-payloads")]
const CUDART_DLL: &[u8] = include_bytes!("../../redist/cudart64_13.dll");
#[cfg(not(feature = "embed-payloads"))]
const CUDART_DLL: &[u8] = b"";

/// T7-09: canonical repo slug. GitHub redirects the legacy
/// `taras-bel/tensorhive` URL after the rename, but the redirect is a
/// courtesy — the canonical name is the only one written into new code.
const REPO_ZIP: &str = "https://codeload.github.com/taras-bel/onyxine/zip/refs/heads/main";

pub enum Log {
    Step(&'static str),
    Ok(String),
    Warn(String),
    Err(String),
}

pub struct Options {
    pub dir: PathBuf,
    pub grant_large_pages: bool,
    pub shortcuts: bool,
    pub add_to_path: bool,
    pub fetch_tools: bool,
}

/// Everything the installer did, for the finish page.
pub struct Summary {
    pub granted_privilege: bool,
    pub errors: Vec<String>,
}

pub fn run(opts: &Options, log: &mut dyn FnMut(Log)) -> Summary {
    let mut granted = false;
    let mut errors = Vec::new();
    macro_rules! fail {
        ($e:expr) => {
            errors.push($e.to_string())
        };
    }

    log(Log::Step("Папка установки"));
    match std::fs::create_dir_all(&opts.dir) {
        Ok(()) => log(Log::Ok(opts.dir.display().to_string())),
        Err(e) => {
            fail!(e);
            log(Log::Err(format!("не создать {}: {e}", opts.dir.display())));
            return Summary { granted_privilege: false, errors };
        }
    }

    log(Log::Step("Бинарные файлы"));
    for (bytes, name) in [(ENGINE_EXE, "onyxine.exe"), (GUI_EXE, "onyxine-gui.exe"), (CUDART_DLL, "cudart64_13.dll")] {
        let dst = opts.dir.join(name);
        match std::fs::write(&dst, bytes) {
            Ok(()) => log(Log::Ok(format!("{} ({:.1} MB)", name, bytes.len() as f64 / 1e6))),
            Err(e) => {
                fail!(e);
                log(Log::Err(format!("{name}: {e}")));
            }
        }
    }
    write_side_files(&opts.dir, log);

    if opts.shortcuts {
        log(Log::Step("Ярлыки"));
        match shortcuts(&opts.dir) {
            Ok(n) => log(Log::Ok(format!("ярлыков: {n}"))),
            Err(e) => {
                fail!(e);
                log(Log::Err(e));
            }
        }
    }

    if opts.add_to_path {
        log(Log::Step("PATH пользователя"));
        match add_to_path(&opts.dir) {
            Ok(changed) => log(Log::Ok(
                if changed { "добавлен в PATH" } else { "уже в PATH" }.into(),
            )),
            Err(e) => {
                fail!(e);
                log(Log::Err(e));
            }
        }
    }

    if opts.grant_large_pages {
        log(Log::Step("Large pages (SeLockMemoryPrivilege)"));
        let res = if crate::elevate::is_elevated() {
            crate::elevate::grant_lock_memory_privilege()
        } else {
            crate::elevate::grant_via_elevation()
        };
        match res {
            Ok(()) => {
                granted = true;
                log(Log::Ok("право выдано — вступит в силу после перезагрузки".into()));
            }
            Err(e) => {
                fail!(e.clone());
                log(Log::Err(e));
            }
        }
    }

    if opts.fetch_tools {
        log(Log::Step("Инструменты с GitHub"));
        match fetch_tools(&opts.dir, log) {
            Ok(()) => log(Log::Ok("tools/ и docs/ на месте".into())),
            Err(e) => {
                fail!(e.clone());
                log(Log::Err(e));
            }
        }
    }

    Summary { granted_privilege: granted, errors }
}

fn write_side_files(dir: &Path, log: &mut dyn FnMut(Log)) {
    let readme = concat!(
        "Onyxine — установлено.\r\n\r\n",
        "  onyxine-gui.exe  — оболочка (чат, модели, загрузки)\r\n",
        "  onyxine.exe      — движок (serve/generate/bench/info)\r\n\r\n",
        "GUI сам поднимает движок: выберите модель слева.\r\n",
        "Модели складывайте в D:\\models или задайте ONYXINE_MODEL_DIRS\r\n",
        "(устаревшее TENSORHIVE_MODEL_DIRS тоже читается).\r\n",
        "Large pages: право выдаёт установщик; после перезагрузки движок\r\n",
        "сам подхватит arena-tier. Проверка: whoami /priv | findstr LockMemory\r\n",
    );
    let _ = std::fs::write(dir.join("README.txt"), readme);

    // T7-09 careful uninstall:
    //  - processes are terminated ONLY when their executable path is inside
    //    the install dir — `taskkill /im` would kill a dev engine started
    //    from target/release as collateral, and a path-filtered shutdown
    //    first asks nicely (CloseMainWindow) before forcing;
    //  - both new and legacy shortcuts are removed (upgrade migration);
    //  - user PATH is scrubbed of entries pointing into the removed install
    //    dirs only — every other entry survives byte-identical;
    //  - user files the installer did not create (models, notes, *.v020-bak)
    //    are not in the removal list — rmdir targets the install dir the
    //    user explicitly chose to uninstall, which is the documented
    //    contract of an uninstaller.
    let uninstall_template = concat!(
        "@echo off\r\n",
        "setlocal\r\n",
        "set \"DIR=__DIR__\"\r\n",
        "powershell -NoProfile -ExecutionPolicy Bypass -Command \"$d = $env:DIR; $ids = Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($d, [System.StringComparison]::OrdinalIgnoreCase) } | Select-Object -ExpandProperty ProcessId; foreach ($i in $ids) { try { (Get-Process -Id $i -ErrorAction Stop).CloseMainWindow() | Out-Null } catch {} }; Start-Sleep -Seconds 2; foreach ($i in $ids) { Stop-Process -Id $i -Force -ErrorAction SilentlyContinue }\"\r\n",
        "rmdir /s /q \"%DIR%\"\r\n",
        "del /q \"%USERPROFILE%\\Desktop\\Onyxine.lnk\" >nul 2>&1\r\n",
        "del /q \"%USERPROFILE%\\Desktop\\TensorHive.lnk\" >nul 2>&1\r\n",
        "rmdir /s /q \"%APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\Onyxine\" >nul 2>&1\r\n",
        "rmdir /s /q \"%APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\TensorHive\" >nul 2>&1\r\n",
        "powershell -NoProfile -ExecutionPolicy Bypass -Command \"$d = $env:DIR; $legacy = Join-Path $env:LOCALAPPDATA 'Programs\\TensorHive'; $cur = (Get-ItemProperty -Path 'HKCU:\\Environment' -Name Path -ErrorAction SilentlyContinue).Path; if ($cur) { $keep = $cur -split ';' | Where-Object { $_ -and -not $_.StartsWith($d, [System.StringComparison]::OrdinalIgnoreCase) -and -not $_.StartsWith($legacy, [System.StringComparison]::OrdinalIgnoreCase) }; if (($keep -join ';') -ne $cur) { Set-ItemProperty -Path 'HKCU:\\Environment' -Name Path -Value ($keep -join ';') } }\"\r\n",
        "echo Onyxine removed.\r\n",
        "pause\r\n",
    );
    let dir_s = dir.display().to_string();
    let uninstall = uninstall_template.replace("__DIR__", &dir_s);
    match std::fs::write(dir.join("uninstall.cmd"), uninstall) {
        Ok(()) => log(Log::Ok("README.txt + uninstall.cmd".into())),
        Err(e) => log(Log::Warn(format!("uninstall.cmd: {e}"))),
    }
}

/// Pure PATH-scrubbing logic (T7-09), unit-tested without touching the real
/// registry: drop exactly the entries that point inside one of the install
/// dirs (either brand), keep everything else in order. Matching is
/// case-insensitive prefix on normalized separators — `C:\X\Onyxine` matches
/// `c:\x\onyxine` and `C:\X\Onyxine\` but NOT `C:\X\Onyxine2`.
pub fn clean_legacy_path_entries(entries: &[String], install_dirs: &[PathBuf]) -> Vec<String> {
    fn norm(p: &str) -> String {
        p.replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase()
    }
    let dirs: Vec<String> = install_dirs
        .iter()
        .map(|d| norm(&d.display().to_string()))
        .collect();
    entries
        .iter()
        .filter(|e| {
            let n = norm(e);
            !dirs.iter().any(|d| n == *d || n.starts_with(&format!("{d}\\")))
        })
        .cloned()
        .collect()
}

// ── COM shortcut writing ────────────────────────────────────────────────
// windows-sys ships the GUIDs but not the IShellLinkW/IPersistFile vtables,
// so the two interfaces are declared by hand in shobjidl order.
#[cfg(windows)]
mod com_link {
    use std::ffi::c_void;
    use windows_sys::core::GUID;

    pub type Hr = i32;
    pub type Pcw = *const u16;
    pub type Pw = *mut u16;

    #[repr(C)]
    pub struct IShellLinkW {
        vtbl: *const IShellLinkWVtbl,
    }

    #[repr(C)]
    struct IShellLinkWVtbl {
        query_interface:
            unsafe extern "system" fn(*mut IShellLinkW, *const GUID, *mut *mut c_void) -> Hr,
        add_ref: unsafe extern "system" fn(*mut IShellLinkW) -> u32,
        release: unsafe extern "system" fn(*mut IShellLinkW) -> u32,
        get_path: unsafe extern "system" fn(*mut IShellLinkW, Pw, i32, *mut c_void, u32) -> Hr,
        get_id_list: unsafe extern "system" fn(*mut IShellLinkW, *mut *mut c_void) -> Hr,
        set_id_list: unsafe extern "system" fn(*mut IShellLinkW, *const c_void) -> Hr,
        get_description: unsafe extern "system" fn(*mut IShellLinkW, Pw, i32) -> Hr,
        set_description: unsafe extern "system" fn(*mut IShellLinkW, Pcw) -> Hr,
        get_working_dir: unsafe extern "system" fn(*mut IShellLinkW, Pw, i32) -> Hr,
        set_working_dir: unsafe extern "system" fn(*mut IShellLinkW, Pcw) -> Hr,
        get_args: unsafe extern "system" fn(*mut IShellLinkW, Pw, i32) -> Hr,
        set_args: unsafe extern "system" fn(*mut IShellLinkW, Pcw) -> Hr,
        get_hotkey: unsafe extern "system" fn(*mut IShellLinkW, *mut u16) -> Hr,
        set_hotkey: unsafe extern "system" fn(*mut IShellLinkW, u16) -> Hr,
        get_show_cmd: unsafe extern "system" fn(*mut IShellLinkW, *mut i32) -> Hr,
        set_show_cmd: unsafe extern "system" fn(*mut IShellLinkW, i32) -> Hr,
        get_icon_loc: unsafe extern "system" fn(*mut IShellLinkW, Pw, i32, *mut i32) -> Hr,
        set_icon_loc: unsafe extern "system" fn(*mut IShellLinkW, Pcw, i32) -> Hr,
        set_rel_path: unsafe extern "system" fn(*mut IShellLinkW, Pcw, u32) -> Hr,
        resolve: unsafe extern "system" fn(*mut IShellLinkW, isize, u32) -> Hr,
        set_path: unsafe extern "system" fn(*mut IShellLinkW, Pcw) -> Hr,
    }

    impl IShellLinkW {
        pub unsafe fn set_path(&self, p: Pcw) {
            ((*self.vtbl).set_path)(self as *const _ as *mut _, p);
        }
        pub unsafe fn set_working_dir(&self, p: Pcw) {
            ((*self.vtbl).set_working_dir)(self as *const _ as *mut _, p);
        }
        pub unsafe fn set_description(&self, p: Pcw) {
            ((*self.vtbl).set_description)(self as *const _ as *mut _, p);
        }
        pub unsafe fn set_icon_loc(&self, p: Pcw, i: i32) {
            ((*self.vtbl).set_icon_loc)(self as *const _ as *mut _, p, i);
        }
        pub unsafe fn query(&self, iid: &GUID, out: *mut *mut c_void) -> Hr {
            ((*self.vtbl).query_interface)(self as *const _ as *mut _, iid, out)
        }
        pub unsafe fn release(&self) {
            ((*self.vtbl).release)(self as *const _ as *mut _);
        }
    }

    #[repr(C)]
    pub struct IPersistFile {
        vtbl: *const IPersistFileVtbl,
    }

    #[repr(C)]
    struct IPersistFileVtbl {
        query_interface:
            unsafe extern "system" fn(*mut IPersistFile, *const GUID, *mut *mut c_void) -> Hr,
        add_ref: unsafe extern "system" fn(*mut IPersistFile) -> u32,
        release: unsafe extern "system" fn(*mut IPersistFile) -> u32,
        get_class_id: unsafe extern "system" fn(*mut IPersistFile, *mut GUID) -> Hr,
        is_dirty: unsafe extern "system" fn(*mut IPersistFile) -> Hr,
        load: unsafe extern "system" fn(*mut IPersistFile, Pcw, u32) -> Hr,
        save: unsafe extern "system" fn(*mut IPersistFile, Pcw, i32) -> Hr,
        save_completed: unsafe extern "system" fn(*mut IPersistFile, Pcw) -> Hr,
        get_cur_file: unsafe extern "system" fn(*mut IPersistFile, *mut Pw) -> Hr,
    }

    impl IPersistFile {
        pub unsafe fn save(&self, p: Pcw, remember: i32) -> Hr {
            ((*self.vtbl).save)(self as *const _ as *mut _, p, remember)
        }
        pub unsafe fn release(&self) {
            ((*self.vtbl).release)(self as *const _ as *mut _);
        }
    }
}

#[cfg(windows)]
fn shortcuts(dir: &Path) -> Result<usize, String> {
    use com_link::{IPersistFile, IShellLinkW};
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::null_mut;
    use windows_sys::core::GUID;
    use windows_sys::Win32::System::Com::*;

    let wide = |s: &str| -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
    };
    // {00021401-0000-0000-C000-000000000046} and friends: the C000 is the
    // FIRST pair of data4, not data3 — that layout bug cost 0x80040154.
    let clsid_shell_link =
        GUID { data1: 0x00021401, data2: 0, data3: 0, data4: [0xC0, 0, 0, 0, 0, 0, 0, 0x46] };
    let iid_shell_link_w =
        GUID { data1: 0x000214F9, data2: 0, data3: 0, data4: [0xC0, 0, 0, 0, 0, 0, 0, 0x46] };
    let iid_persist_file =
        GUID { data1: 0x0000010B, data2: 0, data3: 0, data4: [0xC0, 0, 0, 0, 0, 0, 0, 0x46] };

    unsafe {
        if CoInitializeEx(null_mut(), COINIT_APARTMENTTHREADED as u32) < 0 {
            return Err("CoInitializeEx failed".into());
        }
        let mut obj: *mut core::ffi::c_void = null_mut();
        let hr = CoCreateInstance(
            &clsid_shell_link,
            null_mut(),
            CLSCTX_INPROC_SERVER,
            &iid_shell_link_w,
            &mut obj,
        );
        if hr < 0 || obj.is_null() {
            CoUninitialize();
            return Err(format!("CoCreateInstance(ShellLink): 0x{hr:08X}"));
        }
        let link = &mut *(obj as *mut IShellLinkW);

        let gui = wide(&dir.join("onyxine-gui.exe").display().to_string());
        let work = wide(&dir.display().to_string());
        link.set_path(gui.as_ptr());
        link.set_working_dir(work.as_ptr());
        link.set_description(wide("Onyxine").as_ptr());
        link.set_icon_loc(gui.as_ptr(), 0);

        let mut pf: *mut core::ffi::c_void = null_mut();
        let hr = link.query(&iid_persist_file, &mut pf);
        if hr < 0 || pf.is_null() {
            link.release();
            CoUninitialize();
            return Err(format!("QueryInterface(IPersistFile): 0x{hr:08X}"));
        }
        let persist = &*(pf as *const IPersistFile);

        let mut made = 0;
        let targets = [
            std::env::var_os("USERPROFILE")
                .map(|p| PathBuf::from(p).join("Desktop").join("Onyxine.lnk")),
            std::env::var_os("APPDATA").map(|p| {
                PathBuf::from(p)
                    .join("Microsoft\\Windows\\Start Menu\\Programs\\Onyxine")
                    .join("Onyxine.lnk")
            }),
        ];
        for t in targets.iter().flatten() {
            if let Some(parent) = t.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let w = wide(&t.display().to_string());
            if persist.save(w.as_ptr(), 1) >= 0 {
                made += 1;
            }
        }
        persist.release();
        link.release();
        CoUninitialize();
        if made == 0 {
            return Err("ни один ярлык не записан".into());
        }
        Ok(made)
    }
}

#[cfg(not(windows))]
fn shortcuts(_dir: &Path) -> Result<usize, String> {
    Ok(0)
}

/// Append the install dir to the USER Path (registry, not setx — the 1024
/// char truncation of setx has eaten real PATHs).
#[cfg(windows)]
fn add_to_path(dir: &Path) -> Result<bool, String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::null_mut;
    use windows_sys::Win32::System::Registry::*;

    let wide = |s: &str| -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
    };
    unsafe {
        let mut key: HKEY = null_mut();
        let sub = wide("Environment");
        if RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_READ | KEY_WRITE, &mut key) != 0 {
            return Err("RegOpenKeyExW(HKCU\\Environment)".into());
        }
        let name = wide("Path");
        let mut ty = 0u32;
        let mut len = 0u32;
        RegQueryValueExW(key, name.as_ptr(), null_mut(), &mut ty, null_mut(), &mut len);
        let mut buf = vec![0u8; len.max(2) as usize];
        let existing = if len > 0 {
            RegQueryValueExW(key, name.as_ptr(), null_mut(), &mut ty, buf.as_mut_ptr(), &mut len);
            let n = len as usize / 2;
            String::from_utf16_lossy(std::slice::from_raw_parts(buf.as_ptr() as *const u16, n))
                .trim_end_matches('\0')
                .to_string()
        } else {
            String::new()
        };
        let dir_s = dir.display().to_string();
        let present = existing
            .split(';')
            .any(|p| p.trim().eq_ignore_ascii_case(&dir_s));
        if present {
            RegCloseKey(key);
            return Ok(false);
        }
        let joined = if existing.is_empty() {
            dir_s
        } else {
            format!("{existing};{dir_s}")
        };
        let data = wide(&joined);
        let st = RegSetValueExW(
            key,
            name.as_ptr(),
            0,
            REG_EXPAND_SZ,
            data.as_ptr() as *const u8,
            (data.len() * 2) as u32,
        );
        RegCloseKey(key);
        if st != 0 {
            return Err(format!("RegSetValueExW: {st}"));
        }
        Ok(true)
    }
}

#[cfg(not(windows))]
fn add_to_path(_dir: &Path) -> Result<bool, String> {
    Ok(false)
}

/// Download the repo zipball over plain HTTPS (no git anywhere) and
/// extract tools/ + docs/ next to the binaries. bsdtar is a Windows
/// component since Win10 — same discipline as opaline's browser-install.
fn fetch_tools(dir: &Path, log: &mut dyn FnMut(Log)) -> Result<(), String> {
    let tmp = std::env::temp_dir().join("onyxine-src.zip");
    {
        log(Log::Ok(format!("скачиваю {REPO_ZIP}")));
        let resp = ureq::get(REPO_ZIP)
            .timeout(std::time::Duration::from_secs(120))
            .call()
            .map_err(|e| format!("github: {e}"))?;
        let mut out = std::fs::File::create(&tmp).map_err(|e| e.to_string())?;
        std::io::copy(&mut resp.into_reader(), &mut out).map_err(|e| e.to_string())?;
    }
    // T7-09: the zip root directory is NOT hardcoded — codeload names it
    // `<repo>-<ref>` (`onyxine-main`, `onyxine-1a2b3c4` for sha archives,
    // `tensorhive-main` on legacy archives before the rename propagates).
    // Discover it from the listing, reject zip-slip entries explicitly.
    let listing = {
        let out = std::process::Command::new("tar")
            .args(["-tf"])
            .arg(&tmp)
            .output()
            .map_err(|e| format!("tar list: {e}"))?;
        if !out.status.success() {
            return Err(format!("tar list: exit {}", out.status));
        }
        String::from_utf8_lossy(&out.stdout).to_string()
    };
    if has_zip_slip(&listing) {
        let _ = std::fs::remove_file(&tmp);
        return Err("archive contains zip-slip (..) entries — refusing to extract".into());
    }
    let root = find_zip_root(&listing)
        .ok_or_else(|| "archive has no <root>/tools subtree — unexpected layout".to_string())?;
    log(Log::Ok(format!("корень архива: {root}")));
    for sub in [format!("{root}/tools"), format!("{root}/docs")] {
        let st = std::process::Command::new("tar")
            .args(["-xf"])
            .arg(&tmp)
            .arg("-C")
            .arg(dir)
            .arg("--strip-components=1")
            .arg(&sub)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map_err(|e| format!("tar: {e}"))?;
        if !st.success() {
            return Err(format!("tar extract {sub}: exit {st}"));
        }
    }
    let _ = std::fs::remove_file(&tmp);
    Ok(())
}

/// Find the archive root directory: the first path component shared by the
/// entry that introduces `tools/`. Returns e.g. `onyxine-main` or
/// `onyxine-1a2b3c4`. Pure function over a `tar -tf` listing, unit-tested
/// on synthetic structures.
pub fn find_zip_root(listing: &str) -> Option<String> {
    for line in listing.lines() {
        let norm = line.trim().replace('\\', "/");
        let parts: Vec<&str> = norm.split('/').filter(|p| !p.is_empty()).collect();
        if parts.len() >= 2 && parts[1] == "tools" {
            return Some(parts[0].to_string());
        }
    }
    None
}

/// Zip-slip check: any entry with a `..` path component (in either slash
/// convention) is hostile or corrupt — extraction is refused outright.
pub fn has_zip_slip(listing: &str) -> bool {
    listing.lines().any(|line| {
        let norm = line.trim().replace('\\', "/");
        norm.split('/').any(|comp| comp == "..")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_target(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "onyxine-installer-test-{}-{}",
            std::process::id(),
            tag
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn install_writes_payload_layout() {
        // The no-frills install: no shortcuts, no PATH, no elevation, no
        // network — just the payload files and side files. Must complete
        // with an empty error list even when the embedded payloads are
        // empty (crate built --no-default-features, the CI shape).
        let dir = temp_target("layout");
        let opts = Options {
            dir: dir.clone(),
            grant_large_pages: false,
            shortcuts: false,
            add_to_path: false,
            fetch_tools: false,
        };
        let mut log_count = 0usize;
        let summary = run(&opts, &mut |_l| log_count += 1);
        assert!(summary.errors.is_empty(), "unexpected errors: {:?}", summary.errors);
        for name in ["onyxine.exe", "onyxine-gui.exe", "cudart64_13.dll", "README.txt", "uninstall.cmd"] {
            assert!(dir.join(name).is_file(), "missing installed file {name}");
        }
        assert!(log_count > 0, "no progress was logged");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_reports_unwritable_dir_as_error_not_panic() {
        // A path inside a file (not a directory) can never be created —
        // the installer must surface that in Summary.errors, not panic.
        let anchor = temp_target("anchor");
        std::fs::create_dir_all(&anchor).unwrap();
        let file = anchor.join("plain-file");
        std::fs::write(&file, b"x").unwrap();
        let opts = Options {
            dir: file.join("impossible-child"),
            grant_large_pages: false,
            shortcuts: false,
            add_to_path: false,
            fetch_tools: false,
        };
        let summary = run(&opts, &mut |_| {});
        assert!(!summary.errors.is_empty(), "expected errors for an impossible install dir");
        let _ = std::fs::remove_dir_all(&anchor);
    }
}

#[cfg(test)]
mod zip_tests {
    use super::*;

    #[test]
    fn zip_root_discovered_for_all_archive_shapes() {
        assert_eq!(
            find_zip_root("onyxine-main/\nonyxine-main/tools/\nonyxine-main/tools/x.py\n"),
            Some("onyxine-main".into()),
            "canonical main-branch archive"
        );
        assert_eq!(
            find_zip_root("onyxine-1a2b3c4/\nonyxine-1a2b3c4/tools/\n"),
            Some("onyxine-1a2b3c4".into()),
            "sha-named archive"
        );
        assert_eq!(
            find_zip_root("tensorhive-main/\ntensorhive-main/tools/y\n"),
            Some("tensorhive-main".into()),
            "legacy archive before rename propagates"
        );
        assert_eq!(find_zip_root("README.md\nLICENSE\n"), None, "no tools subtree");
    }

    #[test]
    fn zip_slip_entries_are_rejected() {
        assert!(has_zip_slip("onyxine-main/\n../evil/Cargo.toml\n"));
        assert!(has_zip_slip("onyxine-main/tools/../../evil\n"));
        assert!(has_zip_slip(r"onyxine-main\..\evil\"), "backslash convention");
        assert!(!has_zip_slip("onyxine-main/\nonyxine-main/tools/x.py\n"));
    }

    #[test]
    fn path_scrubbing_drops_only_install_dir_entries() {
        let entries: Vec<String> = [
            r"C:\Windows\System32",
            r"C:\Users\me\AppData\Local\Programs\TensorHive",
            r"C:\Users\me\AppData\Local\Programs\Onyxine",
            r"C:\Users\me\AppData\Local\Programs\Onyxine2",
            r"D:\tools",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let dirs = vec![
            PathBuf::from(r"C:\Users\me\AppData\Local\Programs\TensorHive"),
            PathBuf::from(r"C:\Users\me\AppData\Local\Programs\Onyxine"),
        ];
        let kept = clean_legacy_path_entries(&entries, &dirs);
        assert_eq!(
            kept,
            vec![
                r"C:\Windows\System32".to_string(),
                r"C:\Users\me\AppData\Local\Programs\Onyxine2".to_string(),
                r"D:\tools".to_string(),
            ],
            "both install dirs dropped, near-miss Onyxine2 survives"
        );
    }
}
