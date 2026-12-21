//! tensorhive-setup — the one-file installer. Two modes:
//!   no args          → the cpui wizard
//!   --grant-priv     → elevated child: grant SeLockMemoryPrivilege, exit
//!
//! Build (in order):
//!   cargo build --release                 (engine, repo root)
//!   cd desktop && cargo build --release   (GUI)
//!   cd installer && cargo build --release (this file)

mod app;
#[cfg(windows)]
mod browse;
#[cfg(windows)]
mod elevate;
#[cfg(not(windows))]
mod browse {
    pub fn pick_folder(_: &str) -> Option<String> {
        None
    }
}
#[cfg(not(windows))]
mod elevate {
    pub fn is_elevated() -> bool {
        true
    }
    pub fn grant_lock_memory_privilege() -> Result<(), String> {
        Err("windows only".into())
    }
    pub fn grant_via_elevation() -> Result<(), String> {
        Err("windows only".into())
    }
}
mod install;
#[allow(dead_code)]
#[path = "../../desktop/src/theme.rs"]
mod theme;
#[allow(dead_code)]
#[path = "../../desktop/src/widgets.rs"]
mod widgets;

fn main() -> Result<(), cpui::Error> {
    #[cfg(windows)]
    if std::env::args().any(|a| a == "--grant-priv") {
        std::process::exit(elevate::headless_grant());
    }
    // Headless install for scripted smoke tests:
    //   tensorhive-setup --install-to <dir> [--grant] [--no-shortcuts] [--no-path] [--tools]
    if let Some(pos) = std::env::args().position(|a| a == "--install-to") {
        let dir = std::env::args().nth(pos + 1).expect("--install-to <dir>");
        let has = |f: &str| std::env::args().any(|a| a == f);
        let opts = install::Options {
            dir: dir.into(),
            grant_large_pages: has("--grant"),
            shortcuts: !has("--no-shortcuts"),
            add_to_path: !has("--no-path"),
            fetch_tools: has("--tools"),
        };
        let summary = install::run(&opts, &mut |l| match l {
            install::Log::Step(s) => eprintln!("▸ {s}"),
            install::Log::Ok(s) => eprintln!("  ✓ {s}"),
            install::Log::Warn(s) => eprintln!("  ! {s}"),
            install::Log::Err(s) => eprintln!("  ✗ {s}"),
        });
        std::process::exit(if summary.errors.is_empty() { 0 } else { 1 });
    }
    cpui::run(
        cpui::Options::new("tensorhive-setup")
            .size(640, 560)
            .min_size(560, 480)
            .themes(theme::light(), theme::dark()),
        app::Installer::new(),
    )
}
