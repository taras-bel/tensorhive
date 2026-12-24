//! Probe the exact GUI machinery outside the UI: model scan + engine load.
#[path = "../src/chat.rs"]
mod chat;
#[path = "../src/markdown.rs"]
mod markdown;
#[path = "../src/theme.rs"]
mod theme;
#[path = "../src/engine.rs"]
mod engine;
#[path = "../../mobile/src-tauri/src/models.rs"]
mod models;

fn main() {
    println!("=== scan_local ===");
    let ms = models::scan_local();
    for m in &ms {
        println!("  {} | arch={} tmpl={} {:.1}GB{}", m.name, m.arch, m.template, m.size_bytes as f64 / 1e9,
            m.incomplete.as_deref().map(|s| format!(" INCOMPLETE {s}")).unwrap_or_default());
    }
    println!("qwen4 present: {}", ms.iter().any(|m| m.name.to_lowercase().contains("qwen4")));
}
