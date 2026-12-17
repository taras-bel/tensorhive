//! Validates the minimal GGUF arch parser against real model files when
//! present on this machine; skips silently elsewhere.

use std::path::Path;

// Re-use the parser through the library crate.
use tensorhive_mobile_lib::models::gguf_arch;

#[test]
fn parses_real_gguf_arch() {
    let candidates = [
        ("C:/Users/user/AppData/Local/Temp/llmtest/gemma3-1b-q4km.gguf", "gemma3"),
        ("C:/Users/user/AppData/Local/Temp/llmtest/llama32-1b-q4km.gguf", "llama"),
        ("C:/Users/user/AppData/Local/Temp/llmtest/qwen3-06-q8.gguf", "qwen3"),
    ];
    let mut checked = 0;
    for (path, want) in candidates {
        if !Path::new(path).is_file() {
            continue;
        }
        let got = gguf_arch(Path::new(path));
        assert_eq!(got.as_deref(), Some(want), "arch mismatch for {path}");
        checked += 1;
    }
    if checked == 0 {
        eprintln!("no local test models — parser test skipped");
    }
}
