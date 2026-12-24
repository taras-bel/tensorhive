//! Full non-UI reproduction of the app chain: engine::load -> wait ready -> chat.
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

use std::sync::Arc;

fn main() {
    let model = std::env::args().nth(1).unwrap_or_else(|| r"D:\models\Qwen3-30B-A3B-Q4_K_M.gguf".into());
    let arch = std::env::args().nth(2).unwrap_or_else(|| "chatml|qwen3moe".into());
    let events = Arc::new(|s: &engine::EngineStatus| {
        println!("[engine-event] state={} detail={:?}", s.state, s.detail);
    });
    let state = engine::EngineState::new(events);
    let bin = engine::engine_bin().expect("engine binary not found");
    println!("engine bin: {:?}", bin);
    println!("loading {} ...", model);
    if let Err(e) = engine::load(state.clone(), bin, model, arch.into()) {
        println!("LOAD SPAWN ERR: {e}");
        return;
    }
    // wait for ready / error
    let snap = state.current();
    let t0 = std::time::Instant::now();
    loop {
        std::thread::sleep(std::time::Duration::from_millis(800));
        let cur = state.current();
        if cur.state != snap.state || t0.elapsed().as_secs() % 10 == 0 {
            println!("[wait] state={} detail={:?} t={}s", cur.state, cur.detail, t0.elapsed().as_secs());
        }
        if cur.state == "ready" { println!("READY in {}s port={}", t0.elapsed().as_secs(), cur.port); break; }
        if cur.state == "error" { println!("ENGINE ERROR: {}", cur.detail); return; }
        if t0.elapsed().as_secs() > 600 { println!("TIMEOUT WAITING"); return; }
    }
    let port = state.current().port;
    let prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n";
    let stop = vec!["<|im_end|>".to_string()];
    let abort = std::sync::Mutex::new(None);
    let mut ntok = 0;
    let mut out = String::new();
    let mut on_token = |t: &str| { ntok += 1; out.push_str(t); };
    let mut on_reasoning = |_r: &str| {};
    println!("sending chat request...");
    let res = chat::stream_completion(port, prompt, &stop, 512, &abort, &mut on_token, &mut on_reasoning);
    println!("result: {:?}", res);
    println!("tokens: {} text: {:?}", ntok, out);
    state.kill_child();
}
