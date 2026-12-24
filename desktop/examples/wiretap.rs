//! Feedback loop: drive chat::stream_completion against a live serve instance
//! exactly the way the GUI does, print what comes back. Usage:
//!   cargo run --example wiretap --manifest-path desktop/Cargo.toml -- <port>
#[path = "../src/chat.rs"]
mod chat;
#[path = "../src/markdown.rs"]
mod markdown;
#[path = "../src/theme.rs"]
mod theme;

fn main() {
    let port: u16 = std::env::args().nth(1).expect("port").parse().unwrap();
    let prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n";
    let stop = vec!["<|im_end|>".to_string()];
    let abort = std::sync::Mutex::new(None);
    let mut ntok = 0;
    let mut out = String::new();
    let mut on_token = |t: &str| {
        ntok += 1;
        out.push_str(t);
    };
    let mut on_reasoning = |_r: &str| {};
    println!("sending request...");
    let res = chat::stream_completion(port, prompt, &stop, 40, &abort, &mut on_token, &mut on_reasoning);
    println!("result: {:?}", res);
    println!("tokens: {} text: {:?}", ntok, out);
}
