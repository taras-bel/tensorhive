//! Multi-turn Russian reproduction against a live server: exercises the
//! real GUI client machinery (stream_completion + render_chat) the way
//! app.rs does, including error-text history poisoning.
#[path = "../src/chat.rs"]
mod chat;
#[path = "../src/markdown.rs"]
mod markdown;
#[path = "../src/theme.rs"]
mod theme;

fn main() {
    let port: u16 = std::env::args().nth(1).unwrap_or_else(|| "8495".into()).parse().unwrap();
    let mut messages: Vec<chat::Msg> = Vec::new();
    let turns = ["привет", "а давай поговорим по-русски, как тебя зовут?", "расскажи короткую сказку"];
    for (i, user_text) in turns.iter().enumerate() {
        messages.push(chat::Msg::user(user_text.to_string()));
        messages.push(chat::Msg::assistant(""));
        let (prompt, stop) = chat::render_chat("chatml", &messages[..messages.len() - 1]);
        let abort = std::sync::Mutex::new(None);
        let mut out = String::new();
        let mut ntok = 0usize;
        let mut on_token = |t: &str| { ntok += 1; out.push_str(t); };
        let mut on_r = |_r: &str| {};
        println!("--- turn {} sending (prompt {} bytes)", i + 1, prompt.len());
        let res = chat::stream_completion(port, &prompt, &stop, 512, &abort, &mut on_token, &mut on_r);
        match &res {
            Ok(()) => println!("turn {} ok: {} tokens, len {}", i + 1, ntok, out.len()),
            Err(e) => println!("turn {} ERROR: {}", i + 1, e),
        }
        println!("text: {}", out.chars().take(150).collect::<String>());
        // write the answer into history exactly like the app does
        if let Some(last) = messages.last_mut() {
            last.content = out;
        }
    }
}
