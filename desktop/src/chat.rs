//! Chat templates per architecture and the streaming completion client.
//! Legacy architectures render client-side into raw completions; Muse uses
//! the structured chat endpoint because its control tokens are not raw text.

use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct Msg {
    pub role: String, // "user" | "assistant" | "system"
    pub content: String,
    /// Reasoning/thinking channel — kept out of the rendered prompt and
    /// shown collapsed in the UI. `default` keeps old convos loading.
    #[serde(default)]
    pub reasoning: String,
}

impl Msg {
    pub fn user(s: impl Into<String>) -> Self {
        Msg { role: "user".into(), content: s.into(), reasoning: String::new() }
    }
    pub fn assistant(s: impl Into<String>) -> Self {
        Msg { role: "assistant".into(), content: s.into(), reasoning: String::new() }
    }
}

/// Render the transcript into the engine's plain prompt. `template` is the
/// family detected by `models::template_hint`: chatml | llama3 | gemma |
/// mistral | plain.
pub fn render_chat(template: &str, messages: &[Msg]) -> (String, Vec<String>) {
    let sys: String = messages
        .iter()
        .filter(|m| m.role == "system")
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let turns: Vec<&Msg> = messages.iter().filter(|m| m.role != "system").collect();

    match template {
        "chatml" => {
            let mut s = if sys.is_empty() {
                String::new()
            } else {
                format!("<|im_start|>system\n{sys}<|im_end|>\n")
            };
            for m in &turns {
                s += &format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content);
            }
            s += "<|im_start|>assistant\n";
            (s, vec!["<|im_end|>".into()])
        }
        "llama3" => {
            let mut s = String::new();
            if !sys.is_empty() {
                s += &format!("<|start_header_id|>system<|end_header_id|>\n\n{sys}<|eot_id|>");
            }
            for m in &turns {
                s += &format!(
                    "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
                    m.role, m.content
                );
            }
            s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            (s, vec!["<|eot_id|>".into()])
        }
        "gemma" => {
            // gemma has no system role — fold it into the first user turn.
            let mut s = String::new();
            let mut sys_pending = sys.as_str();
            for m in &turns {
                let role = if m.role == "assistant" { "model" } else { "user" };
                let content = if role == "user" && !sys_pending.is_empty() {
                    let c = format!("{sys_pending}\n\n{}", m.content);
                    sys_pending = "";
                    c
                } else {
                    m.content.clone()
                };
                s += &format!("<start_of_turn>{role}\n{content}<end_of_turn>\n");
            }
            s += "<start_of_turn>model\n";
            (s, vec!["<end_of_turn>".into()])
        }
        "mistral" => {
            let mut s = String::new();
            let mut prefix = sys;
            for m in &turns {
                if m.role == "user" {
                    s += &format!("[INST] {prefix}{} [/INST]", m.content);
                    prefix.clear();
                } else {
                    s += &format!(" {} </s>", m.content);
                }
            }
            (s, vec![])
        }
        _ => {
            let mut s = if sys.is_empty() { String::new() } else { format!("{sys}\n") };
            for m in &turns {
                s += &format!(
                    "{}: {}\n",
                    if m.role == "user" { "User" } else { "Assistant" },
                    m.content
                );
            }
            s += "Assistant: ";
            (s, vec![])
        }
    }
}

/// Stream a completion from the engine's OpenAI-compatible endpoint.
/// Plain HTTP on localhost — no TLS, no auth. axum streams SSE over
/// chunked encoding; the parser buffers bytes and extracts `data:` frames
/// as they arrive. `abort` is a cloned TcpStream — shutting it down from
/// the UI thread unblocks this read immediately.
///
/// `abort` receives a clone of the socket once connected — shutting it down
/// from the UI thread unblocks this read immediately.
///
/// Returns Err on transport failure; token fragments go through `on_token`.
pub fn stream_completion(
    port: u16,
    prompt: &str,
    stop: &[String],
    max_tokens: usize,
    abort: &std::sync::Mutex<Option<std::net::TcpStream>>,
    on_token: &mut dyn FnMut(&str),
    on_reasoning: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let body = serde_json::json!({
        "prompt": prompt,
        "stream": true,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.9,
        "stop": stop,
    })
    .to_string();
    stream_sse(port, "/v1/completions", &body, abort, on_token, on_reasoning)
}

/// Structured chat streaming. Muse control tokens cannot round-trip through a
/// raw completion prompt (raw text must stay literal), so the server renders
/// the architecture-native template itself for this endpoint.
pub fn stream_chat_completion(
    port: u16,
    messages: &[Msg],
    stop: &[String],
    max_tokens: usize,
    abort: &std::sync::Mutex<Option<std::net::TcpStream>>,
    on_token: &mut dyn FnMut(&str),
    on_reasoning: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let msgs: Vec<serde_json::Value> = messages
        .iter()
        .map(|m| serde_json::json!({"role": m.role, "content": m.content}))
        .collect();
    let body = serde_json::json!({
        "messages": msgs,
        "stream": true,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.9,
        "stop": stop,
    })
    .to_string();
    stream_sse(port, "/v1/chat/completions", &body, abort, on_token, on_reasoning)
}

fn stream_sse(
    port: u16,
    path: &str,
    body: &str,
    abort: &std::sync::Mutex<Option<std::net::TcpStream>>,
    on_token: &mut dyn FnMut(&str),
    on_reasoning: &mut dyn FnMut(&str),
) -> Result<(), String> {
    use std::io::{BufRead, BufReader, Read, Write};

    let mut sock = std::net::TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("engine connect: {e}"))?;
    if let Ok(mut g) = abort.lock() {
        *g = sock.try_clone().ok();
    }
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        path,
        body.len(),
        body
    );
    sock.write_all(req.as_bytes()).map_err(|e| format!("engine write: {e}"))?;

    let mut reader = BufReader::new(sock);

    // Status line + headers. Only Content-Length vs chunked matters here.
    let mut chunked = false;
    let mut status_ok = false;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| format!("engine read: {e}"))?;
        if n == 0 {
            return Err("engine closed during headers".into());
        }
        let line = line.trim();
        if line.is_empty() {
            break;
        }
        if line.starts_with("HTTP/") {
            status_ok = line.contains(" 200");
        }
        if line.to_ascii_lowercase().contains("transfer-encoding:")
            && line.to_ascii_lowercase().contains("chunked")
        {
            chunked = true;
        }
    }
    if !status_ok {
        return Err("engine returned non-200".into());
    }

    // Body bytes → SSE frames. Chunked coding is unwrapped transparently.
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 8192];
    let mut remaining: Option<usize> = None;
    loop {
        if chunked {
            // Read next chunk size when the buffer is drained into frames.
            if remaining.is_none() {
                let mut line = String::new();
                if reader.read_line(&mut line).map_err(|e| format!("chunk size: {e}"))? == 0 {
                    break;
                }
                let size = usize::from_str_radix(line.trim(), 16).unwrap_or(0);
                if size == 0 {
                    // trailers until the blank line
                    let mut t = String::new();
                    loop {
                        t.clear();
                        if reader.read_line(&mut t).map_err(|e| format!("trailer: {e}"))? == 0
                            || t.trim().is_empty()
                        {
                            break;
                        }
                    }
                    break;
                }
                remaining = Some(size + 2); // payload + CRLF
            }
            let want = remaining.unwrap().min(tmp.len());
            let n = reader.read(&mut tmp[..want]).map_err(|e| format!("chunk: {e}"))?;
            if n == 0 {
                break;
            }
            let left = remaining.unwrap() - n;
            remaining = (left > 0).then_some(left);
            buf.extend_from_slice(&tmp[..n]);
        } else {
            let n = reader.read(&mut tmp).map_err(|e| format!("stream: {e}"))?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }

        // Extract complete SSE frames (delimited by a blank line).
        loop {
            let Some(idx) = find_seq(&buf, b"\n\n").or_else(|| find_seq(&buf, b"\r\n\r\n")) else {
                break;
            };
            let frame = buf.drain(..idx).collect::<Vec<u8>>();
            // drain the delimiter (2 or 4 bytes)
            let dlen = if buf.starts_with(b"\r\n") { 4 } else { 2 };
            let _ = buf.drain(..dlen.min(buf.len()));
            for line in String::from_utf8_lossy(&frame).lines() {
                let Some(data) = line.strip_prefix("data: ") else { continue };
                if data == "[DONE]" {
                    return Ok(());
                }
                if let Ok(j) = serde_json::from_str::<serde_json::Value>(data) {
                    let ch = j.get("choices").and_then(|c| c.get(0));
                    let delta = ch.and_then(|c| c.get("delta"));
                    let text = ch
                        .map(|c| {
                            c.get("text")
                                .or_else(|| delta.and_then(|d| d.get("content")))
                                .and_then(|t| t.as_str())
                                .unwrap_or("")
                        })
                        .unwrap_or("");
                    if !text.is_empty() {
                        on_token(text);
                    }
                    // Thinking channels travel beside content: llama.cpp
                    // uses reasoning_content, kimi reports reasoning.
                    let reasoning = delta
                        .and_then(|d| d.get("reasoning_content").or_else(|| d.get("reasoning")))
                        .or_else(|| ch.and_then(|c| c.get("reasoning_content")))
                        .and_then(|t| t.as_str())
                        .unwrap_or("");
                    if !reasoning.is_empty() {
                        on_reasoning(reasoning);
                    }
                }
            }
        }
    }
    Ok(())
}

fn find_seq(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(role: &str, content: &str) -> Msg {
        Msg { role: role.into(), content: content.into(), reasoning: String::new() }
    }

    #[test]
    fn chatml_wraps_turns() {
        let (p, stop) = render_chat("chatml", &[m("user", "hi"), m("assistant", "yo")]);
        assert!(p.contains("<|im_start|>user\nhi<|im_end|>"));
        assert!(p.ends_with("<|im_start|>assistant\n"));
        assert_eq!(stop, ["<|im_end|>"]);
    }

    #[test]
    fn gemma_folds_system_into_first_user_turn() {
        let msgs = [m("system", "S"), m("user", "U")];
        let (p, _) = render_chat("gemma", &msgs);
        assert!(p.contains("<start_of_turn>user\nS\n\nU<end_of_turn>"));
        assert!(!p.contains("system"));
    }

    #[test]
    fn mistral_uses_inst_pairs() {
        let (p, _) = render_chat("mistral", &[m("user", "hi"), m("assistant", "yo")]);
        assert_eq!(p, "[INST] hi [/INST] yo </s>");
    }

}
