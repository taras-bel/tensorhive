// TensorHive — a GGUF inference engine with RAM/SSD expert tiering.
// Authorized testing only applies to the models/prompts you run.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::io::Write;
use std::path::PathBuf;
use tensorhive::engine::Engine;
use tensorhive::gguf::Gguf;
use tensorhive::model::Model;
use tensorhive::sample::GenParams;
use tensorhive::tokenizer::Tokenizer;

#[derive(Parser, Debug)]
#[command(name = "tensorhive", version = "0.1.0",
          about = "GGUF inference with RAM/SSD expert tiering (Strata-class engine, Rust)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Show model metadata, tensors and quantization types
    Info {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Generate text from a prompt
    Generate {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long, default_value = "Once upon a time")]
        prompt: String,
        #[arg(short = 'n', long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.8)]
        temp: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 1.1)]
        repeat_penalty: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 512)]
        ctx: usize,
        #[arg(short = 't', long, default_value_t = 0)]
        threads: usize,
        /// Quantize the KV cache to int8 (Strata-style long context)
        #[arg(long)]
        kv_int8: bool,
        /// Expert hot-cache budget in MB (0 = dequantize every time)
        #[arg(long = "expert-cache-mb", default_value_t = 512)]
        expert_cache_mb: usize,
        /// Do not prepend the tokenizer BOS token
        #[arg(long = "no-bos")]
        no_bos: bool,
        /// Print only the completion (no prompt echo)
        #[arg(long)]
        quiet: bool,
    },
    /// Measure tokens/s on a prompt
    Bench {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long, default_value = "The quick brown fox")]
        prompt: String,
        #[arg(short = 'n', long, default_value_t = 64)]
        tokens: usize,
        #[arg(long, default_value_t = 512)]
        ctx: usize,
        #[arg(short = 't', long, default_value_t = 0)]
        threads: usize,
        #[arg(long = "expert-cache-mb", default_value_t = 512)]
        expert_cache_mb: usize,
        #[arg(long)]
        kv_int8: bool,
    },
    /// Encode text and print token ids (debug)
    Tokens {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long)]
        text: String,
    },
    /// OpenAI-compatible HTTP server (chat/completions + completions)
    Serve {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value_t = 1024)]
        ctx: usize,
        #[arg(long)]
        kv_int8: bool,
        #[arg(long = "expert-cache-mb", default_value_t = 512)]
        expert_cache_mb: usize,
        #[arg(short = 't', long, default_value_t = 0)]
        threads: usize,
        /// Prompt template: plain, chatml, llama2 (qwen is an alias of chatml)
        #[arg(long, default_value = "plain")]
        chat_template: String,
    },
}

fn init_threads(threads: usize) {
    let n = if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        threads
    };
    let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Info { model, json } => info(&model, json),
        Cmd::Generate {
            model,
            prompt,
            max_tokens,
            temp,
            top_k,
            top_p,
            repeat_penalty,
            seed,
            ctx,
            threads,
            kv_int8,
            expert_cache_mb,
            no_bos,
            quiet,
        } => {
            init_threads(threads);
            generate(
                &model,
                &prompt,
                GenParams {
                    max_tokens,
                    temperature: temp,
                    top_k,
                    top_p,
                    repeat_penalty,
                    repeat_last_n: 64,
                    seed,
                },
                ctx,
                kv_int8,
                expert_cache_mb,
                !no_bos,
                quiet,
            )
        }
        Cmd::Bench { model, prompt, tokens, ctx, threads, expert_cache_mb, kv_int8 } => {
            init_threads(threads);
            bench(&model, &prompt, tokens, ctx, kv_int8, expert_cache_mb)
        }
        Cmd::Tokens { model, text } => tokens(&model, &text),
        Cmd::Serve {
            model,
            host,
            port,
            ctx,
            kv_int8,
            expert_cache_mb,
            threads,
            chat_template,
        } => {
            init_threads(threads);
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            rt.block_on(serve(&model, &host, port, ctx, kv_int8, expert_cache_mb, &chat_template))
        }
    }
}

fn info(path: &PathBuf, as_json: bool) -> Result<()> {
    let g = Gguf::open(path)?;
    let m = Model::open(path)?;
    let cfg = &m.cfg;
    let params = cfg.params_estimate(&g.tensors);
    let mut type_counts = m.weight_types();
    type_counts.sort();
    if as_json {
        let v = serde_json::json!({
            "file": path.display().to_string(),
            "file_bytes": g.file_size(),
            "gguf_version": g.version,
            "architecture": cfg.arch,
            "layers": cfg.n_layer,
            "embedding": cfg.n_embd,
            "heads": cfg.n_head,
            "heads_kv": cfg.n_head_kv,
            "ffn": cfg.n_ff,
            "experts": cfg.n_expert,
            "experts_used": cfg.n_expert_used,
            "expert_ff": cfg.expert_ff,
            "vocab": cfg.vocab,
            "params_estimate": params,
            "tensors": g.tensors.len(),
            "weight_types": type_counts,
            "bos": m.tok.bos,
            "eos": m.tok.eos,
        });
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    println!("file        : {}", path.display());
    println!("gguf        : v{}  ({} bytes)", g.version, g.file_size());
    println!("architecture: {}", cfg.arch);
    println!(
        "layers {} | embd {} | heads {}/{} | ffn {}",
        cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.n_ff
    );
    if cfg.is_moe() {
        println!(
            "moe         : {} experts, {} active, expert_ff {}",
            cfg.n_expert, cfg.n_expert_used, cfg.expert_ff
        );
    }
    println!("vocab       : {}  (bos {:?}, eos {:?})", cfg.vocab, m.tok.bos, m.tok.eos);
    println!("params      : ~{:.1}M", params as f64 / 1e6);
    println!("tensors     : {}", g.tensors.len());
    println!(
        "quant       : {}",
        type_counts
            .iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect::<Vec<_>>()
            .join("  ")
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn generate(
    path: &PathBuf,
    prompt: &str,
    params: GenParams,
    ctx: usize,
    kv_int8: bool,
    expert_cache_mb: usize,
    bos: bool,
    quiet: bool,
) -> Result<()> {
    let model = Model::open(path).context("loading model")?;
    let mut ids = model.tok.encode(prompt);
    if bos {
        if let Some(b) = model.tok.bos {
            ids.insert(0, b);
        }
    }
    if ids.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }
    let mut eng = Engine::new(model, ctx, kv_int8, expert_cache_mb)?;
    eprintln!(
        "[*] {} | prompt {} tok | ctx {} | kv {} | expert cache {} MB",
        path.display(),
        ids.len(),
        ctx,
        if kv_int8 { "int8" } else { "f32" },
        expert_cache_mb
    );
    if !quiet {
        print!("{}", prompt);
        std::io::stdout().flush().ok();
    }
    let mut pending: Vec<u8> = Vec::new();
    let stats = eng.generate(&ids, &params, |_, piece| {
        emit_utf8(&mut pending, piece);
    })?;
    if !pending.is_empty() {
        print!("{}", String::from_utf8_lossy(&pending));
    }
    std::io::stdout().flush().ok();
    println!();
    let secs = stats.elapsed_ms as f64 / 1000.0;
    eprintln!(
        "[+] {} tokens in {:.2}s ({:.2} tok/s) | kv {:.1} MB | experts hit {} miss {} evict {} | prefetched {:.1} MB",
        stats.generated,
        secs,
        if secs > 0.0 { stats.generated as f64 / secs } else { 0.0 },
        stats.kv_bytes as f64 / 1048576.0,
        stats.tier_hits,
        stats.tier_misses,
        stats.tier_evictions,
        stats.prefetched_bytes as f64 / 1048576.0
    );
    Ok(())
}

fn bench(
    path: &PathBuf,
    prompt: &str,
    tokens: usize,
    ctx: usize,
    kv_int8: bool,
    expert_cache_mb: usize,
) -> Result<()> {
    let model = Model::open(path)?;
    let mut ids = model.tok.encode(prompt);
    if let Some(b) = model.tok.bos {
        ids.insert(0, b);
    }
    let mut eng = Engine::new(model, ctx, kv_int8, expert_cache_mb)?;
    let params = GenParams {
        max_tokens: tokens,
        temperature: 0.0,
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    let stats = eng.generate(&ids, &params, |_, _| {})?;
    let wall = t0.elapsed().as_secs_f64();
    println!(
        "tokens={} prompt={} wall={:.2}s gen={:.2} tok/s total={:.2} tok/s kv={:.1}MB hits={} misses={}",
        stats.generated,
        stats.prompt_tokens,
        wall,
        stats.generated as f64 / wall,
        (stats.generated + stats.prompt_tokens) as f64 / wall,
        stats.kv_bytes as f64 / 1048576.0,
        stats.tier_hits,
        stats.tier_misses
    );
    Ok(())
}

fn tokens(path: &PathBuf, text: &str) -> Result<()> {
    let g = Gguf::open(path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let ids = tok.encode(text);
    println!("{ids:?}");
    println!("{}", tok.decode(&ids));
    Ok(())
}

/// Emit only complete UTF-8 from a byte stream (tokens may split a codepoint).
fn emit_utf8(pending: &mut Vec<u8>, bytes: &[u8]) {
    pending.extend_from_slice(bytes);
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                if !s.is_empty() {
                    print!("{s}");
                }
                pending.clear();
                std::io::stdout().flush().ok();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    if let Ok(s) = std::str::from_utf8(&pending[..valid]) {
                        print!("{s}");
                    }
                    pending.drain(..valid);
                }
                match e.error_len() {
                    Some(n) => {
                        pending.drain(..n);
                        print!("\u{FFFD}");
                    }
                    None => break,
                }
                std::io::stdout().flush().ok();
            }
        }
    }
}

// ------------------------- OpenAI-compatible server -------------------------

type ServerState = (std::sync::Arc<std::sync::Mutex<Engine>>, String);

async fn serve(
    path: &PathBuf,
    host: &str,
    port: u16,
    ctx: usize,
    kv_int8: bool,
    expert_cache_mb: usize,
    template: &str,
) -> Result<()> {
    use axum::routing::{get, post};
    let model = Model::open(path).context("loading model")?;
    let eng = Engine::new(model, ctx, kv_int8, expert_cache_mb)?;
    let state: ServerState = (
        std::sync::Arc::new(std::sync::Mutex::new(eng)),
        template.to_string(),
    );
    let app = axum::Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .with_state(state);
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("binding {addr}"))?;
    println!("[+] tensorhive serving on http://{addr} (template {template})");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn models() -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({
        "object": "list",
        "data": [{"id": "tensorhive", "object": "model", "owned_by": "local"}]
    }))
}

async fn chat_completions(
    axum::extract::State((st, tpl)): axum::extract::State<ServerState>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> axum::Json<serde_json::Value> {
    let prompt = render_prompt(&body, &tpl);
    let params = params_from(&body);
    let model_id = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("tensorhive")
        .to_string();
    match tokio::task::spawn_blocking(move || run_once(&st, &prompt, &params)).await {
        Ok(Ok((text, pt, ct))) => axum::Json(serde_json::json!({
            "id": "chatcmpl-tensorhive",
            "object": "chat.completion",
            "created": now_secs(),
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
        })),
        Ok(Err(e)) => error_json(&format!("generation failed: {e}")),
        Err(e) => error_json(&format!("worker failed: {e}")),
    }
}

async fn completions(
    axum::extract::State((st, tpl)): axum::extract::State<ServerState>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> axum::Json<serde_json::Value> {
    let prompt = render_prompt(&body, &tpl);
    let params = params_from(&body);
    let model_id = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("tensorhive")
        .to_string();
    match tokio::task::spawn_blocking(move || run_once(&st, &prompt, &params)).await {
        Ok(Ok((text, pt, ct))) => axum::Json(serde_json::json!({
            "id": "cmpl-tensorhive",
            "object": "text_completion",
            "created": now_secs(),
            "model": model_id,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
        })),
        Ok(Err(e)) => error_json(&format!("generation failed: {e}")),
        Err(e) => error_json(&format!("worker failed: {e}")),
    }
}

fn error_json(msg: &str) -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({"error": {"message": msg, "type": "internal_error"}}))
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn params_from(body: &serde_json::Value) -> GenParams {
    let f = |k: &str, d: f32| body.get(k).and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(d);
    GenParams {
        max_tokens: body
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(128) as usize,
        temperature: f("temperature", 0.8),
        top_p: f("top_p", 0.95),
        top_k: body.get("top_k").and_then(|v| v.as_u64()).unwrap_or(40) as usize,
        repeat_penalty: f("repeat_penalty", 1.1),
        repeat_last_n: 64,
        seed: body.get("seed").and_then(|v| v.as_u64()).unwrap_or(42),
    }
}

fn render_prompt(body: &serde_json::Value, template: &str) -> String {
    if let Some(p) = body.get("prompt").and_then(|v| v.as_str()) {
        return p.to_string();
    }
    let mut system = String::new();
    let mut turns: Vec<(String, String)> = Vec::new();
    if let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) {
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = m
                .get("content")
                .map(|c| match c {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .unwrap_or_default();
            if role == "system" {
                system = content;
            } else {
                turns.push((role.to_string(), content));
            }
        }
    }
    let t = template.to_lowercase();
    if t == "chatml" || t == "qwen" {
        let mut s = String::new();
        if !system.is_empty() {
            s.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
        }
        for (r, c) in &turns {
            s.push_str(&format!("<|im_start|>{r}\n{c}<|im_end|>\n"));
        }
        s.push_str("<|im_start|>assistant\n");
        return s;
    }
    if t == "llama2" {
        let mut s = String::new();
        if !system.is_empty() {
            s.push_str(&system);
            s.push(' ');
        }
        for (r, c) in &turns {
            if r == "assistant" {
                s.push_str(c);
            } else {
                s.push_str(&format!("[INST] {c} [/INST]"));
            }
        }
        return s;
    }
    // plain: join message contents
    let mut s = system;
    for (_, c) in &turns {
        if !s.is_empty() {
            s.push('\n');
        }
        s.push_str(c);
    }
    s
}

fn run_once(
    st: &std::sync::Arc<std::sync::Mutex<Engine>>,
    prompt: &str,
    params: &GenParams,
) -> Result<(String, usize, usize)> {
    let mut eng = st.lock().map_err(|_| anyhow::anyhow!("engine lock poisoned"))?;
    eng.reset();
    let mut ids = eng.model.tok.encode(prompt);
    if let Some(b) = eng.model.tok.bos {
        ids.insert(0, b);
    }
    if ids.is_empty() {
        anyhow::bail!("empty prompt");
    }
    let mut out = Vec::new();
    let stats = eng.generate(&ids, params, |_, b| out.extend_from_slice(b))?;
    Ok((String::from_utf8_lossy(&out).to_string(), stats.prompt_tokens, stats.generated))
}