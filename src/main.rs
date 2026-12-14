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
        /// Greedy prompt-lookup speculative decoding (temperature 0 only)
        #[arg(long)]
        speculative: bool,
        #[arg(long = "draft-n", default_value_t = 3)]
        draft_n: usize,
        #[arg(long = "draft-k", default_value_t = 4)]
        draft_k: usize,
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
        /// Read-ahead dense layers (0 = off; useful when weights are on SSD)
        #[arg(long, default_value_t = 0)]
        prefetch: usize,
        /// Do not prepend the tokenizer BOS token
        #[arg(long = "no-bos")]
        no_bos: bool,
        /// Chat template: plain, chatml/qwen, llama2
        #[arg(long = "chat-template", default_value = "plain")]
        chat_template: String,
        /// Print only the completion (no prompt echo)
        #[arg(long)]
        quiet: bool,
        /// Stop sequence (repeatable); generation ends before it is emitted
        #[arg(long)]
        stop: Vec<String>,
        /// Compute device: auto, cpu, cuda, opencl, npu
        #[arg(long, default_value = "auto")]
        device: String,
        /// Fraction of each matvec sent to the GPU; the rest runs on the CPU concurrently (0..1)
        #[arg(long = "gpu-share", default_value_t = 1.0)]
        gpu_share: f32,
        /// Fraction of free VRAM the weight cache may reserve (leaves headroom)
        #[arg(long = "vram-share", default_value_t = 0.82)]
        vram_share: f32,
        /// Duty-cycle cap for device load (0..1, e.g. 0.85); 1 = full speed
        #[arg(long = "util-cap", default_value_t = 1.0)]
        util_cap: f32,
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
        #[arg(long, default_value_t = 0)]
        prefetch: usize,
        #[arg(long)]
        kv_int8: bool,
        /// Greedy prompt-lookup speculative decoding
        #[arg(long)]
        speculative: bool,
        /// Chat template: plain, chatml/qwen, llama2
        #[arg(long = "chat-template", default_value = "plain")]
        chat_template: String,
        #[arg(long = "draft-n", default_value_t = 3)]
        draft_n: usize,
        #[arg(long = "draft-k", default_value_t = 4)]
        draft_k: usize,
        /// Compute device: auto, cpu, cuda, opencl, npu
        #[arg(long, default_value = "auto")]
        device: String,
        /// Fraction of each matvec sent to the GPU; the rest runs on the CPU concurrently (0..1)
        #[arg(long = "gpu-share", default_value_t = 1.0)]
        gpu_share: f32,
        /// Fraction of free VRAM the weight cache may reserve (leaves headroom)
        #[arg(long = "vram-share", default_value_t = 0.82)]
        vram_share: f32,
        /// Duty-cycle cap for device load (0..1, e.g. 0.85); 1 = full speed
        #[arg(long = "util-cap", default_value_t = 1.0)]
        util_cap: f32,
        /// Machine-readable benchmark metrics
        #[arg(long)]
        json: bool,
        /// Skip the 1-token warmup run (first run includes the weight upload)
        #[arg(long = "no-warmup")]
        no_warmup: bool,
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
        /// Number of concurrent engines (separate KV caches, shared page cache)
        #[arg(long, default_value_t = 1)]
        parallel: usize,
        /// Prompt template: plain, chatml, llama2 (qwen is an alias of chatml)
        #[arg(long, default_value = "plain")]
        chat_template: String,
        /// Compute device: auto, cpu, cuda, opencl
        #[arg(long, default_value = "auto")]
        device: String,
        /// Fraction of each matvec sent to the GPU; the rest runs on the CPU concurrently (0..1)
        #[arg(long = "gpu-share", default_value_t = 1.0)]
        gpu_share: f32,
        /// Fraction of free VRAM the weight cache may reserve (leaves headroom)
        #[arg(long = "vram-share", default_value_t = 0.82)]
        vram_share: f32,
        /// Duty-cycle cap for device load (0..1, e.g. 0.85); 1 = full speed
        #[arg(long = "util-cap", default_value_t = 1.0)]
        util_cap: f32,
    },
    /// List available compute backends (CPU, CUDA, OpenCL, NPU)
    Devices,
    /// Sweep expert-cache sizes and recommend the best one (Rust port of
    /// llama.cpp's moe-cache-tune.py)
    Tune {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long, default_value = "The capital of France is")]
        prompt: String,
        #[arg(short = 'n', long, default_value_t = 32)]
        tokens: usize,
        #[arg(long, default_value_t = 512)]
        ctx: usize,
        /// Compute device: auto, cpu, cuda, opencl
        #[arg(long, default_value = "auto")]
        device: String,
        /// Cache sizes to try, in MB (default: 0,256,512,1024,2048,4096)
        #[arg(long = "sizes", value_delimiter = ',')]
        sizes: Vec<usize>,
        /// Chat template: plain, chatml/qwen, llama2
        #[arg(long = "chat-template", default_value = "plain")]
        chat_template: String,
        #[arg(long)]
        json: bool,
    },
    /// Run an OpenVINO IR model on the Intel NPU (or CPU/GPU fallback)
    Npu {
        /// OpenVINO model directory (IR .xml + .bin)
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long, default_value = "Hello")]
        prompt: String,
        #[arg(short = 'n', long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// OpenVINO device: NPU, GPU, CPU
        #[arg(long, default_value = "NPU")]
        target: String,
        #[arg(long = "max-prompt-len", default_value_t = 512)]
        max_prompt_len: usize,
    },
}

/// Wrap a single user message in a chat template. `plain` leaves it untouched.
fn wrap_prompt(prompt: &str, template: &str) -> String {
    match template.to_lowercase().as_str() {
        "chatml" | "qwen" => format!(
            "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        ),
        "llama2" => format!("[INST] {prompt} [/INST]"),
        _ => prompt.to_string(),
    }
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
            speculative,
            draft_n,
            draft_k,
            ctx,
            threads,
            kv_int8,
            expert_cache_mb,
            prefetch,
            no_bos,
            quiet,
            stop,
            device,
            gpu_share,
            vram_share,
            util_cap,
            chat_template,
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
                    speculative,
                    draft_n,
                    draft_k,
                    cancel: None,
                    stop,
                    util_cap,
                },
                ctx,
                kv_int8,
                expert_cache_mb,
                prefetch,
                !no_bos,
                quiet,
                &device,
                gpu_share,
                vram_share,
                &chat_template,
            )
        }
        Cmd::Bench { model, prompt, tokens, ctx, threads, expert_cache_mb, prefetch, kv_int8, speculative, draft_n, draft_k, device, gpu_share, vram_share, util_cap, json, no_warmup, chat_template } => {
            init_threads(threads);
            bench(&model, &prompt, tokens, ctx, kv_int8, expert_cache_mb, prefetch, speculative, draft_n, draft_k, &device, gpu_share, vram_share, util_cap, json, !no_warmup, &chat_template)
        }
        Cmd::Tokens { model, text } => tokens(&model, &text),
        Cmd::Tune { model, prompt, tokens, ctx, device, sizes, chat_template, json } => {
            tune(&model, &prompt, tokens, ctx, &device, &sizes, &chat_template, json)
        }
        Cmd::Devices => devices(),
        Cmd::Npu {
            model,
            prompt,
            max_tokens,
            temp,
            top_p,
            target,
            max_prompt_len,
        } => {
            println!("[+] openvino device {target}: {}", model.display());
            tensorhive::npu::generate(
                &model,
                &prompt,
                max_tokens,
                temp,
                top_p,
                &target,
                max_prompt_len,
                false,
            )
        }
        Cmd::Serve {
            model,
            host,
            port,
            ctx,
            kv_int8,
            expert_cache_mb,
            threads,
            parallel,
            chat_template,
            device,
            gpu_share,
            vram_share,
            util_cap,
        } => {
            init_threads(threads);
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            rt.block_on(serve(
                &model,
                &host,
                port,
                ctx,
                kv_int8,
                expert_cache_mb,
                parallel.max(1),
                &chat_template,
                &device,
                gpu_share,
                vram_share,
                util_cap,
            ))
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
    prefetch: usize,
    bos: bool,
    quiet: bool,
    device: &str,
    gpu_share: f32,
    vram_share: f32,
    chat_template: &str,
) -> Result<()> {
    let dev = tensorhive::gpu::Device::parse(device)?;
    let model = Model::open_device_shares(path, dev, gpu_share, vram_share)
        .context("loading model")?;
    let prompt = &wrap_prompt(prompt, chat_template);
    let mut ids = model.tok.encode(prompt);
    if bos {
        if let Some(b) = model.bos_token() {
            ids.insert(0, b);
        }
    }
    if ids.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }
    let mut eng = Engine::new(model, ctx, kv_int8, expert_cache_mb)?;
    eng.set_prefetch(prefetch);
    eprintln!(
        "[*] {} | prompt {} tok | ctx {} | kv {} | expert cache {} MB | device {}",
        path.display(),
        ids.len(),
        ctx,
        if kv_int8 { "int8" } else { "f32" },
        expert_cache_mb,
        eng.model.device_description()
    );
    if !quiet {
        print!("{}", prompt);
        std::io::stdout().flush().ok();
    }
    let mut pending: Vec<u8> = Vec::new();
    let stats = if params.speculative && params.temperature <= 0.0 {
        eng.generate_speculative(&ids, &params, params.draft_n, params.draft_k, |_, piece| {
            emit_utf8(&mut pending, piece);
        })?
    } else {
        eng.generate(&ids, &params, |_, piece| {
            emit_utf8(&mut pending, piece);
        })?
    };
    if !pending.is_empty() {
        print!("{}", String::from_utf8_lossy(&pending));
    }
    std::io::stdout().flush().ok();
    println!();
    let secs = stats.elapsed_ms as f64 / 1000.0;
    eprintln!(
        "[+] {} tokens in {:.2}s ({:.2} tok/s) | kv {:.1} MB | experts hit {} miss {} evict {} | expert read-ahead {:.1} MB | layer prefetch {:.1} MB",
        stats.generated,
        secs,
        if secs > 0.0 { stats.generated as f64 / secs } else { 0.0 },
        stats.kv_bytes as f64 / 1048576.0,
        stats.tier_hits,
        stats.tier_misses,
        stats.tier_evictions,
        stats.advised_bytes as f64 / 1048576.0,
        stats.weight_prefetch_bytes as f64 / 1048576.0
    );
    if stats.draft_proposed > 0 {
        eprintln!(
            "[+] speculative drafts accepted {}/{} ({:.0}%)",
            stats.draft_accepted,
            stats.draft_proposed,
            100.0 * stats.draft_accepted as f64 / stats.draft_proposed as f64
        );
    }
    Ok(())
}

fn bench(
    path: &PathBuf,
    prompt: &str,
    tokens: usize,
    ctx: usize,
    kv_int8: bool,
    expert_cache_mb: usize,
    prefetch: usize,
    speculative: bool,
    draft_n: usize,
    draft_k: usize,
    device: &str,
    gpu_share: f32,
    vram_share: f32,
    util_cap: f32,
    json: bool,
    warmup: bool,
    chat_template: &str,
) -> Result<()> {
    let dev = tensorhive::gpu::Device::parse(device)?;
    let model = Model::open_device_shares(path, dev, gpu_share, vram_share)?;
    let prompt = &wrap_prompt(prompt, chat_template);
    let mut ids = model.tok.encode(prompt);
    if let Some(b) = model.tok.bos {
        ids.insert(0, b);
    }
    let mut eng = Engine::new(model, ctx, kv_int8, expert_cache_mb)?;
    eng.set_prefetch(prefetch);
    let params = GenParams {
        max_tokens: tokens,
        temperature: 0.0,
        speculative,
        draft_n,
        draft_k,
        cancel: None,
        util_cap,
        ..Default::default()
    };
    if warmup {
        // One token warms the CUDA weight upload so prefill is not measured
        // as a multi-GB PCIe transfer.
        let warm = GenParams {
            max_tokens: 1,
            ..params.clone()
        };
        eng.generate(&ids, &warm, |_, _| {})?;
        eng.reset();
    }
    let t0 = std::time::Instant::now();
    let stats = if params.speculative {
        eng.generate_speculative(&ids, &params, params.draft_n, params.draft_k, |_, _| {})?
    } else {
        eng.generate(&ids, &params, |_, _| {})?
    };
    let wall = t0.elapsed().as_secs_f64();
    let (p50, p95) = latency_percentiles(&stats.token_ms);
    let decode_ms: f32 = stats.token_ms.iter().sum();
    let decode_tps = if decode_ms > 0.0 {
        stats.token_ms.len() as f64 * 1000.0 / decode_ms as f64
    } else {
        0.0
    };
    let prefill_tps = if stats.prefill_ms > 0.0 {
        stats.prompt_tokens as f64 * 1000.0 / stats.prefill_ms as f64
    } else {
        0.0
    };
    // Prefill and decode are reported separately: mixing them (the old
    // "gen tok/s" over wall time) understates decode on long prompts.
    println!(
        "prefill: {} tok in {:.0}ms = {:.1} tok/s | decode: {} tok = {:.2} tok/s | wall {:.2}s | kv {:.1}MB | device {}",
        stats.prompt_tokens,
        stats.prefill_ms,
        prefill_tps,
        stats.token_ms.len(),
        decode_tps,
        wall,
        stats.kv_bytes as f64 / 1048576.0,
        eng.model.device_description()
    );
    println!(
        "latency p50={p50:.1}ms p95={p95:.1}ms first={:.1}ms | experts hit {} miss {} evict {} | predicted useful {} wasted {} | draft {}/{}",
        stats.token_ms.first().copied().unwrap_or(0.0),
        stats.tier_hits,
        stats.tier_misses,
        stats.tier_evictions,
        stats.prefetch_useful,
        stats.prefetch_wasted,
        stats.draft_accepted,
        stats.draft_proposed
    );
    if json {
        println!(
            "{}",
            serde_json::json!({
                "model": path.display().to_string(),
                "device": eng.model.device_description(),
                "prompt_tokens": stats.prompt_tokens,
                "generated_tokens": stats.generated,
                "prefill_ms": stats.prefill_ms,
                "prefill_tps": prefill_tps,
                "decode_tps": decode_tps,
                "wall_s": wall,
                "p50_ms": p50,
                "p95_ms": p95,
                "first_ms": stats.token_ms.first().copied().unwrap_or(0.0),
                "kv_bytes": stats.kv_bytes,
                "expert_hits": stats.tier_hits,
                "expert_misses": stats.tier_misses,
                "expert_evictions": stats.tier_evictions,
                "prefetch_useful": stats.prefetch_useful,
                "prefetch_wasted": stats.prefetch_wasted,
                "draft_accepted": stats.draft_accepted,
                "draft_proposed": stats.draft_proposed,
            })
        );
    }
    Ok(())
}

/// p50/p95 of per-token wall times (empty input yields zeros).
fn latency_percentiles(v: &[f32]) -> (f32, f32) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let at = |q: f32| {
        let i = ((s.len() - 1) as f32 * q).round() as usize;
        s[i]
    };
    (at(0.5), at(0.95))
}

/// Sweep expert-cache sizes and recommend a configuration.
///
/// Port of llama.cpp's `scripts/moe-cache-tune.py`: measure a few cache sizes,
/// then pick the smallest one that stays within 5% of the fastest, so the user
/// does not spend RAM for nothing.
fn tune(
    path: &PathBuf,
    prompt: &str,
    tokens: usize,
    ctx: usize,
    device: &str,
    sizes: &[usize],
    chat_template: &str,
    json: bool,
) -> Result<()> {
    let dev = tensorhive::gpu::Device::parse(device)?;
    let sizes: Vec<usize> = if sizes.is_empty() {
        vec![0, 256, 512, 1024, 2048, 4096]
    } else {
        sizes.to_vec()
    };
    let prompt = wrap_prompt(prompt, chat_template);
    let mut rows: Vec<(usize, f64, u64, u64, u64)> = Vec::new();
    for &mb in &sizes {
        let model = Model::open_device_shares(path, dev, 1.0, 0.82)?;
        let mut ids = model.tok.encode(&prompt);
        if let Some(b) = model.bos_token() {
            ids.insert(0, b);
        }
        let mut eng = Engine::new(model, ctx, false, mb)?;
        let params = GenParams {
            max_tokens: tokens,
            temperature: 0.0,
            ..Default::default()
        };
        // Warm the CUDA weight cache so the sweep measures the tier, not the upload.
        let warm = GenParams { max_tokens: 1, ..params.clone() };
        eng.generate(&ids, &warm, |_, _| {})?;
        eng.reset();
        let stats = eng.generate(&ids, &params, |_, _| {})?;
        let secs = (stats.elapsed_ms as f64 / 1000.0).max(1e-6);
        let tps = stats.generated as f64 / secs;
        rows.push((mb, tps, stats.tier_hits, stats.tier_misses, stats.tier_evictions));
        if !json {
            println!(
                "cache {:>5} MB  {:>7.2} tok/s  hits {:>6}  misses {:>6}  evict {:>6}",
                mb, tps, stats.tier_hits, stats.tier_misses, stats.tier_evictions
            );
        }
    }
    let best = rows
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .copied()
        .unwrap_or((0, 0.0, 0, 0, 0));
    let recommended = rows
        .iter()
        .filter(|r| r.1 >= best.1 * 0.95)
        .min_by_key(|r| r.0)
        .copied()
        .unwrap_or(best);
    if json {
        let arr: Vec<serde_json::Value> = rows
            .iter()
            .map(|(mb, tps, h, m, e)| {
                serde_json::json!({
                    "cache_mb": mb, "decode_tps": tps,
                    "hits": h, "misses": m, "evictions": e
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({
                "model": path.display().to_string(),
                "rows": arr,
                "best_cache_mb": best.0,
                "recommended_cache_mb": recommended.0,
            })
        );
    } else {
        println!(
            "\nbest: {} MB ({:.2} tok/s) | recommended: {} MB (within 5% of best, least RAM)",
            best.0, best.1, recommended.0
        );
    }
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

/// Probe every backend and report what this machine can actually use.
fn devices() -> Result<()> {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    println!("cpu    : {} ({} lanes) simd={}", std::env::consts::ARCH, cores, simd_lanes());
    match tensorhive::cuda::Cuda::load() {
        Some(c) => println!(
            "cuda   : ready, {} device(s), {} MB VRAM, budget {} MB",
            c.device_count,
            c.total_mb(),
            c.vram_mb().1
        ),
        None => println!("cuda   : unavailable (no driver/toolkit or TENSORHIVE_CUDA=0)"),
    }
    match tensorhive::opencl::OpenCl::load() {
        Some(o) => println!(
            "opencl : ready, {} ({} MB VRAM, budget {} MB)",
            o.device_name,
            o.total_mb,
            o.vram_mb().1
        ),
        None => println!("opencl : unavailable (no OpenCL runtime or TENSORHIVE_OPENCL=0)"),
    }
    println!("npu    : {}", tensorhive::npu::probe());
    Ok(())
}

fn simd_lanes() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        "neon"
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            "avx2+fma"
        } else {
            "scalar"
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "scalar"
    }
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

struct Pool {
    engines: Vec<std::sync::Mutex<Engine>>,
    free: std::sync::Mutex<Vec<usize>>,
    permits: std::sync::Arc<tokio::sync::Semaphore>,
    template: String,
    /// Duty-cycle cap for device load (1.0 = full speed).
    util_cap: f32,
}

type ServerState = std::sync::Arc<Pool>;

impl Pool {
    fn take(&self) -> usize {
        self.free.lock().ok().and_then(|mut v| v.pop()).unwrap_or(0)
    }
    fn put(&self, idx: usize) {
        if let Ok(mut v) = self.free.lock() {
            if !v.contains(&idx) {
                v.push(idx);
            }
        }
    }
}

async fn serve(
    path: &PathBuf,
    host: &str,
    port: u16,
    ctx: usize,
    kv_int8: bool,
    expert_cache_mb: usize,
    parallel: usize,
    template: &str,
    device: &str,
    gpu_share: f32,
    vram_share: f32,
    util_cap: f32,
) -> Result<()> {
    use axum::routing::{get, post};
    let dev = tensorhive::gpu::Device::parse(device)?;
    // One model, N engines: the GPU weight cache and the mmap are shared, so
    // --parallel does not multiply the VRAM footprint.
    let model = std::sync::Arc::new(
        Model::open_device_shares(path, dev, gpu_share, vram_share).context("loading model")?,
    );
    let mut engines = Vec::with_capacity(parallel);
    for _ in 0..parallel {
        engines.push(std::sync::Mutex::new(Engine::new_shared(
            model.clone(),
            ctx,
            kv_int8,
            expert_cache_mb,
        )?));
    }
    println!("[+] device: {}", model.device_description());
    let pool = std::sync::Arc::new(Pool {
        engines,
        free: std::sync::Mutex::new((0..parallel).collect()),
        permits: std::sync::Arc::new(tokio::sync::Semaphore::new(parallel)),
        template: template.to_string(),
        util_cap,
    });
    let app = axum::Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .with_state(pool);
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("binding {addr}"))?;
    println!("[+] tensorhive serving on http://{addr} (template {template}, parallel {parallel})");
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
    axum::extract::State(pool): axum::extract::State<ServerState>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let prompt = render_prompt(&body, &pool.template);
    let params = params_from(&body, pool.util_cap);
    let model_id = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("tensorhive")
        .to_string();
    if body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false) {
        return stream_completion(pool, prompt, params, model_id, true);
    }
    match complete(pool, prompt, params).await {
        Ok((text, pt, ct)) => axum::Json(serde_json::json!({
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
        }))
        .into_response(),
        Err(e) => error_json(&format!("generation failed: {e}")).into_response(),
    }
}

async fn completions(
    axum::extract::State(pool): axum::extract::State<ServerState>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let prompt = render_prompt(&body, &pool.template);
    let params = params_from(&body, pool.util_cap);
    let model_id = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("tensorhive")
        .to_string();
    if body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false) {
        return stream_completion(pool, prompt, params, model_id, false);
    }
    match complete(pool, prompt, params).await {
        Ok((text, pt, ct)) => axum::Json(serde_json::json!({
            "id": "cmpl-tensorhive",
            "object": "text_completion",
            "created": now_secs(),
            "model": model_id,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
        }))
        .into_response(),
        Err(e) => error_json(&format!("generation failed: {e}")).into_response(),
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

fn params_from(body: &serde_json::Value, util_cap: f32) -> GenParams {
    let f = |k: &str, d: f32| body.get(k).and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(d);
    let stop: Vec<String> = match body.get("stop") {
        Some(serde_json::Value::String(s)) => vec![s.clone()],
        Some(serde_json::Value::Array(a)) => a
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    };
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
        speculative: false,
        draft_n: 3,
        draft_k: 4,
        stop,
        util_cap: body
            .get("util_cap")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(util_cap),
        cancel: None,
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

fn run_pool<F: FnMut(&[u8])>(
    pool: &Pool,
    idx: usize,
    prompt: &str,
    params: &GenParams,
    mut sink: F,
) -> Result<(usize, usize)> {
    let mut eng = pool.engines[idx]
        .lock()
        .map_err(|_| anyhow::anyhow!("engine lock poisoned"))?;
    eng.reset();
    let mut ids = eng.model.tok.encode(prompt);
    if let Some(b) = eng.model.tok.bos {
        ids.insert(0, b);
    }
    if ids.is_empty() {
        anyhow::bail!("empty prompt");
    }
    let stats = eng.generate(&ids, params, |_, b| sink(b))?;
    Ok((stats.prompt_tokens, stats.generated))
}

async fn complete(
    pool: std::sync::Arc<Pool>,
    prompt: String,
    params: GenParams,
) -> Result<(String, usize, usize)> {
    let permit = pool
        .permits
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| anyhow::anyhow!("server shutting down"))?;
    let idx = pool.take();
    let pool2 = pool.clone();
    let res = tokio::task::spawn_blocking(move || {
        let mut out = Vec::new();
        let r = run_pool(&pool2, idx, &prompt, &params, |b| out.extend_from_slice(b));
        pool2.put(idx);
        drop(permit);
        r.map(|(pt, ct)| (String::from_utf8_lossy(&out).to_string(), pt, ct))
    })
    .await
    .map_err(|e| anyhow::anyhow!("worker failed: {e}"))??;
    Ok(res)
}

fn stream_completion(
    pool: std::sync::Arc<Pool>,
    prompt: String,
    params: GenParams,
    _model_id: String,
    chat: bool,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    use tokio_stream::StreamExt;
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
    let pool2 = pool.clone();
    tokio::spawn(async move {
        let permit = match pool2.permits.clone().acquire_owned().await {
            Ok(p) => p,
            Err(_) => {
                let _ = tx.send("[DONE]".to_string()).await;
                return;
            }
        };
        let idx = pool2.take();
        let p3 = pool2.clone();
        tokio::task::spawn_blocking(move || {
            let mut pending: Vec<u8> = Vec::new();
            let tx2 = tx.clone();
            // If the client disconnects the receiver is dropped, the send
            // below fails, and the flag stops the engine at the next token
            // instead of generating the whole answer into the void.
            let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let cancel2 = cancel.clone();
            let mut params = params;
            params.cancel = Some(cancel);
            let res = run_pool(&p3, idx, &prompt, &params, |bytes| {
                pending.extend_from_slice(bytes);
                if !emit_stream_utf8(&mut pending, &tx2) {
                    cancel2.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
            if let Err(e) = res {
                let _ = tx.blocking_send(format!("\n[error: {e}]"));
            }
            if !pending.is_empty() {
                let _ = tx.blocking_send(String::from_utf8_lossy(&pending).to_string());
            }
            let _ = tx.blocking_send(SENTINEL_DONE.to_string());
            p3.put(idx);
            drop(permit);
        });
    });
    let sentinel = SENTINEL_DONE.to_string();
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx).map(move |chunk| {
        let event = if chunk == sentinel {
            axum::response::sse::Event::default().data("[DONE]")
        } else {
            let payload = if chat {
                serde_json::json!({
                    "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": null}]
                })
            } else {
                serde_json::json!({"choices": [{"index": 0, "text": chunk}]})
            };
            axum::response::sse::Event::default().data(payload.to_string())
        };
        Ok::<_, std::convert::Infallible>(event)
    });
    axum::response::sse::Sse::new(stream).into_response()
}

const SENTINEL_DONE: &str = "\u{0}TENSORHIVE_DONE";

/// Returns false when the receiver is gone (client disconnected).
fn emit_stream_utf8(pending: &mut Vec<u8>, tx: &tokio::sync::mpsc::Sender<String>) -> bool {
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                if !s.is_empty() && tx.blocking_send(s.to_string()).is_err() {
                    return false;
                }
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    if let Ok(s) = std::str::from_utf8(&pending[..valid]) {
                        if tx.blocking_send(s.to_string()).is_err() {
                            return false;
                        }
                    }
                    pending.drain(..valid);
                }
                match e.error_len() {
                    Some(n) => {
                        pending.drain(..n);
                        if tx.blocking_send("\u{FFFD}".to_string()).is_err() {
                            return false;
                        }
                    }
                    None => break,
                }
            }
        }
    }
    true
}

