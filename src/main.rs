// Onyxine — a GGUF inference engine with RAM/SSD expert tiering.
// Authorized testing only applies to the models/prompts you run.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::io::Write;
use std::path::PathBuf;
use onyxine::engine::Engine;
use onyxine::gguf::Gguf;
use onyxine::model::Model;
use onyxine::sample::GenParams;
use onyxine::tokenizer::Tokenizer;

#[derive(Parser, Debug)]
#[command(name = "onyxine",
          version = concat!(
              env!("CARGO_PKG_VERSION"),
              " (git ", env!("ONYXINE_GIT_SHA"),
              ", ptx-manifest ", env!("ONYXINE_PTX_MANIFEST_SHA256"), ")"
          ),
          about = "GGUF inference with RAM/SSD expert tiering (Strata-class engine, Rust)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Hidden crash-handler self-test
    #[command(hide = true)]
    CrashTest,
    /// Show model metadata, tensors and quantization types
    Info {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Convert a Hugging Face safetensors kit (directory with config.json)
    /// into a GGUF the engine runs natively (W0). Offline, bytes→bytes:
    /// hf names map to the ggml namespace, experts fuse into superblocks,
    /// float weights normalize to F16 — a correctness path, not a
    /// performance one. Quantized HF formats (GPTQ/AWQ) are not supported.
    Convert {
        /// Source directory with config.json + *.safetensors
        #[arg(short, long)]
        src: PathBuf,
        /// Output .gguf file
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Artifact passport (C09): inspect a model kit — local dir/file or a
    /// Hugging Face repo — without loading or downloading any weights.
    /// Groups split parts, validates completeness, separates mmproj/draft
    /// roles, cross-checks GGUF split headers.
    Passport {
        /// Local GGUF file or kit directory
        #[arg(short, long)]
        model: Option<PathBuf>,
        /// Scan each immediate subdirectory as a separate kit
        #[arg(long)]
        scan: Option<PathBuf>,
        /// Hugging Face repo id (org/name) — metadata API only, no downloads
        #[arg(long)]
        repo: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// One-time large-pages setup: grant 'Lock pages in memory' through an
    /// elevated (UAC) PowerShell, then reboot. Large pages roughly double the
    /// memory streaming bandwidth at multi-GB expert-tier footprints — the
    /// single biggest free speedup on Windows hosts without it.
    #[command(name = "setup-large-pages")]
    SetupLargePages {
        /// Only report the current state, do not elevate
        #[arg(long)]
        check: bool,
        /// Re-run the elevation even if it was already launched before
        #[arg(long)]
        force: bool,
    },
    /// Generate text from a prompt
    Generate {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long, default_value = "Once upon a time")]
        prompt: String,
        /// Read the prompt from a file instead of --prompt (long prompts
        /// exceed the Windows command-line length limit).
        #[arg(long)]
        prompt_file: Option<PathBuf>,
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
        /// Greedy prompt-lookup speculative decoding (temperature 0 only).
        /// On by default: adaptive self-tuning suppresses it within one
        /// measurement window on non-repetitive workloads, so it is never
        /// meaningfully slower than plain greedy.
        #[arg(long)]
        speculative: bool,
        /// Disable speculative decoding
        #[arg(long = "no-speculative")]
        no_speculative: bool,
        #[arg(long = "draft-n", default_value_t = 4)]
        draft_n: usize,
        #[arg(long = "draft-k", default_value_t = 8)]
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
        /// Comma-separated token ids — exact input, overrides --prompt,
        /// no template wrapping and no BOS insertion (parity harnesses feed
        /// the identical id sequence to every engine)
        #[arg(long)]
        ids: Option<String>,
        /// Chat template: plain, chatml/qwen, llama2, muse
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
        /// Greedy prompt-lookup speculative decoding (on by default, see generate)
        #[arg(long)]
        speculative: bool,
        /// Disable speculative decoding
        #[arg(long = "no-speculative")]
        no_speculative: bool,
        /// Chat template: plain, chatml/qwen, llama2, muse
        #[arg(long = "chat-template", default_value = "plain")]
        chat_template: String,
        #[arg(long = "draft-n", default_value_t = 4)]
        draft_n: usize,
        #[arg(long = "draft-k", default_value_t = 8)]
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
        /// Parse control/user-defined tokens as atomic units (chat markup mode)
        #[arg(long)]
        specials: bool,
    },
    /// Teacher-forcing logits dump (A02): feed fixed ids, record raw logits per position
    Logits {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long)]
        text: Option<String>,
        /// Comma-separated token ids (overrides --text, no bos added)
        #[arg(long)]
        ids: Option<String>,
        #[arg(long, default_value = "cpu")]
        device: String,
        /// seq = one forward per token, batch = forward_batch_logits
        #[arg(long, default_value = "seq")]
        mode: String,
        #[arg(long, default_value_t = 5)]
        topk: usize,
        /// Write full f32 logits matrix here (positions x vocab, LE)
        #[arg(long)]
        full: Option<PathBuf>,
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
        /// Prompt template: plain, chatml, llama2, muse (qwen is an alias of chatml)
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
    /// Read-only memory preflight: weights, KV pool and workspace estimates
    /// from GGUF metadata (no tensor payload is read, nothing is allocated)
    MemoryPlan {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// KV slots / concurrent sequences
        #[arg(long, default_value_t = 1)]
        parallel: usize,
        #[arg(long)]
        kv_int8: bool,
        #[arg(long = "prefill-chunk", default_value_t = 1024)]
        prefill_chunk: usize,
        #[arg(long = "expert-cache-mb", default_value_t = 512)]
        expert_cache_mb: usize,
        /// Host memory ceiling in MB (0 = unknown/not checked)
        #[arg(long = "host-memory-mb", default_value_t = 0)]
        host_memory_mb: usize,
        /// Compute device: auto, cpu, cuda
        #[arg(long, default_value = "auto")]
        device: String,
        /// Fraction of free VRAM the runtime may reserve
        #[arg(long = "vram-share", default_value_t = 0.82)]
        vram_share: f32,
        #[arg(long)]
        json: bool,
    },
    /// List available compute backends (CPU, CUDA, OpenCL, NPU)
    Devices,
    /// GPU kernel preflight: load the CUDA PTX module exactly the way the
    /// engines do, verify that every required kernel resolves, and print the
    /// full gap list when it does not. Exit code 0 only when device execution
    /// is fully operational — this is the check release CI and users run to
    /// prove a binary is not another v0.2.0 (129 of 204 kernels).
    #[command(name = "preflight")]
    Preflight {
        /// Machine-readable output
        #[arg(long)]
        json: bool,
    },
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
        /// Chat template: plain, chatml/qwen, llama2, muse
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

fn muse_escape(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn current_date_iso() -> String {
    #[cfg(windows)]
    {
        unsafe {
            let mut st = std::mem::zeroed::<windows_sys::Win32::Foundation::SYSTEMTIME>();
            windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut st);
            return format!("{:04}-{:02}-{:02}", st.wYear, st.wMonth, st.wDay);
        }
    }
    #[cfg(unix)]
    {
        unsafe {
            let now = libc::time(std::ptr::null_mut());
            let mut tm = std::mem::zeroed::<libc::tm>();
            if !libc::localtime_r(&now, &mut tm).is_null() {
                return format!("{:04}-{:02}-{:02}", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday);
            }
        }
    }
    #[allow(unreachable_code)]
    {
        let days = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| (d.as_secs() / 86400) as i64)
            .unwrap_or(0);
        // Howard Hinnant's civil-from-days conversion.
        let z = days + 719468;
        let era = if z >= 0 { z } else { z - 146096 } / 146097;
        let doe = z - era * 146097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 456) / 153;
        let d = doy - (153 * mp + 457) / 5 + 1;
        let m = mp + if mp < 10 { 3 } else { -9 };
        let y = y + if m <= 2 { 1 } else { 0 };
        format!("{y:04}-{m:02}-{d:02}")
    }
}

fn muse_system_segments(system: &str, reasoning_effort: Option<&str>) -> (String, bool) {
    let instructions = muse_escape(system)
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH");
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
        format!("Current date: {}.", current_date_iso()),
    ];
    if !instructions.is_empty() {
        parts.push(instructions.clone());
    }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        let strength = match reasoning_effort.unwrap_or("xhigh") {
            "low" => 8,
            "medium" => 32,
            "high" => 256,
            _ => 512,
        };
        parts.push(format!("Reasoning strength: {strength}."));
    }
    parts.push("Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".".to_string());
    (parts.join("\n\n"), false)
}

fn muse_segments(system: &str, turns: &[(String, String)], reasoning_effort: Option<&str>) -> Vec<(String, bool)> {
    let mut out: Vec<(String, bool)> = Vec::new();
    let mut push = |text: String, markup: bool| {
        if text.is_empty() {
            return;
        }
        if let Some(last) = out.last_mut() {
            if last.1 == markup {
                last.0.push_str(&text);
                return;
            }
        }
        out.push((text, markup));
    };
    push("<|start|>system<|message|>".to_string(), true);
    let sys = muse_system_segments(system, reasoning_effort);
    push(sys.0, sys.1);
    push("<|eot|>".to_string(), true);
    for (role, content) in turns {
        match role.as_str() {
            "assistant" => {
                push("<|start|>assistant to=user<|message|>".to_string(), true);
                push(muse_escape(content), false);
                push("<|eot|>".to_string(), true);
            }
            "system" | "developer" => {
                push(format!("<|start|>{role}<|message|>"), true);
                push(muse_escape(content), false);
                push("<|eot|>".to_string(), true);
            }
            _ => {
                push("<|start|>user<|message|>".to_string(), true);
                push(muse_escape(content), false);
                push("<|eot|>".to_string(), true);
            }
        }
    }
    push("<|start|>assistant".to_string(), true);
    out
}

/// Wrap a single user message in a chat template. `plain` leaves it untouched.
/// Segmented chat-template wrapping: template markup parses control tokens,
/// the user prompt stays literal (A06). Plain template passes bytes through.
fn wrap_segments(prompt: &str, template: &str) -> Vec<(String, bool)> {
    match template.to_lowercase().as_str() {
        "chatml" | "qwen" => vec![
            ("<|im_start|>user\n".to_string(), true),
            (prompt.to_string(), false),
            ("<|im_end|>\n<|im_start|>assistant\n".to_string(), true),
        ],
        "llama2" => vec![
            ("[INST] ".to_string(), true),
            (prompt.to_string(), false),
            (" [/INST]".to_string(), true),
        ],
        "muse" | "muse-glimmer" => muse_segments("", &[("user".to_string(), prompt.to_string())], None),
        // Gemma4 canonical turn structure (from the model's bundled chat
        // template): an empty system turn carrying only the think marker,
        // then the user turn, then the model turn opener. Control tokens use
        // the inverted-bracket spelling <|turn> … <turn|> and must be atomic
        // input units — as ordinary text they are meaningless byte pieces.
        "gemma4" => vec![
            ("<|turn>system\n<|think|>\n<turn|>\n<|turn>user\n".to_string(), true),
            (prompt.to_string(), false),
            ("<turn|>\n<|turn>model\n".to_string(), true),
        ],
        _ => vec![(prompt.to_string(), false)],
    }
}

fn init_threads(threads: usize) {
    let n = if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        threads
    };
    // Microsoft’s onnxruntime-genai measured -9% on decode round time from
    // raising CPU-expert thread priority on Windows — the WDDM/IO noise on a
    // shared desktop box otherwise preempts the bandwidth-critical matvec
    // threads. Env-gated: overnight batch jobs may prefer polite priority.
    let prio = onyxine::envcfg::var("PRIO").is_ok();
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .start_handler(move |_| {
            if prio {
                #[cfg(windows)]
                unsafe {
                    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
                }
            }
        })
        .build_global();
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // Large pages are the single biggest free speedup on Windows expert-tier
    // hosts; the fallback is no longer silent — model-running commands print
    // the one-time setup hint at most once per process.
    if matches!(cli.cmd, Cmd::Generate { .. } | Cmd::Bench { .. } | Cmd::Serve { .. }) {
        onyxine::tier::hint_if_unavailable();
    }
    #[cfg(windows)]
    if matches!(cli.cmd, Cmd::Serve { .. } | Cmd::CrashTest) {
        onyxine::crashtrace::install();
    }
    match cli.cmd {
        Cmd::CrashTest => {
            println!("crashtest: writing wild pointer in 1s");
            std::thread::sleep(std::time::Duration::from_secs(1));
            unsafe { std::ptr::write_volatile(0x1usize as *mut u8, 42) };
            println!("crashtest: unexpectedly survived");
            Ok(())
        }
        Cmd::Info { model, json } => info(&model, json),
        Cmd::Passport { model, scan, repo, json } => passport_cmd(model, scan, repo, json),
        Cmd::SetupLargePages { check, force } => {
            use onyxine::tier::{large_pages_status, setup_large_pages_elevated, LargePagesStatus};
            let st = large_pages_status();
            match st {
                LargePagesStatus::Active => {
                    println!("large pages: ACTIVE — nothing to do, the RAM tier already uses them");
                    Ok(())
                }
                LargePagesStatus::Unsupported => {
                    println!("large pages: auto-setup is Windows-only; on Linux configure hugepages instead");
                    Ok(())
                }
                LargePagesStatus::GrantLaunchedRebootPending if !force => {
                    println!("large pages: grant already launched earlier but not yet active.");
                    println!("If the UAC prompt was completed — reboot (or sign out/in), the right enters the token at logon.");
                    println!("If it was cancelled — rerun with --force.");
                    Ok(())
                }
                _ if check => {
                    println!("large pages: NOT GRANTED — run `onyxine setup-large-pages` (no --check) to elevate and grant, then reboot.");
                    println!("benefit: up to 2x memory streaming bandwidth at multi-GB expert-tier footprints");
                    Ok(())
                }
                _ => {
                    let msg = setup_large_pages_elevated()?;
                    println!("{msg}");
                    Ok(())
                }
            }
        }
        Cmd::Convert { src, out } => {
            let rep = onyxine::convert::convert_dir(&src, &out)?;
            println!(
                "converted   : {} tensors, {:.2} GB payload, arch {}",
                rep.tensors_written,
                rep.bytes_written as f64 / 1e9,
                rep.arch
            );
            for w in &rep.warnings {
                println!("  warning   : {w}");
            }
            for s in &rep.skipped {
                println!("  skipped   : {s}");
            }
            println!("written     : {}", out.display());
            Ok(())
        }
        Cmd::Generate {
            model,
            prompt,
            prompt_file,
            max_tokens,
            temp,
            top_k,
            top_p,
            repeat_penalty,
            seed,
            speculative,
            no_speculative,
            draft_n,
            draft_k,
            ctx,
            threads,
            kv_int8,
            expert_cache_mb,
            prefetch,
            no_bos,
            ids,
            quiet,
            stop,
            device,
            gpu_share,
            vram_share,
            util_cap,
            chat_template,
        } => {
            init_threads(threads);
            let prompt = match prompt_file {
                Some(f) => std::fs::read_to_string(f).expect("read prompt file"),
                None => prompt,
            };
            let ids_override = ids.map(|s| {
                s.split(',')
                    .map(|t| t.trim().parse::<u32>().expect("bad token id in --ids"))
                    .collect::<Vec<u32>>()
            });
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
                    speculative: speculative || !no_speculative,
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
                ids_override,
            )
        }
        Cmd::Bench { model, prompt, tokens, ctx, threads, expert_cache_mb, prefetch, kv_int8, speculative, no_speculative, draft_n, draft_k, device, gpu_share, vram_share, util_cap, json, no_warmup, chat_template } => {
            init_threads(threads);
            bench(&model, &prompt, tokens, ctx, kv_int8, expert_cache_mb, prefetch, speculative || !no_speculative, draft_n, draft_k, &device, gpu_share, vram_share, util_cap, json, !no_warmup, &chat_template)
        }
        Cmd::Tokens { model, text, specials } => tokens(&model, &text, specials),
        Cmd::Logits { model, text, ids, device, mode, topk, full } => {
            logits_dump(&model, text, ids, &device, &mode, topk, full)
        }
        Cmd::Tune { model, prompt, tokens, ctx, device, sizes, chat_template, json } => {
            tune(&model, &prompt, tokens, ctx, &device, &sizes, &chat_template, json)
        }
        Cmd::MemoryPlan {
            model,
            ctx,
            parallel,
            kv_int8,
            prefill_chunk,
            expert_cache_mb,
            host_memory_mb,
            device,
            vram_share,
            json,
        } => memory_plan(
            &model, ctx, parallel, kv_int8, prefill_chunk, expert_cache_mb,
            host_memory_mb, &device, vram_share, json,
        ),
        Cmd::Devices => devices(),
        Cmd::Preflight { json } => preflight(json),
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
            onyxine::npu::generate(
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

#[allow(clippy::too_many_arguments)]
fn memory_plan(
    path: &PathBuf,
    ctx: usize,
    parallel: usize,
    kv_int8: bool,
    prefill_chunk: usize,
    expert_cache_mb: usize,
    host_memory_mb: usize,
    device: &str,
    vram_share: f32,
    json: bool,
) -> Result<()> {
    use onyxine::gpu::Gpu;
    let dev = onyxine::gpu::Device::parse(device)?;
    // Header/mmap only: no tensor payload is uploaded and no weight cache is built.
    let model = Model::open_device_shares(path, dev, 1.0, vram_share)?;
    let inv = onyxine::memplan::inventory_from_model(&model)?;
    let vram_budget_bytes = match model.gpu.as_ref() {
        Some(Gpu::Cuda(cu)) => Some(cu.budget_mb() as u64 * 1048576),
        _ => None,
    };
    let opts = onyxine::memplan::MemoryOptions {
        ctx,
        slots: parallel.max(1),
        prefill_chunk,
        attn_scap: None,
        kv_int8,
        expert_cache_mb,
        vram_budget_bytes,
        host_budget_bytes: if host_memory_mb > 0 {
            Some(host_memory_mb as u64 * 1048576)
        } else {
            None
        },
    };
    let p = onyxine::memplan::plan(inv, opts);
    if json {
        println!("{}", serde_json::json!({
            "model": path.display().to_string(),
            "arch": p.inventory.arch,
            "layers": p.inventory.layers,
            "embedding": p.inventory.n_embd,
            "heads": p.inventory.n_head,
            "heads_kv": p.inventory.n_head_kv,
            "head_dim": p.inventory.head_dim,
            "ffn": p.inventory.n_ff,
            "expert_ff": p.inventory.expert_ff,
            "experts": p.inventory.n_expert,
            "experts_used": p.inventory.n_expert_used,
            "vocab": p.inventory.vocab,
            "file_bytes": p.inventory.file_bytes,
            "raw_total_bytes": p.inventory.raw_total_bytes,
            "routed_expert_bytes": p.inventory.routed_expert_bytes,
            "per_expert_bytes": p.inventory.per_expert_bytes,
            "max_tensor_bytes": p.inventory.max_tensor_bytes,
            "ctx": p.options.ctx,
            "slots": p.options.slots,
            "kv_int8": p.options.kv_int8,
            "kv_per_slot_bytes": p.kv_per_slot_bytes,
            "kv_pool_bytes": p.kv_pool_bytes,
            "batch_rows": p.workspace.batch_rows,
            "workspace_activation_bytes": p.workspace.activation_bytes,
            "workspace_scores_bytes": p.workspace.scores_bytes,
            "workspace_probs_bytes": p.workspace.probs_bytes,
            "workspace_logits_bytes": p.workspace.logits_stage_bytes,
            "workspace_attn_f16_bytes": p.workspace.attention_f16_scratch_bytes,
            "workspace_total_bytes": p.workspace.total_bytes,
            "expert_hot_bytes": p.expert_hot_bytes,
            "replica_bytes": p.replica_bytes,
            "replica_q8_bytes": p.replica_q8_bytes,
            "replica_f16_bytes": p.replica_f16_bytes,
            "vram_budget_bytes": p.options.vram_budget_bytes,
            "host_budget_bytes": p.options.host_budget_bytes,
            "device_resident_estimate": p.device_resident_estimate,
            "host_estimate": p.host_estimate,
            "verdict": p.verdict.name(),
            "notes": p.notes,
        }));
    } else {
        print!("{}", onyxine::memplan::render_text(&p));
    }
    // C08 calibration: measured high-water marks persisted beside the model
    // by past generations (`<model>.gguf.peak`, one line per configuration:
    // `ctx slots kv_int8 chunk highwater_bytes planned_bytes`). Exact-config
    // matches are compared against this plan; other entries are informational.
    {
        let mut side = path.clone();
        let ext = side
            .extension()
            .map(|e| format!("{}.peak", e.to_string_lossy()))
            .unwrap_or_else(|| "peak".to_string());
        side.set_extension(ext);
        if let Ok(txt) = std::fs::read_to_string(&side) {
            let mut exact = Vec::new();
            let mut other = 0usize;
            for line in txt.lines() {
                let f: Vec<&str> = line.split_whitespace().collect();
                if f.len() != 6 {
                    continue;
                }
                let (c, s, k, ch) = (
                    f[0].parse::<usize>().unwrap_or(0),
                    f[1].parse::<usize>().unwrap_or(0),
                    f[2] == "1",
                    f[3].parse::<usize>().unwrap_or(0),
                );
                let (hw, pl) = (
                    f[4].parse::<u64>().unwrap_or(0),
                    f[5].parse::<u64>().unwrap_or(1),
                );
                if c == ctx && s == parallel.max(1) && k == kv_int8 && ch == prefill_chunk {
                    exact.push((c, s, ch, hw, pl));
                } else {
                    other += 1;
                }
            }
            for (c, s, ch, hw, pl) in &exact {
                let ratio = *hw as f64 / (*pl).max(1) as f64;
                println!(
                    "measured   : ctx {} slots {} chunk {} highwater {:.2} GiB vs then-planned {:.2} GiB (ratio {:.2}); current plan {:.2} GiB",
                    c, s, ch,
                    *hw as f64 / 1073741824.0,
                    *pl as f64 / 1073741824.0,
                    ratio,
                    p.device_resident_estimate as f64 / 1073741824.0,
                );
            }
            if other > 0 {
                println!("measured   : {} entries for other configurations in {}", other, side.display());
            }
        }
    }
    Ok(())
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

// ---------------------------------------------------------------------------
// passport — C09 artifact inspection without weight loading
// ---------------------------------------------------------------------------

fn passport_local_depth(root: &std::path::Path, depth: usize) -> Result<onyxine::passport::Passport> {
    use onyxine::passport as tp;
    let files = tp::scan_dir_files(root, depth)?;
    let mut p = tp::resolve_kit(&root.display().to_string(), &files, None, None, vec![]);
    // Cross-validate GGUF split headers for every variant that has gguf parts.
    let mut checks = Vec::new();
    for v in &mut p.variants {
        let first = v.files.first().map(|f| f.name.to_ascii_lowercase()).unwrap_or_default();
        let is_gguf = first.ends_with(".gguf") || first.ends_with(".gguf_file");
        if is_gguf {
            tp::cross_validate_gguf(root, v, &mut checks);
        } else if v.compat.is_none() {
            // Non-GGUF weight formats: the engine has no execution path for
            // them today (W0 plans minimal safetensors). Say so honestly
            // instead of leaving the verdict ambiguous.
            let mut rep = onyxine::recipe::CompatReport::default();
            rep.structural.push(format!(
                "{} weights: execution not implemented — the engine runs GGUF only (inspection/validation still applies)",
                if first.ends_with(".safetensors") { "safetensors" } else { "non-gguf" }
            ));
            v.compat = Some(rep);
        }
    }
    p.header_checks = checks;
    p.gguf_arch = p.variants.iter().find_map(|v| v.gguf_arch.clone());
    Ok(p)
}

fn print_passport(p: &onyxine::passport::Passport) {
    use onyxine::passport::VariantStatus;
    println!("source      : {}", p.source);
    if let Some(r) = &p.revision {
        println!("revision    : {r}");
    }
    if let Some(t) = &p.config_model_type {
        println!("model_type  : {t}  {:?}", p.config_architectures);
    }
    if let Some(a) = &p.gguf_arch {
        println!("gguf arch   : {a}");
    }
    println!("variants    : {}", p.variants.len());
    for v in &p.variants {
        let st = match v.status {
            VariantStatus::Complete => "complete",
            VariantStatus::Incomplete => "INCOMPLETE",
            VariantStatus::Rejected => "REJECTED",
        };
        let renamed = if v.renamed_layout { "  [renamed .gguf_file layout]" } else { "" };
        let arch = v.gguf_arch.as_deref().unwrap_or("-");
        let dtypes = if v.dtypes.is_empty() { String::new() } else { format!("  [{}]", v.dtypes.join(",")) };
        let run = match &v.compat {
            Some(c) if c.runnable() => "run:YES",
            Some(_) => "run:NO ",
            None => "run:?  ",
        };
        println!(
            "  {:52} {:10} {:8.2} GB  parts {}  {:10}{}{} {}",
            v.key,
            st,
            v.total_bytes as f64 / 1e9,
            v.files.len(),
            arch,
            dtypes,
            renamed,
            run
        );
        if let Some(c) = &v.compat {
            if let Some(fb) = c.first_blocker() {
                println!("      blocker: {fb}");
            }
        }
        for r in &v.reasons {
            println!("      ! {r}");
        }
    }
    if !p.mmproj.is_empty() {
        println!("mmproj      : {}", p.mmproj.iter().map(|f| f.name.as_str()).collect::<Vec<_>>().join(", "));
    }
    if !p.drafts.is_empty() {
        println!("drafts      : {} (never offered as base)", p.drafts.len());
    }
    if !p.adapters.is_empty() {
        println!("adapters    : {}", p.adapters.len());
    }
    for c in &p.header_checks {
        println!("header      : {c}");
    }
    if p.blockers.is_empty() {
        let complete = p.variants.iter().filter(|v| v.status == VariantStatus::Complete).count();
        let runnable = p
            .variants
            .iter()
            .filter(|v| v.status == VariantStatus::Complete && v.compat.as_ref().map(|c| c.runnable()).unwrap_or(false))
            .count();
        let unknown = p
            .variants
            .iter()
            .filter(|v| v.status == VariantStatus::Complete && v.compat.is_none())
            .count();
        if runnable > 0 {
            println!("status      : {runnable} runnable variant(s) — execution rules pass (semantics not reference-verified)");
        } else if complete > 0 && unknown == complete {
            println!("status      : complete variant(s) present, compat unknown (inspection only — not a correctness verdict)");
        } else if complete > 0 {
            println!("status      : {complete} complete variant(s) but NONE runnable in this engine — see blockers above");
        }
    } else {
        for b in &p.blockers {
            println!("BLOCKED     : {b}");
        }
    }
}

/// Hub inspection never hard-fails into a crash: inaccessible repos
/// (renamed, gated-without-auth, deleted — 401/404) are exactly the audit
/// result the caller needs, so they surface as a passport blocker.
fn passport_hub(repo: &str) -> onyxine::passport::Passport {
    let h = match onyxine::hub::fetch_repo(repo) {
        Ok(h) => h,
        Err(e) => {
            let mut p = onyxine::passport::resolve_kit(repo, &[], None, None, vec![]);
            p.blockers.clear();
            p.blockers.push(format!("hub fetch failed — {e}"));
            return p;
        }
    };
    let mut p = onyxine::passport::resolve_kit(
        repo,
        &h.files,
        Some(h.revision.clone()),
        h.config_model_type.clone(),
        h.config_architectures.clone(),
    );
    if h.gated {
        p.header_checks.push("repo is gated — license acceptance required before download".into());
    }
    if let Some(a) = &h.gguf_arch {
        p.gguf_arch = Some(a.clone());
    }
    // Safetensors kits: validate index coverage and spot-probe one shard
    // header. Two small range reads at most — never weight bytes.
    if h.files.iter().any(|f| f.name.ends_with(".safetensors")) {
        let checks = onyxine::hub::validate_safetensors_kit(repo, &h.revision, &h.files);
        p.header_checks.extend(checks);
    }
    p
}

fn passport_cmd(
    model: Option<PathBuf>,
    scan: Option<PathBuf>,
    repo: Option<String>,
    as_json: bool,
) -> Result<()> {
    let mut passports = Vec::new();
    if let Some(repo) = &repo {
        passports.push(passport_hub(repo));
    }
    if let Some(m) = &model {
        let root = if m.is_dir() { m.clone() } else {
            m.parent().map(|x| x.to_path_buf()).unwrap_or_else(|| PathBuf::from("."))
        };
        passports.push(passport_local_depth(&root, 3)?);
    }
    if let Some(s) = &scan {
        // Loose files at the scan root form their own kit (depth 1 = no
        // recursion into the kit subdirectories).
        let root_files = onyxine::passport::scan_dir_files(s, 1)?;
        if root_files.iter().any(|f| {
            matches!(
                onyxine::passport::classify_role(&f.name),
                onyxine::passport::FileRole::Weight | onyxine::passport::FileRole::WeightRenamed
            )
        }) {
            passports.push(passport_local_depth(s, 1)?);
        }
        for ent in std::fs::read_dir(s)?.flatten() {
            let p = ent.path();
            if p.is_dir() {
                match passport_local_depth(&p, 3) {
                    Ok(pp) => passports.push(pp),
                    Err(e) => eprintln!("{}: scan failed — {e}", p.display()),
                }
            }
        }
    }
    if passports.is_empty() {
        anyhow::bail!("nothing to inspect — pass --model, --scan or --repo");
    }
    if as_json {
        println!("{}", serde_json::to_string_pretty(&passports)?);
    } else {
        for p in &passports {
            print_passport(p);
            println!();
        }
    }
    Ok(())
}

/// Quick architecture probe — decide the engine before committing to the
/// classic model loader.
fn gguf_arch(path: &PathBuf) -> Option<String> {
    let g = Gguf::open(path).ok()?;
    g.get_str("general.architecture").map(|s| s.to_string())
}

/// qwen4exp generation path: hybrid GDN/QSA forward through the reference
/// engine. Prefill is a loop of decode steps (correctness first); timing
/// reports prefill and decode separately, same as the classic engine.
#[allow(clippy::too_many_arguments)]
fn append_q4_tap_records(
    eng: &onyxine::qwen4exp::Q4Exp,
    tokens: &[u32],
    start_pos: usize,
    recs: &mut Vec<u8>,
) -> bool {
    let Some(taps) = eng.dflash_taps(tokens.len()) else {
        return false;
    };
    let width = 5 * eng.cfg.n_embd;
    if taps.len() != tokens.len() * width {
        return false;
    }
    for (i, &tok) in tokens.iter().enumerate() {
        recs.extend_from_slice(&((start_pos + i) as i32).to_le_bytes());
        recs.extend_from_slice(&(tok as i32).to_le_bytes());
        let row = &taps[i * width..(i + 1) * width];
        let bytes = unsafe {
            std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * 4)
        };
        recs.extend_from_slice(bytes);
    }
    true
}

fn generate_qwen4exp(
    path: &PathBuf,
    prompt: &str,
    params: GenParams,
    bos: bool,
    quiet: bool,
    chat_template: &str,
    ids_override: Option<Vec<u32>>,
) -> Result<()> {
    use onyxine::qwen4exp::{Q4Exp, Q4State};
    use onyxine::sample::Sampler;

    let t0 = std::time::Instant::now();
    let eng = std::sync::Arc::new(Q4Exp::load(path).context("loading qwen4exp model")?);
    let gg = Gguf::open(path)?;
    let tok = Tokenizer::from_gguf(&gg)?;
    let mut ids = match ids_override {
        Some(v) => v,
        None => {
            let segments = wrap_segments(prompt, chat_template);
            let mut ids = tok.encode_segments(&segments);
            if bos {
                if let Some(b) = gg.get_u64("tokenizer.ggml.bos_token_id") {
                    ids.insert(0, b as u32);
                }
            }
            ids
        }
    };
    if ids.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }
    eprintln!(
        "[*] {} | qwen4exp reference engine | prompt {} tok | load {:.1}s",
        path.display(),
        ids.len(),
        t0.elapsed().as_secs_f64()
    );
    if !quiet {
        print!("{}", prompt);
        std::io::stdout().flush().ok();
    }

    let mut st = Q4State::new(&eng.cfg);
    let mut sampler = Sampler::new(params.seed);
    let mut pending: Vec<u8> = Vec::new();
    let mut recent: Vec<u32> = Vec::new();

    let tapdump_path = onyxine::envcfg::var_os("Q4_TAPDUMP");
    let mut tap_recs: Vec<u8> = Vec::new();
    let mut tap_pos = 0usize;
    let mut tap_missing = 0usize;

    // Native DFlash drafting is initialized before prefill because the prompt
    // itself must be committed into the draft model's K/V rings while the
    // windowed prefill captures target hidden taps.
    let draft_mode = onyxine::envcfg::var("Q4_SPECDRAFT").unwrap_or_else(|_| "ngram".into());
    let native_dflash = onyxine::envcfg::var_os("Q4_SPEC").is_some() && draft_mode == "dflash";
    let dflash: Option<onyxine::dflash2::Dflash2> = if native_dflash {
        let base = path.parent().unwrap_or_else(|| std::path::Path::new("."));
        let st_path = onyxine::envcfg::var("Q4_DFLASH_ST")
            .map(PathBuf::from)
            .unwrap_or_else(|_| base.join("dflash2.safetensors"));
        let cfg_path = onyxine::envcfg::var("Q4_DFLASH_CFG")
            .map(PathBuf::from)
            .unwrap_or_else(|_| base.join("dflash2-config.json"));
        let dfcfg = onyxine::dflash2::DflashConfig::load(&cfg_path)
            .with_context(|| format!("loading DFlash2 config {}", cfg_path.display()))?;
        let mask_embed = eng.token_embedding_row(dfcfg.mask_token)?;
        let (cu, head_ptr, head_rows, _head_cols) = eng
            .dflash_head_device()
            .context("DFlash2 requires the CUDA output-head device copy")?;
        let t_df = std::time::Instant::now();
        let df = onyxine::dflash2::Dflash2::load(
            cu,
            &st_path,
            &cfg_path,
            head_ptr,
            head_rows,
            mask_embed,
        )
        .with_context(|| format!("loading native DFlash2 drafter {}", st_path.display()))?;
        eprintln!(
            "[spec] native DFlash2 loaded in {:.1}s ({} layers, block {})",
            t_df.elapsed().as_secs_f32(),
            df.cfg.layers,
            df.cfg.block
        );
        Some(df)
    } else {
        None
    };

    // prefill: decode-step recursion over the prompt; the last prompt token's
    // logits produce the first generated token. ONYXINE_Q4_WIN=1 switches
    // to chunked windowed prefill (window size ONYXINE_Q4_WINN, default 4)
    // — Phase A of docs/WINDOWED-FORWARD-DESIGN.md; I1 is a sequential
    // fallback internally, batched increments land behind the same interface.
    let t_prefill = std::time::Instant::now();
    let mut logits = Vec::new();
    let win_n: usize = onyxine::envcfg::var("Q4_WINN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4)
        .clamp(1, 4); // hc_upmix_win register cap: npos <= 4
    if (onyxine::envcfg::var_os("Q4_WIN").is_some() || dflash.is_some()) && ids.len() > 1 {
        let mut it = ids.as_slice();
        // the final chunk is shrunk so the LAST prompt token is always the
        // last position of its window — its logits seed generation
        while !it.is_empty() {
            let n = it.len().min(win_n);
            let (head, tail) = it.split_at(n);
            let pos0_chunk = st.pos;
            let batch = eng.forward_win(&mut st, head)?;
            if let Some(df) = dflash.as_ref() {
                let taps = eng
                    .dflash_taps(head.len())
                    .context("DFlash2 tap capture unavailable for prefill chunk")?;
                df.commit(&taps, pos0_chunk, head.len())?;
            }
            if tapdump_path.is_some() {
                if !append_q4_tap_records(&eng, head, tap_pos, &mut tap_recs) {
                    tap_missing += head.len();
                }
                tap_pos += head.len();
            }
            logits = batch.into_iter().last().unwrap_or_default();
            it = tail;
        }
    } else {
        for &t in &ids {
            logits = eng.forward(&mut st, t)?;
        }
    }
    let prefill_ms = t_prefill.elapsed().as_millis();

    // ---- oracle windowed-decode measurement (ONYXINE_Q4_ORACLE=idsfile) ----
    // Teacher-forces reference ids through forward_win in windows of k+1 rows:
    // measures per-window wall cost and per-depth oracle acceptance (windowed
    // numerics exactness) with NO rollback machinery — inputs are always the
    // reference tokens, so states always track reference positions. The
    // throughput estimate credits each window with what a real verify loop
    // would commit (first-mismatch depth + 1 correction token).
    if let Some(opath) = onyxine::envcfg::var_os("Q4_ORACLE") {
        let text = std::fs::read_to_string(&opath)
            .map_err(|e| anyhow::anyhow!("oracle ids {}: {}", opath.to_string_lossy(), e))?;
        let refids: Vec<u32> = text
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect();
        let k: usize = onyxine::envcfg::var("Q4_ORACLEK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        let argmax = |lg: &[f32]| -> u32 {
            let mut bi = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in lg.iter().enumerate() {
                if v > bv {
                    bv = v;
                    bi = i;
                }
            }
            bi as u32
        };
        let first = argmax(&logits);
        if refids.is_empty() {
            anyhow::bail!("oracle file has no ids");
        }
        eprintln!(
            "[oracle] ref {} ids, k{} | first-token match: {} ({} vs {})",
            refids.len(),
            k,
            first == refids[0],
            first,
            refids[0]
        );
        let target = refids.len().min(params.max_tokens);
        let mut gpos = 0usize; // next unconsumed generation index
        let mut nwin = 0u64;
        let mut rows_tot = 0u64;
        let mut credit = 0u64; // tokens a real verify loop would have committed
        let mut depth_ok = [0u64; 9];
        let mut depth_n = [0u64; 9];
        let mut depth_firstbad = [usize::MAX; 9];
        let mut win_ms: Vec<f32> = Vec::new();
        let t_all = std::time::Instant::now();
        while gpos + 1 < target {
            let w = (1 + k).min(target - gpos);
            let window: Vec<u32> = refids[gpos..gpos + w].to_vec();
            let t_w = std::time::Instant::now();
            let batch = eng.forward_win(&mut st, &window)?;
            if tapdump_path.is_some() {
                if !append_q4_tap_records(&eng, &window, tap_pos, &mut tap_recs) {
                    tap_missing += window.len();
                }
                tap_pos += window.len();
            }
            if batch.len() != w || batch.iter().any(|lg| lg.is_empty()) {
                anyhow::bail!("oracle requires non-empty logits for every window row");
            }
            let ms = t_w.elapsed().as_secs_f32() * 1000.0;
            win_ms.push(ms);
            rows_tot += w as u64;
            nwin += 1;
            // acceptance walk: row j's logits predict refids[gpos+j+1]
            let mut streak = 0usize;
            for j in 0..w.saturating_sub(1) {
                let want = refids[gpos + j + 1];
                let got = argmax(&batch[j]);
                if j < 8 {
                    depth_n[j] += 1;
                    if got == want {
                        depth_ok[j] += 1;
                    }
                }
                if got != want {
                    if j < 8 && depth_firstbad[j] == usize::MAX {
                        depth_firstbad[j] = gpos + j + 1;
                    }
                    break;
                }
                streak += 1;
            }
            credit += (streak + 1).min(w) as u64;
            gpos += w;
        }
        let wall = t_all.elapsed().as_secs_f32() * 1000.0;
        let mean_win = if win_ms.is_empty() { 0.0 } else { win_ms.iter().sum::<f32>() / win_ms.len() as f32 };
        eprintln!(
            "[oracle] windows {} rows {} wall {:.0}ms | mean-win {:.2}ms rows/win {:.2} | credit {} tokens -> eff {:.2} tok/s | pos-rate {:.2} ms/pos",
            nwin,
            rows_tot,
            wall,
            mean_win,
            rows_tot as f64 / nwin.max(1) as f64,
            credit,
            credit as f64 / (wall as f64 / 1000.0).max(1e-9),
            wall as f64 / rows_tot.max(1) as f64
        );
        let mut accs = String::new();
        for j in 0..8 {
            if depth_n[j] > 0 {
                accs.push_str(&format!(" d{}:{:.1}%", j, depth_ok[j] as f64 / depth_n[j] as f64 * 100.0));
            }
        }
        eprintln!("[oracle] accept-by-depth:{}", accs);
        let mut firstbad = String::new();
        for j in 0..8 {
            if depth_firstbad[j] != usize::MAX {
                firstbad.push_str(&format!(" d{}@{}", j, depth_firstbad[j]));
            }
        }
        if !firstbad.is_empty() {
            eprintln!("[oracle] first-mismatch-by-depth:{}", firstbad);
        }
        if let Some(path) = tapdump_path.as_ref() {
            if tap_missing != 0 {
                anyhow::bail!("tapdump incomplete: {tap_missing} rows missing (windowed device path required)");
            }
            let width = 5 * eng.cfg.n_embd;
            let rec_bytes = 8 + width * 4;
            if tap_recs.len() % rec_bytes != 0 {
                anyhow::bail!("tapdump record bytes misaligned");
            }
            let layers = [19i32, 23, 27, 31, 35];
            let mut out = Vec::with_capacity(16 + layers.len() * 4 + tap_recs.len());
            out.extend_from_slice(&0x50415453i32.to_le_bytes()); // "STAP"
            out.extend_from_slice(&1i32.to_le_bytes());
            out.extend_from_slice(&(eng.cfg.n_embd as i32).to_le_bytes());
            out.extend_from_slice(&(layers.len() as i32).to_le_bytes());
            for l in layers {
                out.extend_from_slice(&l.to_le_bytes());
            }
            out.extend_from_slice(&tap_recs);
            std::fs::write(path, &out)
                .map_err(|e| anyhow::anyhow!("write tapdump {}: {}", path.to_string_lossy(), e))?;
            eprintln!("[tapdump] {} rows -> {}", tap_recs.len() / rec_bytes, path.to_string_lossy());
        }
        return Ok(());
    }

    // ---- speculative windowed decode (ONYXINE_Q4_SPEC=1) ----
    // Loop invariant: x0 is committed but NOT yet forwarded. Each round
    // drafts k tokens, forwards the window [x0, d1..dk] in one shot, walks
    // acceptance with exact sequential greedy semantics (repeat-penalty
    // context evolves with committed tokens), then rolls cross-position
    // state back to the accepted prefix. Correctness is invariant under
    // draft quality: verification is exact, so output must be bitwise
    // identical for ANY draft source — drafts only affect speed.
    if onyxine::envcfg::var_os("Q4_SPEC").is_some() {
        if params.temperature > 0.0 {
            anyhow::bail!("speculative decode: greedy only (temp 0) in this slice");
        }
        let cap = eng.spec_rollback_cap();
        if cap < 2 {
            anyhow::bail!("speculative decode unavailable: rollback snapshots not allocated");
        }
        let maxk = (cap - 1).min(7);
        let k: usize = onyxine::envcfg::var("Q4_SPECK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3)
            .clamp(1, maxk);
        if cap < k + 1 {
            anyhow::bail!("speculative decode unavailable: rollback snapshot cap {} < npos {}", cap, k + 1);
        }
        if eng.prepare_ple_dev_decode(&mut st)? {
            eprintln!("[spec] device-PLE windowed decode enabled");
        }
        let filedraft: Vec<u32> = if let Some(fp) = draft_mode.strip_prefix("file:") {
            std::fs::read_to_string(fp)
                .unwrap_or_default()
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect()
        } else {
            Vec::new()
        };
        let mut rngstate: u64 = 0x9e3779b97f4a7c15;
        let mut nextrand = move || -> u32 {
            rngstate ^= rngstate << 13;
            rngstate ^= rngstate >> 7;
            rngstate ^= rngstate << 17;
            (rngstate % 248320u64) as u32
        };
        // ngram suffix drafting: longest-match continuation of the committed
        // stream, chained along the same occurrence
        let ngram_draft = |hist: &[u32], k: usize| -> Vec<u32> {
            let nmax = 8usize;
            if hist.len() < 4 {
                return Vec::new();
            }
            for n in (2..=nmax.min(hist.len() / 2)).rev() {
                let suffix = &hist[hist.len() - n..];
                for i in (0..hist.len() - n).rev() {
                    if &hist[i..i + n] == suffix {
                        let mut out = Vec::new();
                        let mut j = i + n;
                        while out.len() < k && j < hist.len() {
                            out.push(hist[j]);
                            j += 1;
                        }
                        if !out.is_empty() {
                            return out;
                        }
                    }
                }
            }
            Vec::new()
        };
        let mut generated = 0usize;
        let mut decode_ms = 0f32;
        let mut per_tok_ms: Vec<f32> = Vec::new();
        let stop_bytes: Vec<Vec<u8>> = params
            .stop
            .iter()
            .map(|s| s.clone().into_bytes())
            .collect();
        let mut out_bytes: Vec<u8> = Vec::new();
        let mut pending: Vec<u8> = Vec::new();
        let mut rows_tot = 0u64;
        let mut wins_tot = 0u64;
        let mut depth_hist = [0u64; 8];
        let specprof = onyxine::envcfg::var_os("Q4_SPECPROF").is_some();
        let mut prof_fwd = 0f32;
        let mut prof_draft = 0f32;
        let mut prof_embed = 0f32;
        let mut prof_dfcall = 0f32;
        let mut prof_commit = 0f32;
        let dflashprof = onyxine::envcfg::var_os("Q4_DFLASHPROF").is_some();
        let mut dfprof_sum = onyxine::dflash2::DraftProfile::default();
        let mut draft_times: Vec<f32> = Vec::new();
        let mut fwd_times: Vec<f32> = Vec::new();
        let mut prof_sample = 0f32;
        let mut prof_rollback = 0f32;
        let mut prof_emit = 0f32;
        let mut roundlog = onyxine::envcfg::var_os("Q4_ROUNDCSV").and_then(|path| {
            use std::io::Write as _;
            std::fs::File::create(path).ok().and_then(|mut f| {
                writeln!(f, "win,pos0,npos,keep,total_ms,fwd_ms,draft_ms,hits_delta,misses_delta")
                    .ok()
                    .map(|_| f)
            })
        });
        let (mut last_hits, mut last_misses) = eng
            .expv_stats()
            .map(|(h, m, _)| (h, m))
            .unwrap_or((0, 0));
        let mut x0 = onyxine::sample::greedy(&logits, &params, &recent);
        if tok.is_stop(x0) {
            return Ok(());
        }
        let piece = tok.decode_bytes(&[x0]);
        out_bytes.extend_from_slice(&piece);
        emit_utf8(&mut pending, &piece);
        recent.push(x0);
        generated += 1;
        if let Some(path) = onyxine::envcfg::var_os("Q4_TOKDUMP") {
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                let _ = writeln!(f, "{}", x0);
            }
        }
        if stop_bytes.iter().any(|s| {
            !s.is_empty() && out_bytes.len() >= s.len() && out_bytes.ends_with(s)
        }) {
            if !pending.is_empty() {
                print!("{}", String::from_utf8_lossy(&pending));
            }
            std::io::stdout().flush().ok();
            println!();
            return Ok(());
        }
        while generated < params.max_tokens {
            let t_step = std::time::Instant::now();
            let mut hist: Vec<u32> = st.tokens.clone();
            hist.push(x0);
            let t_draft = std::time::Instant::now();
            let drafts: Vec<u32> = if !filedraft.is_empty() {
                // committed stream so far = recent (generated only); x0 is
                // the last committed. drafts are the next k reference ids
                let c = recent.len();
                let mut d: Vec<u32> = (0..k)
                    .map(|i| filedraft.get(c + i).copied().unwrap_or(x0))
                    .collect();
                d.truncate(k);
                d
            } else {
                match draft_mode.as_str() {
                "dflash" => {
                    let df = dflash.as_ref().expect("native dflash initialized before prefill");
                    let t_emb = std::time::Instant::now();
                    let emb = eng.token_embedding_row(x0)?;
                    prof_embed += t_emb.elapsed().as_secs_f32() * 1000.0;
                    let t_df = std::time::Instant::now();
                    let (mut d, dp) = if dflashprof {
                        let (d, p) = df.draft_profile(x0, &emb, st.pos)?;
                        (d, Some(p))
                    } else {
                        (df.draft(x0, &emb, st.pos)?, None)
                    };
                    prof_dfcall += t_df.elapsed().as_secs_f32() * 1000.0;
                    if let Some(p) = dp {
                        if dfprof_sum.layer_ms.len() != p.layer_ms.len() {
                            dfprof_sum.layer_ms = vec![0.0; p.layer_ms.len()];
                        }
                        for (a, b) in dfprof_sum.layer_ms.iter_mut().zip(&p.layer_ms) {
                            *a += *b;
                        }
                        dfprof_sum.tail_pre_head_ms += p.tail_pre_head_ms;
                        dfprof_sum.head_ms += p.head_ms;
                        dfprof_sum.topk_ms += p.topk_ms;
                        dfprof_sum.selector_host_ms += p.selector_host_ms;
                    }
                    d.truncate(k);
                    while d.len() < k {
                        d.push(x0);
                    }
                    d
                }
                "random" => (0..k).map(|_| nextrand()).collect(),
                _ => {
                    let mut d = ngram_draft(&hist, k);
                    while d.len() < k {
                        d.push(x0);
                    }
                    d.truncate(k);
                    d
                }
                }
            };
            let mut draft_ms_round = 0f32;
            if draft_mode == "dflash" {
                let ms = t_draft.elapsed().as_secs_f32() * 1000.0;
                draft_ms_round = ms;
                prof_draft += ms;
                draft_times.push(ms);
            }
            let mut window: Vec<u32> = Vec::with_capacity(k + 1);
            window.push(x0);
            window.extend_from_slice(&drafts);
            let pos0 = st.pos;
            let npos = window.len();
            let t_fwd = std::time::Instant::now();
            let batch = eng.forward_win(&mut st, &window)?;
            let fwd_ms = t_fwd.elapsed().as_secs_f32() * 1000.0;
            prof_fwd += fwd_ms;
            fwd_times.push(fwd_ms);
            if batch.len() != npos || batch.iter().any(|lg| lg.is_empty()) {
                anyhow::bail!("speculative decode requires non-empty logits for every window row");
            }
            rows_tot += npos as u64;
            wins_tot += 1;
            // acceptance walk — exact sequential greedy semantics: the
            // repeat-penalty context is the committed stream plus whatever
            // this walk has already committed
            let t_sample = std::time::Instant::now();
            let mut committed_new: Vec<u32> = Vec::with_capacity(k + 1);
            for i in 0..npos {
                let mut ctx: Vec<u32> = recent.clone();
                ctx.extend_from_slice(&committed_new);
                let v = onyxine::sample::greedy(&batch[i], &params, &ctx);
                committed_new.push(v);
                if i + 1 < npos && v != window[i + 1] {
                    break;
                }
            }
            prof_sample += t_sample.elapsed().as_secs_f32() * 1000.0;
            let keep = committed_new.len();
            depth_hist[(keep - 1).min(7)] += 1;
            if draft_mode == "dflash" {
                if let Some(path) = onyxine::envcfg::var_os("Q4_DFLASHTRACE") {
                    use std::io::Write as _;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                        let ds = drafts.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
                        let _ = writeln!(f, "{} {} {} {}", pos0, x0, ds, keep);
                    }
                }
            }
            let t_commit = std::time::Instant::now();
            if let Some(df) = dflash.as_ref() {
                let taps = eng
                    .dflash_taps(keep)
                    .context("DFlash2 tap capture unavailable for speculative window")?;
                if let Some(path) = onyxine::envcfg::var_os("Q4_DFTAPDUMP") {
                    use std::io::Write as _;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                        let width = 5 * eng.cfg.n_embd;
                        for i in 0..keep {
                            let _ = f.write_all(&((pos0 + i) as i32).to_le_bytes());
                            let _ = f.write_all(&(window[i] as i32).to_le_bytes());
                            let row = &taps[i * width..(i + 1) * width];
                            let bytes = unsafe {
                                std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * 4)
                            };
                            let _ = f.write_all(bytes);
                        }
                    }
                }
                df.commit(&taps, pos0, keep)?;
                prof_commit += t_commit.elapsed().as_secs_f32() * 1000.0;
            }
            let t_rb = std::time::Instant::now();
            if keep < npos {
                eng.spec_rollback(&mut st, pos0, npos, keep)?;
            }
            prof_rollback += t_rb.elapsed().as_secs_f32() * 1000.0;
            let t_emit = std::time::Instant::now();
            let mut stopnow = false;
            for &t in &committed_new {
                if tok.is_stop(t) {
                    stopnow = true;
                    break;
                }
                let piece = tok.decode_bytes(&[t]);
                out_bytes.extend_from_slice(&piece);
                emit_utf8(&mut pending, &piece);
                if stop_bytes.iter().any(|s| {
                    !s.is_empty() && out_bytes.len() >= s.len() && out_bytes.ends_with(s)
                }) {
                    stopnow = true;
                }
                recent.push(t);
                generated += 1;
                if let Some(path) = onyxine::envcfg::var_os("Q4_TOKDUMP") {
                    use std::io::Write as _;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                        let _ = writeln!(f, "{}", t);
                    }
                }
                if generated >= params.max_tokens {
                    break;
                }
            }
            prof_emit += t_emit.elapsed().as_secs_f32() * 1000.0;
            x0 = *committed_new.last().unwrap();
            let ms = t_step.elapsed().as_secs_f32() * 1000.0;
            if let Some(f) = roundlog.as_mut() {
                use std::io::Write as _;
                let (hd, md) = if let Some((h, m, _)) = eng.expv_stats() {
                    let out = (h.saturating_sub(last_hits), m.saturating_sub(last_misses));
                    last_hits = h;
                    last_misses = m;
                    out
                } else {
                    (0, 0)
                };
                let _ = writeln!(
                    f,
                    "{},{},{},{},{:.3},{:.3},{:.3},{},{}",
                    wins_tot, pos0, npos, keep, ms, fwd_ms, draft_ms_round, hd, md
                );
            }
            decode_ms += ms;
            per_tok_ms.push(ms / committed_new.len() as f32);
            if stopnow {
                break;
            }
        }
        if !pending.is_empty() {
            print!("{}", String::from_utf8_lossy(&pending));
        }
        std::io::stdout().flush().ok();
        println!();
        eprintln!(
            "[+] {} tokens | prefill {} tok in {:.1}s ({:.2} tok/s) | decode {:.2} tok/s ({:.1} ms/tok)",
            generated,
            ids.len(),
            prefill_ms as f64 / 1000.0,
            ids.len() as f64 / (prefill_ms as f64 / 1000.0).max(1e-9),
            generated.max(1) as f64 / (decode_ms as f64 / 1000.0).max(1e-9),
            decode_ms / generated.max(1) as f32
        );
        // The initial x0 is sampled from prefill logits and never passes
        // through a verify window; exclude it from window economics.
        let verified = generated.saturating_sub(1);
        let acc_len = verified as f64 / wins_tot.max(1) as f64;
        let mut dh = String::new();
        for d in 0..8 {
            if depth_hist[d] > 0 {
                dh.push_str(&format!(" keep{}:{}", d + 1, depth_hist[d]));
            }
        }
        eprintln!(
            "[spec] windows {} rows {} | accept-len {:.2} tok/win | committed-per-row {:.3} |{}",
            wins_tot,
            rows_tot,
            acc_len,
            verified.max(1) as f64 / rows_tot.max(1) as f64,
            dh
        );
        if let Some((h, m, mb)) = eng.expv_stats() {
            let rate = h as f64 / (h + m).max(1) as f64 * 100.0;
            eprintln!("[qwen4exp] expert cache: {h} hits {m} misses ({rate:.1}% hit) resident {mb} MB");
        }
        if specprof {
            let tot = (prof_fwd + prof_draft + prof_commit + prof_sample + prof_rollback + prof_emit).max(1e-6);
            eprintln!(
                "[specprof] fwd {:.1}ms ({:.1}%) draft {:.1}ms ({:.1}%) commit {:.1}ms ({:.1}%) sample {:.1}ms ({:.1}%) rollback {:.1}ms ({:.1}%) emit {:.1}ms ({:.1}%)",
                prof_fwd, prof_fwd / tot * 100.0,
                prof_draft, prof_draft / tot * 100.0,
                prof_commit, prof_commit / tot * 100.0,
                prof_sample, prof_sample / tot * 100.0,
                prof_rollback, prof_rollback / tot * 100.0,
                prof_emit, prof_emit / tot * 100.0
            );
        }
        if dflashprof && draft_mode == "dflash" {
            fn pct_sorted(v: &[f32], q: f32) -> f32 {
                if v.is_empty() {
                    return 0.0;
                }
                let mut a = v.to_vec();
                a.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
                let idx = ((a.len() - 1) as f32 * q).round() as usize;
                a[idx]
            }
            let w = wins_tot.max(1) as f32;
            eprintln!(
                "[dflashprof] wall mean {:.3} p50 {:.3} p90 {:.3} max {:.3} ms/round; fwd mean {:.3} p50 {:.3} p90 {:.3} max {:.3} ms/win; embed {:.3} call {:.3} | gpu layers {:?} tail_pre_head {:.3} head {:.3} topk {:.3} selector_host {:.3}",
                prof_draft / w,
                pct_sorted(&draft_times, 0.50),
                pct_sorted(&draft_times, 0.90),
                draft_times.iter().copied().fold(0f32, f32::max),
                prof_fwd / w,
                pct_sorted(&fwd_times, 0.50),
                pct_sorted(&fwd_times, 0.90),
                fwd_times.iter().copied().fold(0f32, f32::max),
                prof_embed / w,
                prof_dfcall / w,
                dfprof_sum.layer_ms.iter().map(|x| x / w).collect::<Vec<_>>(),
                dfprof_sum.tail_pre_head_ms / w,
                dfprof_sum.head_ms / w,
                dfprof_sum.topk_ms / w,
                dfprof_sum.selector_host_ms / w
            );
        }
        return Ok(());
    }

    let mut generated = 0usize;
    let mut decode_ms = 0f32;
    let mut token_ms: Vec<f32> = Vec::new();
    let stop_bytes: Vec<Vec<u8>> = params
        .stop
        .iter()
        .map(|s| s.clone().into_bytes())
        .collect();
    let mut out_bytes: Vec<u8> = Vec::new();
    let mut tokcsv = onyxine::envcfg::var_os("Q4_TOKCSV").and_then(|path| {
        use std::io::Write as _;
        std::fs::File::create(path).ok().and_then(|mut f| {
            writeln!(f, "tok,total_ms,fwd_ms,hits_delta,misses_delta")
                .ok()
                .map(|_| f)
        })
    });
    let (mut seq_last_hits, mut seq_last_misses) = eng
        .expv_stats()
        .map(|(h, m, _)| (h, m))
        .unwrap_or((0, 0));
    let loopdbg = onyxine::envcfg::var_os("Q4_LOOPDBG").is_some();
    let mut acc_sample = 0f32;
    let mut acc_print = 0f32;
    let mut acc_fwd = 0f32;
    let mut acc_n = 0u32;
    for _ in 0..params.max_tokens {
        let t_step = std::time::Instant::now();
        let t0 = std::time::Instant::now();
        let next = if params.temperature <= 0.0 {
            onyxine::sample::greedy(&logits, &params, &recent)
        } else {
            sampler.sample(&logits, &params, &recent)
        };
        let ms_sample = t0.elapsed().as_secs_f32() * 1000.0;
        if tok.is_stop(next) {
            break;
        }
        let t0 = std::time::Instant::now();
        let piece = tok.decode_bytes(&[next]);
        out_bytes.extend_from_slice(&piece);
        emit_utf8(&mut pending, &piece);
        let ms_print = t0.elapsed().as_secs_f32() * 1000.0;
        // stop-sequence check on the rolling output
        if stop_bytes.iter().any(|s| {
            !s.is_empty() && out_bytes.len() >= s.len() && out_bytes.ends_with(s)
        }) {
            break;
        }
        recent.push(next);
        generated += 1;
        if let Some(path) = onyxine::envcfg::var_os("Q4_TOKDUMP") {
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                let _ = writeln!(f, "{}", next);
            }
        }
        if generated >= params.max_tokens {
            break;
        }
        let t0 = std::time::Instant::now();
        logits = eng.forward(&mut st, next)?;
        let ms_fwd = t0.elapsed().as_secs_f32() * 1000.0;
        if loopdbg {
            acc_sample += ms_sample;
            acc_print += ms_print;
            acc_fwd += ms_fwd;
            acc_n += 1;
            if acc_n % 32 == 0 {
                eprintln!("[loopdbg] sample {:.2} print {:.2} callfwd {:.2} ms/tok", acc_sample / acc_n as f32, acc_print / acc_n as f32, acc_fwd / acc_n as f32);
            }
        }
        let ms = t_step.elapsed().as_secs_f32() * 1000.0;
        if let Some(f) = tokcsv.as_mut() {
            use std::io::Write as _;
            let (hd, md) = if let Some((h, m, _)) = eng.expv_stats() {
                let out = (h.saturating_sub(seq_last_hits), m.saturating_sub(seq_last_misses));
                seq_last_hits = h;
                seq_last_misses = m;
                out
            } else {
                (0, 0)
            };
            let _ = writeln!(f, "{},{:.3},{:.3},{},{}", generated, ms, ms_fwd, hd, md);
        }
        decode_ms += ms;
        token_ms.push(ms);
    }
    if !pending.is_empty() {
        print!("{}", String::from_utf8_lossy(&pending));
    }
    std::io::stdout().flush().ok();
    println!();
    let decode_toks = token_ms.len().max(1) as f64;
    eprintln!(
        "[+] {} tokens | prefill {} tok in {:.1}s ({:.2} tok/s) | decode {:.2} tok/s ({:.1} ms/tok)",
        generated,
        ids.len(),
        prefill_ms as f64 / 1000.0,
        ids.len() as f64 / (prefill_ms as f64 / 1000.0).max(1e-9),
        decode_toks / (decode_ms as f64 / 1000.0).max(1e-9),
        decode_ms as f64 / decode_toks
    );
    if let Some((h, m, mb)) = eng.expv_stats() {
        let rate = h as f64 / (h + m).max(1) as f64 * 100.0;
        eprintln!("[qwen4exp] expert cache: {h} hits {m} misses ({rate:.1}% hit) resident {mb} MB");
        use std::sync::atomic::Ordering::Relaxed;
        let ia = onyxine::qwen4exp::INLINE_ADMITS.swap(0, Relaxed);
        let ifb = onyxine::qwen4exp::INLINE_FALLBACK.swap(0, Relaxed);
        let wj = onyxine::qwen4exp::WRK_JOBS.swap(0, Relaxed);
        let wq = onyxine::qwen4exp::WRK_QUEUE_NS.swap(0, Relaxed) as f64 / 1e6;
        let wsv = onyxine::qwen4exp::WRK_SVC_NS.swap(0, Relaxed) as f64 / 1e6;
        let wst = onyxine::qwen4exp::WRK_STAGE_NS.swap(0, Relaxed) as f64 / 1e6;
        let wht = onyxine::qwen4exp::WRK_HTOD_NS.swap(0, Relaxed) as f64 / 1e6;
        let wcv = onyxine::qwen4exp::WRK_CONV_NS.swap(0, Relaxed) as f64 / 1e6;
        let wjn = wj.max(1) as f64;
        eprintln!("[qwen4exp] miss path: inline {ia} fallback {ifb} worker-jobs {wj} | per-job us: queue {:.0} svc {:.0} (stage {:.0} htod {:.0} conv {:.0})",
            wq / wjn * 1000.0, wsv / wjn * 1000.0, wst / wjn * 1000.0, wht / wjn * 1000.0, wcv / wjn * 1000.0);
    }
    {
        let d = onyxine::cuda::DEVBUF_DROPS.load(std::sync::atomic::Ordering::Relaxed);
        let db = onyxine::cuda::DEVBUF_DROP_BYTES.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!("[cuda] devbuf drops {d} total bytes {} MB", db / 1048576);
    }
    // benchmark-mode reporting (ONYXINE_Q4_BENCH=1): the exact generated
    // id sequence and per-step wall times, printed once after the loop so
    // the decode loop itself is undisturbed. Drives the uniform comparison
    // boundaries of docs/Q4-DECODE-TASKS-RU.md Q01: first-step, first-16 and
    // remaining-step statistics instead of a single blended average.
    if onyxine::envcfg::var_os("Q4_BENCH").is_some() {
        let ids_str: Vec<String> = recent.iter().map(|t| t.to_string()).collect();
        eprintln!("[bench] ids: {}", ids_str.join(" "));
        let pct = |v: &[f32], p: f64| -> f32 {
            if v.is_empty() {
                return 0.0;
            }
            let mut s = v.to_vec();
            s.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            let idx = ((s.len() as f64 - 1.0) * p).round() as usize;
            s[idx.min(s.len() - 1)]
        };
        let mean = |v: &[f32]| -> f32 {
            if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 }
        };
        let n = token_ms.len();
        let first16 = &token_ms[..n.min(16)];
        let rest = if n > 16 { &token_ms[16..] } else { &[][..] };
        eprintln!(
            "[bench] steps n={} first_ms={:.2} f16mean={:.2} f16p50={:.2} f16p95={:.2} restn={} restmean={:.2} restp50={:.2} restp95={:.2} allp50={:.2} allp95={:.2} prefill_ms={}",
            n,
            token_ms.first().copied().unwrap_or(0.0),
            mean(first16),
            pct(first16, 0.5),
            pct(first16, 0.95),
            rest.len(),
            mean(rest),
            pct(rest, 0.5),
            pct(rest, 0.95),
            pct(&token_ms, 0.5),
            pct(&token_ms, 0.95),
            prefill_ms,
        );
        let ms_str: Vec<String> = token_ms.iter().map(|v| format!("{v:.2}")).collect();
        eprintln!("[bench] ms: {}", ms_str.join(","));
    }
    Ok(())
}


/// gemma4 dense generation path: alternating SWA/full attention dense forward. The
/// first implementation is host-side correctness rather than a CUDA-specialized
/// engine; prefill is token-by-token because the recurrent state is sequential.
#[allow(clippy::too_many_arguments)]
fn generate_gemma4(
    path: &PathBuf,
    prompt: &str,
    params: GenParams,
    bos: bool,
    quiet: bool,
    chat_template: &str,
    ids_override: Option<Vec<u32>>,
) -> Result<()> {
    use onyxine::gemma4::{G4Exp, G4State};
    use onyxine::sample::Sampler;

    let t0 = std::time::Instant::now();
    let eng = std::sync::Arc::new(G4Exp::load(path).context("loading gemma4 model")?);
    let gg = Gguf::open(path)?;
    let tok = Tokenizer::from_gguf(&gg)?;
    let ids = match ids_override {
        Some(v) => v,
        None => {
            let segments = wrap_segments(prompt, chat_template);
            let mut ids = tok.encode_segments(&segments);
            if bos {
                if let Some(b) = gg.get_u64("tokenizer.ggml.bos_token_id") {
                    ids.insert(0, b as u32);
                }
            }
            ids
        }
    };
    if ids.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }
    eprintln!(
        "[*] {} | gemma4 reference engine | prompt {} tok | load {:.1}s",
        path.display(),
        ids.len(),
        t0.elapsed().as_secs_f64()
    );
    if !quiet {
        print!("{}", prompt);
        std::io::stdout().flush().ok();
    }

    let mut st = G4State::new(&eng.cfg);
    let mut sampler = Sampler::new(params.seed);
    let mut pending: Vec<u8> = Vec::new();
    let mut recent: Vec<u32> = Vec::new();
    let t_prefill = std::time::Instant::now();
    let mut logits = Vec::new();
    for &t in &ids {
        logits = eng.forward(&mut st, t)?;
    }
    let prefill_ms = t_prefill.elapsed().as_millis();

    let mut generated = 0usize;
    let mut decode_ms = 0f32;
    let stop_bytes: Vec<Vec<u8>> = params.stop.iter().map(|s| s.clone().into_bytes()).collect();
    let mut out_bytes: Vec<u8> = Vec::new();
    for _ in 0..params.max_tokens {
        let t_step = std::time::Instant::now();
        let next = if params.temperature <= 0.0 {
            onyxine::sample::greedy(&logits, &params, &recent)
        } else {
            sampler.sample(&logits, &params, &recent)
        };
        if tok.is_stop(next) {
            break;
        }
        let piece = tok.decode_bytes(&[next]);
        out_bytes.extend_from_slice(&piece);
        emit_utf8(&mut pending, &piece);
        if stop_bytes.iter().any(|s| !s.is_empty() && out_bytes.len() >= s.len() && out_bytes.ends_with(s)) {
            break;
        }
        recent.push(next);
        generated += 1;
        if generated >= params.max_tokens {
            break;
        }
        logits = eng.forward(&mut st, next)?;
        decode_ms += t_step.elapsed().as_secs_f32() * 1000.0;
    }
    if !pending.is_empty() {
        print!("{}", String::from_utf8_lossy(&pending));
    }
    std::io::stdout().flush().ok();
    println!();
    {
        use onyxine::qwen35::*;
        let steps = P_STEPS.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64;
        if onyxine::envcfg::var_os("Q35_PROF").is_some() {
            eprintln!(
                "[q35prof] per-step ms: gdn {:.2} attn {:.2} ffn {:.2} head {:.2} | proj {:.2} conv {:.2} rec {:.2} out {:.2} | mv upl {:.2} lch {:.2} sync {:.2} dnl {:.2} n {}",
                P_GDN_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_ATT_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_FFN_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_HEAD_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_PROJ_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_CONV_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_REC_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_OUT_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                onyxine::cuda::MV_UPL_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                onyxine::cuda::MV_LCH_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                onyxine::cuda::MV_SYNC_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                onyxine::cuda::MV_DNL_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                onyxine::cuda::MV_N.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps,
            );
            eprintln!("[q35prof] transform {:.2} ms/step", P_TR_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6);
        }
    }
    let decode_toks = generated.saturating_sub(1).max(1) as f64;
    eprintln!(
        "[+] {} tokens | prefill {} tok in {:.1}s ({:.2} tok/s) | decode {:.2} tok/s ({:.1} ms/tok)",
        generated,
        ids.len(),
        prefill_ms as f64 / 1000.0,
        ids.len() as f64 / (prefill_ms as f64 / 1000.0).max(1e-9),
        decode_toks / (decode_ms as f64 / 1000.0).max(1e-9),
        decode_ms as f64 / decode_toks
    );
    Ok(())
}

/// qwen35 generation path: dense hybrid GDN/full-attention forward. The
/// first implementation is host-side correctness rather than a CUDA-specialized
/// engine; prefill is token-by-token because the recurrent state is sequential.
#[allow(clippy::too_many_arguments)]

/// Popularity placement cache: the engine learns routing distributions
/// across runs. Stats accumulate in <cache>/mistral5-popularity.csv and the
/// placement greedily picks hot experts on the next launch — cross-prompt
/// hit rate measured 49% -> 77% at the same VRAM budget.
fn m5_popularity_env(model_path: &std::path::Path) {
    let dir = onyxine::envcfg::var_os("CACHE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("USERPROFILE")
                // T7-09: ~/.onyxine with one-shot migration of ~/.tensorhive
                // popularity profiles
                .map(|u| onyxine::appdata::brand_dot_dir(&std::path::PathBuf::from(u)))
                .unwrap_or_else(|| std::path::PathBuf::from("."))
        });
    let _ = std::fs::create_dir_all(&dir);
    // key the cache by file name + size — cheap and collision-proof enough
    // for a single-user cache (full hashes of 37GB files are not free)
    let key = format!(
        "mistral5-pop-{}-{}.csv",
        model_path.file_name().and_then(|n| n.to_str()).unwrap_or("model").replace(|c: char| !c.is_alphanumeric() && c != '.' && c != '-', "_"),
        std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0)
    );
    let csv = dir.join(key);
    // pre-seed the histogram from the accumulated file so this run's stats
    // extend it instead of replacing them
    onyxine::mistral5::route_hist_preload(&csv);
    if onyxine::envcfg::var_os("M5_PLACE_FILE").is_none() && csv.is_file() {
        std::env::set_var("ONYXINE_M5_PLACE_FILE", &csv);
    }
    if onyxine::envcfg::var_os("M5_ROUTE_OUT").is_none() {
        std::env::set_var("ONYXINE_M5_ROUTE_OUT", &csv);
    }
    if onyxine::envcfg::var_os("M5_ROUTE_STATS").is_none() {
        std::env::set_var("ONYXINE_M5_ROUTE_STATS", "1");
    }
}

/// Full mistral5 device setup — devfull GDP/attention paths, prewarmed dense
/// projections, expert placement with popularity file, pinned staging. Returns
/// a context ready for forward_step_dev. Shared by the CLI generator and the
/// server driver so both run the same fastest-validated configuration.
fn m5_setup_devfull(w: &onyxine::mistral5::M5Weights, cfg: &onyxine::mistral5::M5Config) -> onyxine::mistral5::M5Ctx {
    let mut ctx = onyxine::mistral5::M5Ctx::new(cfg.clone());
    if onyxine::mistral5::m5_dev_enabled() || onyxine::mistral5::m5_devfull_enabled() {
        if let Some(cu) = &w.cuda {
            ctx.dev = onyxine::m5dev::M5Dev::new(cu.clone(), &ctx.cfg.clone(), &w);
            if ctx.dev.is_some() {
                eprintln!("[mistral5] device-resident GDP path enabled");
            }
        }
    }
    if onyxine::mistral5::m5_gpuexp_enabled() || onyxine::mistral5::m5_devfull_enabled() {
        if let Some(cu) = &w.cuda {
            // expert slice geometry from the first MoE block
            if let Some(il) = (0..ctx.cfg.n_layer).find(|&i| ctx.cfg.blocks[i].ffn == onyxine::mistral5::FfnKind::Moe) {
                let fe = ctx.cfg.expert_ff;
                let ld = ctx.cfg.expert_latent;
                if onyxine::mistral5::m5_devfull_enabled() {
                    if let Some(dv) = &ctx.dev {
                        let t_pw = std::time::Instant::now();
                        let nw = dv.prewarm_weights(&w, ctx.cfg.n_layer);
                        eprintln!("[mistral5] prewarmed {} dense projections in {:.1}s", nw, t_pw.elapsed().as_secs_f64());
                    }
                }
                if let (Ok(up_t), Ok(dn_t)) = (
                    w.t(&format!("blk.{il}.ffn_up_exps.weight")),
                    w.t(&format!("blk.{il}.ffn_down_exps.weight")),
                ) {
                    let up_rb = onyxine::quant::nbytes(up_t.dtype, up_t.dims[0] as usize).unwrap_or(0);
                    let dn_rb = onyxine::quant::nbytes(dn_t.dtype, dn_t.dims[0] as usize).unwrap_or(0);
                    let up_bytes = fe * up_rb;
                    let dn_bytes = ld * dn_rb;
                    let eg = onyxine::mistral5::M5ExpertGpu::new(cu.clone(), onyxine::mistral5::m5_expert_slots(), fe, ld, up_bytes, dn_bytes);
                    if let Some(mut eg) = eg {
                        // static VRAM residency: budget from env, default 8GB
                        let budget_mb: usize = onyxine::mistral5::m5_vram_exp_mb();
                        let moe_layers: Vec<usize> = (0..ctx.cfg.n_layer)
                            .filter(|&i| ctx.cfg.blocks[i].ffn == onyxine::mistral5::FfnKind::Moe)
                            .collect();
                        let t_pl = std::time::Instant::now();
                        let (bytes, placed) = eg.place_residents(
                            &w, &moe_layers, ctx.cfg.n_expert, fe, ld, budget_mb * 1024 * 1024,
                        );
                        eprintln!(
                            "[mistral5] GPU expert path: {} experts resident ({:.1} GB) in {:.1}s",
                            placed, bytes as f64 / 1e9, t_pl.elapsed().as_secs_f64()
                        );
                        // pinned staging + upload stream for the miss path
                        {
                            let slot_bytes = up_bytes + dn_bytes;
                            let cu2 = cu.clone();
                            let mut pinned = Vec::new();
                            let mut ok = true;
                            for _ in 0..16 {
                                match cu2.alloc_pinned(slot_bytes) {
                                    Some(p) => pinned.push(p),
                                    None => { ok = false; break; }
                                }
                            }
                            let stream = cu2.create_stream().unwrap_or(std::ptr::null_mut());
                            if ok && !stream.is_null() {
                                eg.pinned = pinned;
                                eg.pinned_bytes = slot_bytes;
                                eg.upload_stream = stream;
                                eprintln!("[mistral5] pinned staging: 16 slots x {:.1} MB", slot_bytes as f64 / 1e6);
                            } else {
                                for p in pinned { cu2.free_pinned(p); }
                            }
                        }
                        ctx.exgpu = Some(eg);
                    }
                }
            }
        }
    }
    ctx
}

fn generate_mistral5(
    path: &PathBuf,
    prompt: &str,
    params: GenParams,
    bos: bool,
    quiet: bool,
    chat_template: &str,
    ids_override: Option<Vec<u32>>,
) -> Result<()> {
    use onyxine::mistral5::{M5Config, M5Ctx, M5Weights};
    use onyxine::sample::Sampler;

    let t0 = std::time::Instant::now();
    let gg = Gguf::open(path)?;
    let cfg = M5Config::from_gguf(&gg).context("parsing mistral5 config")?;
    m5_popularity_env(path);
    let tok = Tokenizer::from_gguf(&gg)?;
    let cuda = if onyxine::envcfg::var_os("M5_NOGPU").is_some() {
        None
    } else {
        onyxine::cuda::Cuda::load_gated("mistral5")
            .map_err(anyhow::Error::msg)?
            .map(std::sync::Arc::new)
    };
    let w = M5Weights { g: Gguf::open(path)?, cuda };
    let ids = match ids_override {
        Some(v) => v,
        None => {
            let segments = wrap_segments(prompt, chat_template);
            let mut ids = tok.encode_segments(&segments);
            if bos {
                if let Some(b) = gg.get_u64("tokenizer.ggml.bos_token_id") {
                    ids.insert(0, b as u32);
                }
            }
            ids
        }
    };
    if ids.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }
    eprintln!(
        "[*] {} | mistral5 host engine | {} blocks | prompt {} tok | load {:.1}s",
        path.display(),
        cfg.n_layer,
        ids.len(),
        t0.elapsed().as_secs_f64()
    );
    if !quiet {
        print!("{}", prompt);
        std::io::stdout().flush().ok();
    }

    let mut ctx = m5_setup_devfull(&w, &cfg);
    let vocab = w.t("output.weight")?.dims[1] as usize;
    let n_embd = ctx.cfg.n_embd;
    let mut sampler = Sampler::new(params.seed);
    let mut pending: Vec<u8> = Vec::new();
    let mut recent: Vec<u32> = Vec::new();
    let mut pos = 0usize;
    let t_prefill = std::time::Instant::now();
    let mut logits = Vec::new();
    let mut logit_dump = onyxine::envcfg::var("M5_LOGITDUMP").ok().map(|p| {
        std::io::BufWriter::new(std::fs::File::create(p).expect("logitdump create"))
    });
    let mut dump_logits = |lg: &Vec<f32>, logit_dump: &mut Option<std::io::BufWriter<std::fs::File>>| {
        if let Some(f) = logit_dump.as_mut() {
            use std::io::Write;
            for v in lg.iter() {
                f.write_all(&v.to_le_bytes()).ok();
            }
        }
    };
    let devfull = onyxine::mistral5::m5_devfull_enabled();
    let devstrict = onyxine::envcfg::var_os("M5_DEV_STRICT").is_some();
    for &t in &ids {
        let emb = w.embedding_row(t, n_embd)?;
        logits = if devfull {
            let r = ctx.forward_step_dev(&w, &emb, pos);
            if pos == 1 {
                if let Some(cu) = &w.cuda {
                    eprintln!("[m5mem] free after first step: {:.2} GB", cu.free_vram_bytes() as f64 / 1e9);
                }
            }
            match r {
                Some(l) => l,
                None => {
                    if let Some(cu) = &w.cuda {
                        eprintln!("[m5mem] fallback at pos {pos}: free {:.2} GB", cu.free_vram_bytes() as f64 / 1e9);
                    }
                    if devstrict {
                        panic!("m5devfull strict: forward fell back at pos {pos}");
                    }
                    ctx.forward_step(&w, &emb, pos)?
                }
            }
        } else {
            ctx.forward_step(&w, &emb, pos)?
        };
        dump_logits(&logits, &mut logit_dump);
        pos += 1;
    }
    let prefill_ms = t_prefill.elapsed().as_millis();

    let mut generated = 0usize;
    let mut decode_ms = 0f32;
    let stop_bytes: Vec<Vec<u8>> = params.stop.iter().map(|s| s.clone().into_bytes()).collect();
    let mut out_bytes: Vec<u8> = Vec::new();
    for _ in 0..params.max_tokens {
        let t_step = std::time::Instant::now();
        let next = if params.temperature <= 0.0 {
            onyxine::sample::greedy(&logits, &params, &recent)
        } else {
            sampler.sample(&logits, &params, &recent)
        };
        if tok.is_stop(next) {
            break;
        }
        let piece = tok.decode_bytes(&[next]);
        out_bytes.extend_from_slice(&piece);
        emit_utf8(&mut pending, &piece);
        if stop_bytes.iter().any(|s| !s.is_empty() && out_bytes.len() >= s.len() && out_bytes.ends_with(s)) {
            break;
        }
        recent.push(next);
        generated += 1;
        if generated >= params.max_tokens {
            break;
        }
        let emb = w.embedding_row(next, n_embd)?;
        logits = if devfull {
            match ctx.forward_step_dev(&w, &emb, pos) {
                Some(l) => l,
                None => {
                    if let Some(cu) = &w.cuda {
                        eprintln!("[m5mem] fallback at pos {pos}: free {:.2} GB", cu.free_vram_bytes() as f64 / 1e9);
                    }
                    if devstrict {
                        panic!("m5devfull strict: forward fell back at pos {pos}");
                    }
                    ctx.forward_step(&w, &emb, pos)?
                }
            }
        } else {
            ctx.forward_step(&w, &emb, pos)?
        };
        pos += 1;
        decode_ms += t_step.elapsed().as_secs_f32() * 1000.0;
        let _ = vocab;
    }
    onyxine::mistral5::prof_dump();
    onyxine::mistral5::route_hist_dump();
    eprintln!(
        "
[+] {} tokens | prefill {} tok in {:.1}s ({:.2} tok/s) | decode {:.2} tok/s ({:.1} ms/tok)",
        generated,
        ids.len(),
        prefill_ms as f64 / 1000.0,
        ids.len() as f64 / (prefill_ms as f64 / 1000.0).max(0.001),
        if decode_ms > 0.0 { generated as f32 / (decode_ms / 1000.0) } else { 0.0 },
        if generated > 0 { decode_ms / generated.max(1) as f32 } else { 0.0 },
    );
    Ok(())
}

fn generate_qwen35(
    path: &PathBuf,
    prompt: &str,
    params: GenParams,
    bos: bool,
    quiet: bool,
    chat_template: &str,
    ids_override: Option<Vec<u32>>,
) -> Result<()> {
    use onyxine::qwen35::{Q35Exp, Q35State};
    use onyxine::sample::Sampler;

    let t0 = std::time::Instant::now();
    let eng = std::sync::Arc::new(Q35Exp::load(path).context("loading qwen35 model")?);
    let gg = Gguf::open(path)?;
    let tok = Tokenizer::from_gguf(&gg)?;
    let ids = match ids_override {
        Some(v) => v,
        None => {
            let segments = wrap_segments(prompt, chat_template);
            let mut ids = tok.encode_segments(&segments);
            if bos {
                if let Some(b) = gg.get_u64("tokenizer.ggml.bos_token_id") {
                    ids.insert(0, b as u32);
                }
            }
            ids
        }
    };
    if ids.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }
    eprintln!(
        "[*] {} | qwen35 reference engine | prompt {} tok | load {:.1}s",
        path.display(),
        ids.len(),
        t0.elapsed().as_secs_f64()
    );
    if !quiet {
        print!("{}", prompt);
        std::io::stdout().flush().ok();
    }

    let mut st = Q35State::new(&eng.cfg);
    let mut sampler = Sampler::new(params.seed);
    let mut pending: Vec<u8> = Vec::new();
    let mut recent: Vec<u32> = Vec::new();
    // device-resident decode path: whole token forward enqueued on the GPU
    // stream, one sync per token. Falls back to the host forward when
    // unavailable or disabled.
    let dev = if onyxine::envcfg::var_os("Q35_NODEV").is_some() {
        None
    } else {
        let d = onyxine::qwen35dev::Q35Dev::new(&eng, 8192);
        if d.is_some() {
            eprintln!("[qwen35] device-resident decode active");
        }
        d
    };
    let vocab = eng.cfg.n_embd; // placeholder; real vocab resolved below
    let vocab = if let Some(d) = &dev { d.head_vocab() } else { vocab };
    let mut fwd = |eng: &onyxine::qwen35::Q35Exp, st: &mut Q35State, t: u32, logits_out: &mut Vec<f32>| -> Result<()> {
        if let Some(d) = &dev {
            let emb = eng.w.embedding_row(t, eng.cfg.n_embd)?;
            if !d.forward_step(&emb, st.pos) {
                anyhow::bail!("qwen35 device forward failed at pos {}", st.pos);
            }
            let lg = d.read_logits(vocab).ok_or_else(|| anyhow::anyhow!("qwen35 device readback failed"))?;
            *logits_out = lg;
            st.pos += 1;
            Ok(())
        } else {
            *logits_out = eng.forward(st, t)?;
            Ok(())
        }
    };
    let t_prefill = std::time::Instant::now();
    let mut logits = Vec::new();
    // Only the FINAL prefill position's logits are ever consumed (they seed
    // the first generated token). The device path used to download the full
    // vocab-width logits vector for EVERY prompt token — hundreds of KB of
    // PCIe traffic per token, plus a hard sync that serialized the whole
    // prefill. Non-final positions now enqueue their forward and move on;
    // errors still surface at the final position's sync+readback.
    for (i, &t) in ids.iter().enumerate() {
        if i + 1 == ids.len() {
            fwd(&eng, &mut st, t, &mut logits)?;
        } else if dev.is_some() {
            let emb = eng.w.embedding_row(t, eng.cfg.n_embd)?;
            let d = dev.as_ref().unwrap();
            if !d.forward_step(&emb, st.pos) {
                anyhow::bail!("qwen35 device forward failed at pos {}", st.pos);
            }
            st.pos += 1;
        } else {
            let mut discard = Vec::new();
            fwd(&eng, &mut st, t, &mut discard)?;
        }
    }
    let prefill_ms = t_prefill.elapsed().as_millis();

    let mut generated = 0usize;
    let mut decode_ms = 0f32;
    let stop_bytes: Vec<Vec<u8>> = params.stop.iter().map(|s| s.clone().into_bytes()).collect();
    let mut out_bytes: Vec<u8> = Vec::new();
    for _ in 0..params.max_tokens {
        let t_step = std::time::Instant::now();
        let next = if params.temperature <= 0.0 {
            onyxine::sample::greedy(&logits, &params, &recent)
        } else {
            sampler.sample(&logits, &params, &recent)
        };
        if tok.is_stop(next) {
            break;
        }
        let piece = tok.decode_bytes(&[next]);
        out_bytes.extend_from_slice(&piece);
        emit_utf8(&mut pending, &piece);
        if stop_bytes.iter().any(|s| !s.is_empty() && out_bytes.len() >= s.len() && out_bytes.ends_with(s)) {
            break;
        }
        recent.push(next);
        generated += 1;
        if generated >= params.max_tokens {
            break;
        }
        fwd(&eng, &mut st, next, &mut logits)?;
        decode_ms += t_step.elapsed().as_secs_f32() * 1000.0;
    }
    if !pending.is_empty() {
        print!("{}", String::from_utf8_lossy(&pending));
    }
    std::io::stdout().flush().ok();
    println!();
    {
        use onyxine::qwen35::*;
        let steps = P_STEPS.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64;
        if onyxine::envcfg::var_os("Q35_PROF").is_some() {
            eprintln!(
                "[q35prof] per-step ms: gdn {:.2} attn {:.2} ffn {:.2} head {:.2} | proj {:.2} conv {:.2} rec {:.2} out {:.2} | mv upl {:.2} lch {:.2} sync {:.2} dnl {:.2} n {}",
                P_GDN_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_ATT_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_FFN_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_HEAD_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_PROJ_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_CONV_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_REC_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                P_OUT_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                onyxine::cuda::MV_UPL_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                onyxine::cuda::MV_LCH_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                onyxine::cuda::MV_SYNC_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                onyxine::cuda::MV_DNL_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6,
                onyxine::cuda::MV_N.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps,
            );
            eprintln!("[q35prof] transform {:.2} ms/step", P_TR_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / steps / 1e6);
        }
    }
    let decode_toks = generated.saturating_sub(1).max(1) as f64;
    eprintln!(
        "[+] {} tokens | prefill {} tok in {:.1}s ({:.2} tok/s) | decode {:.2} tok/s ({:.1} ms/tok)",
        generated,
        ids.len(),
        prefill_ms as f64 / 1000.0,
        ids.len() as f64 / (prefill_ms as f64 / 1000.0).max(1e-9),
        decode_toks / (decode_ms as f64 / 1000.0).max(1e-9),
        decode_ms as f64 / decode_toks
    );
    Ok(())
}

/// qwen4exp teacher-forcing logits dump — identical JSON shape to the
/// classic engine's dump so refcompare.py consumes both transparently.
fn logits_qwen4exp(
    path: &PathBuf,
    text: Option<String>,
    ids: Option<String>,
    topk: usize,
    full: Option<PathBuf>,
) -> Result<()> {
    use onyxine::qwen4exp::{Q4Exp, Q4State};

    let eng = std::sync::Arc::new(Q4Exp::load(path).context("loading qwen4exp model")?);
    let gg = Gguf::open(path)?;
    let tok = Tokenizer::from_gguf(&gg)?;
    let ids: Vec<u32> = if let Some(csv) = ids {
        csv.split(',')
            .map(|t| t.trim().parse::<u32>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| anyhow::anyhow!("bad --ids: {e}"))?
    } else if let Some(t) = text {
        let mut v = tok.encode(&t);
        if let Some(b) = gg.get_u64("tokenizer.ggml.bos_token_id") {
            v.insert(0, b as u32);
        }
        v
    } else {
        anyhow::bail!("either --text or --ids required");
    };
    if ids.len() < 2 {
        anyhow::bail!("need at least 2 tokens for a forcing sweep");
    }
    let mut st = Q4State::new(&eng.cfg);
    let mut per_pos: Vec<Vec<f32>> = Vec::with_capacity(ids.len());
    if onyxine::envcfg::var_os("Q4_WIN").is_some() && ids.len() > 1 {
        // windowed mode: only the last position of each window carries logits
        // — re-run single-position forwards is NOT what we measure; instead
        // collect per-window finals at their absolute positions
        let win_n: usize = onyxine::envcfg::var("Q4_WINN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
            .clamp(1, 4);
        per_pos = (0..ids.len()).map(|_| Vec::new()).collect();
        let mut it = ids.as_slice();
        let mut base = 0usize;
        while !it.is_empty() {
            let n = it.len().min(win_n);
            let (head, tail) = it.split_at(n);
            let batch = eng.forward_win(&mut st, head)?;
            if let Some(last) = batch.into_iter().last() {
                per_pos[base + n - 1] = last;
            }
            base += n;
            it = tail;
        }
    } else {
        for &t in &ids {
            per_pos.push(eng.forward(&mut st, t)?);
        }
    }
    let mut positions = Vec::new();
    for (i, row) in per_pos.iter().enumerate() {
        let mut order: Vec<usize> = (0..row.len()).collect();
        order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal));
        let top: Vec<serde_json::Value> = order
            .iter()
            .take(topk)
            .map(|&j| serde_json::json!([j, row[j]]))
            .collect();
        let margin = if row.len() > 1 {
            row[order[0]] - row[order[1]]
        } else {
            0.0
        };
        positions.push(serde_json::json!({
            "pos": i,
            "in": ids[i],
            "top": top,
            "margin": margin,
        }));
    }
    if let Some(fp) = &full {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(fp)?);
        for row in &per_pos {
            for v in row {
                f.write_all(&v.to_le_bytes())?;
            }
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "model": path.display().to_string(),
            "device": "cpu",
            "mode": "seq",
            "n_positions": positions.len(),
            "vocab": per_pos.first().map(|r| r.len()).unwrap_or(0),
            "positions": positions,
        })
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
    ids_override: Option<Vec<u32>>,
) -> Result<()> {
    match gguf_arch(path).as_deref() {
        Some("qwen4exp") => return generate_qwen4exp(path, prompt, params, bos, quiet, chat_template, ids_override),
        Some("qwen35") => return generate_qwen35(path, prompt, params, bos, quiet, chat_template, ids_override),
        Some("mistral5") => return generate_mistral5(path, prompt, params, bos, quiet, chat_template, ids_override),
        Some("gemma4") => return generate_gemma4(path, prompt, params, bos, quiet, chat_template, ids_override),
        _ => {}
    }
    let dev = onyxine::gpu::Device::parse(device)?;
    let model = Model::open_device_shares(path, dev, gpu_share, vram_share)
        .context("loading model")?;
    let mut ids = match ids_override {
        Some(v) => v,
        None => {
            let segments = wrap_segments(prompt, chat_template);
            let mut ids = model.tok.encode_segments(&segments);
            if bos {
                if let Some(b) = model.bos_token() {
                    ids.insert(0, b);
                }
            }
            ids
        }
    };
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
    let muse_filter = matches!(chat_template.to_lowercase().as_str(), "muse" | "muse-glimmer")
        .then(|| onyxine::tokenizer::MuseOutputFilter::new(&eng.model.tok));
    let mut muse_filter = muse_filter;
    // Native DFlash2 drafting: explicit env path or a sibling dflash-*.gguf
    // next to the target model. Greedy-only like prompt-lookup speculation.
    let dflash_path: Option<PathBuf> = if params.speculative && params.temperature <= 0.0
        && onyxine::envcfg::var_os("NO_DFLASH").is_none()
    {
        let explicit = onyxine::envcfg::var("DFLASH_GGUF").ok().map(PathBuf::from);
        explicit.or_else(|| {
            let dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));
            let stem = path.file_name()?.to_string_lossy().to_string();
            let want = format!("dflash-{stem}");
            let cand = dir.join(&want);
            if cand.exists() {
                Some(cand)
            } else {
                // the aria2/resumed download lands under a different name
                let alt = dir.join("dflash-aria2.gguf");
                if alt.exists() && stem.contains("Muse") {
                    Some(alt)
                } else {
                    std::fs::read_dir(dir).ok()?.find_map(|e| {
                        let e = e.ok()?;
                        let n = e.file_name().to_string_lossy().to_string();
                        if n.starts_with("dflash-") && n.ends_with(".gguf") && !n.contains(".part") {
                            Some(e.path())
                        } else {
                            None
                        }
                    })
                }
            }
        })
    } else {
        None
    };
    let mut dflash: Option<onyxine::musedflash::MuseDflash> = None;
    if let Some(dpath) = dflash_path.as_ref() {
        if dpath.exists() {
            let t_df = std::time::Instant::now();
            match (|| -> Result<onyxine::musedflash::MuseDflash> {
                let cu = match eng.model.gpu.as_ref() {
                    Some(onyxine::gpu::Gpu::Cuda(c)) => c,
                    _ => anyhow::bail!("dflash requires CUDA"),
                };
                let (head_ptr, head_rows, _cols) = eng
                    .dflash_head_device()
                    .ok_or_else(|| anyhow::anyhow!("output head device upload failed"))?;
                let vocab = eng.model.cfg.vocab;
                let arch_ok = onyxine::gguf::Gguf::open(dpath)
                    .and_then(|g| onyxine::musedflash::MuseDfConfig::from_gguf(&g).map(|c| (g, c)));
                let (_g, dfcfg) = arch_ok.with_context(|| format!("reading dflash metadata {}", dpath.display()))?;
                let mask_embed = eng.model.embedding(dfcfg.mask_token)?;
                let df = onyxine::musedflash::MuseDflash::load(cu, dpath, head_ptr, vocab, mask_embed)
                    .with_context(|| format!("loading dflash drafter {}", dpath.display()))?;
                let _ = head_rows;
                Ok(df)
            })() {
                Ok(df) => {
                    eprintln!(
                        "[spec] native DFlash2 loaded in {:.1}s ({} layers, block {})",
                        t_df.elapsed().as_secs_f32(),
                        df.cfg.layers,
                        df.cfg.block
                    );
                    dflash = Some(df);
                }
                Err(e) => {
                    eprintln!("[spec] dflash unavailable: {e:#} — falling back");
                }
            }
        }
    }
    let stats = if let Some(df) = dflash.as_ref() {
        eng.generate_dflash(&ids, &params, df, |tokid, piece| {
            if let Some(f) = muse_filter.as_mut() {
                let out = f.push(tokid, piece);
                emit_utf8(&mut pending, &out);
            } else {
                emit_utf8(&mut pending, piece);
            }
        })?
    } else if params.speculative && params.temperature <= 0.0 {
        eng.generate_speculative(&ids, &params, params.draft_n, params.draft_k, |tokid, piece| {
            if let Some(f) = muse_filter.as_mut() {
                let out = f.push(tokid, piece);
                emit_utf8(&mut pending, &out);
            } else {
                emit_utf8(&mut pending, piece);
            }
        })?
    } else {
        eng.generate(&ids, &params, |tokid, piece| {
            if let Some(f) = muse_filter.as_mut() {
                let out = f.push(tokid, piece);
                emit_utf8(&mut pending, &out);
            } else {
                emit_utf8(&mut pending, piece);
            }
        })?
    };
    if !pending.is_empty() {
        print!("{}", String::from_utf8_lossy(&pending));
    }
    std::io::stdout().flush().ok();
    println!();
    onyxine::engine::moe_prof_dump();
    onyxine::engine::moe_freq_dump();
    onyxine::engine::moe_cpu_dump();
    onyxine::engine::moe_ram_dump();;
    let secs = stats.elapsed_ms as f64 / 1000.0;
    let decode_sum_s = stats.token_ms.iter().sum::<f32>() as f64 / 1000.0;
    eprintln!(
        "[+] {} tokens in {:.2}s ({:.2} tok/s total, {:.2} tok/s decode) prefill {:.1}s decode-sum {:.1}s | kv {:.1} MB | experts hit {} miss {} evict {} | gpu-hit {} cpu {} vram {:.1} GB | expert read-ahead {:.1} MB | layer prefetch {:.1} MB",
        stats.generated,
        secs,
        if secs > 0.0 { stats.generated as f64 / secs } else { 0.0 },
        if decode_sum_s > 0.0 { stats.generated as f64 / decode_sum_s } else { 0.0 },
        stats.prefill_ms as f64 / 1000.0,
        decode_sum_s,
        stats.kv_bytes as f64 / 1048576.0,
        stats.tier_hits,
        stats.tier_misses,
        stats.tier_evictions,
        stats.gpu_hits,
        stats.gpu_misses,
        stats.gpu_resident_bytes as f64 / 1e9,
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
    {
        use std::sync::atomic::Ordering::Relaxed;
        use onyxine::engine::{PASS_NARROW_EXPERTS, PASS_NARROW_TOKENS, PASS_NARROW_GPURES, PASS_NARROW_LAYERS, PASS_WIDE_EXPERTS, PASS_WIDE_TOKENS, PASS_WIDE_GPURES};
        let ne = PASS_NARROW_EXPERTS.load(Relaxed);
        let nt = PASS_NARROW_TOKENS.load(Relaxed);
        let ng = PASS_NARROW_GPURES.load(Relaxed);
        let nl = PASS_NARROW_LAYERS.load(Relaxed);
        let we = PASS_WIDE_EXPERTS.load(Relaxed);
        let wt = PASS_WIDE_TOKENS.load(Relaxed);
        let wg = PASS_WIDE_GPURES.load(Relaxed);
        if ne > 0 || we > 0 {
            let fmt = |e: u64, t: u64, g: u64, l: u64| -> String {
                if t == 0 { return "n/a".to_string(); }
                let width = if l > 0 { t as f64 / l as f64 } else { 0.0 };
                format!("{:.2} e/tok/layer (cpu {:.2}, mean-width {:.1})", e as f64 / t as f64, (e - g) as f64 / t as f64, width)
            };
            eprintln!("[+] union-inflation: verify {} | wide(prefill+seed) {}", fmt(ne, nt, ng, nl), fmt(we, wt, wg, 0));
        }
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
    let dev = onyxine::gpu::Device::parse(device)?;
    let model = Model::open_device_shares(path, dev, gpu_share, vram_share)?;
    let segments = wrap_segments(prompt, chat_template);
    let mut ids = model.tok.encode_segments(&segments);
    if let Some(b) = model.bos_token() {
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
    // B11: tokens/s is generated tokens over decode wall — never the
    // compute-iteration rate, which speculative decoding inflates.
    let decode_wall_ms = if stats.decode_wall_ms > 0.0 {
        stats.decode_wall_ms as f64
    } else {
        stats.token_ms.iter().sum::<f32>() as f64
    };
    let decode_tps = if decode_wall_ms > 0.0 {
        stats.generated as f64 * 1000.0 / decode_wall_ms
    } else {
        0.0
    };
    let iter_per_s = if decode_wall_ms > 0.0 {
        stats.iterations as f64 * 1000.0 / decode_wall_ms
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
    {
        use std::sync::atomic::Ordering;
        let gu = onyxine::engine::PROF_GATEUP_US.load(Ordering::Relaxed) as f64 / 1e3;
        let dn = onyxine::engine::PROF_DOWN_US.load(Ordering::Relaxed) as f64 / 1e3;
        let tt = onyxine::engine::PROF_TILED_TASKS.load(Ordering::Relaxed);
        let rt = onyxine::engine::PROF_ROWDOT_TASKS.load(Ordering::Relaxed);
        let t2 = onyxine::engine::PROF_TILED2_TASKS.load(Ordering::Relaxed);
        let r2 = onyxine::engine::PROF_ROWDOT2_TASKS.load(Ordering::Relaxed);
        let qa = onyxine::engine::PROF_QACT_US.load(Ordering::Relaxed) as f64 / 1e3;
        println!("[prof] moe gateup {gu:.0}ms down {dn:.0}ms qact {qa:.0}ms | tiled {tt}/{t2} rowdot {rt}/{r2}");
    }
    println!(
        "prefill: {} tok in {:.0}ms = {:.1} tok/s | decode: {} tok = {:.2} tok/s ({} iters, {:.1} it/s) | wall {:.2}s | kv {:.1}MB | device {}",
        stats.prompt_tokens,
        stats.prefill_ms,
        prefill_tps,
        stats.generated,
        decode_tps,
        stats.iterations,
        iter_per_s,
        wall,
        stats.kv_bytes as f64 / 1048576.0,
        eng.model.device_description()
    );
    println!(
        "latency p50={p50:.1}ms p95={p95:.1}ms first={:.1}ms | experts hit {} miss {} evict {} | gpu-hit {} cpu {} vram {:.1} GB | predicted useful {} wasted {} | draft {}/{}",
        stats.token_ms.first().copied().unwrap_or(0.0),
        stats.tier_hits,
        stats.tier_misses,
        stats.tier_evictions,
        stats.gpu_hits,
        stats.gpu_misses,
        stats.gpu_resident_bytes as f64 / 1e9,
        stats.prefetch_useful,
        stats.prefetch_wasted,
        stats.draft_accepted,
        stats.draft_proposed
    );
    onyxine::engine::moe_prof_dump();
    onyxine::engine::moe_cpu_dump();
    onyxine::engine::moe_ram_dump();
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
                "decode_wall_ms": stats.decode_wall_ms,
                "iterations": stats.iterations,
                "iter_per_s": iter_per_s,
                "elapsed_ms": stats.elapsed_ms,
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
    let dev = onyxine::gpu::Device::parse(device)?;
    let sizes: Vec<usize> = if sizes.is_empty() {
        vec![0, 256, 512, 1024, 2048, 4096]
    } else {
        sizes.to_vec()
    };
    let segments = wrap_segments(prompt, chat_template);
    let mut rows: Vec<(usize, f64, u64, u64, u64)> = Vec::new();
    for &mb in &sizes {
        let model = Model::open_device_shares(path, dev, 1.0, 0.82)?;
        let mut ids = model.tok.encode_segments(&segments);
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

fn tokens(path: &PathBuf, text: &str, specials: bool) -> Result<()> {
    let g = Gguf::open(path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let ids = if specials { tok.encode_specials(text) } else { tok.encode(text) };
    println!("{ids:?}");
    println!("{}", tok.decode(&ids));
    Ok(())
}

/// Teacher-forcing logits dump (A02/16.2.1): the same fixed ids go through
/// the engine one token per step (seq) or as one batch (batch); raw logits
/// are recorded BEFORE any sampler touches them. JSON on stdout carries
/// per-position top-k and the top1-top2 margin; --full writes the complete
/// f32 matrix for offline max|d|/relL2 comparison across configurations.
fn logits_dump(
    path: &PathBuf,
    text: Option<String>,
    ids: Option<String>,
    device: &str,
    mode: &str,
    topk: usize,
    full: Option<PathBuf>,
) -> Result<()> {
    if gguf_arch(path).as_deref() == Some("qwen4exp") {
        return logits_qwen4exp(path, text, ids, topk, full);
    }
    let dev = onyxine::gpu::Device::parse(device)?;
    let model = Model::open_device_shares(path, dev, 1.0, 0.82).context("loading model")?;
    let ids: Vec<u32> = if let Some(csv) = ids {
        csv.split(',')
            .map(|t| t.trim().parse::<u32>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| anyhow::anyhow!("bad --ids: {e}"))?
    } else if let Some(t) = text {
        let mut v = model.tok.encode(&t);
        if let Some(b) = model.bos_token() {
            v.insert(0, b);
        }
        v
    } else {
        anyhow::bail!("either --text or --ids required");
    };
    if ids.len() < 2 {
        anyhow::bail!("need at least 2 tokens for a forcing sweep");
    }
    let mut eng = Engine::new(model, ids.len() + 8, false, 0)?;
    let per_pos: Vec<Vec<f32>> = if mode == "batch" {
        eng.forward_batch_logits(&ids)?
    } else {
        let mut rows = Vec::with_capacity(ids.len());
        for &t in &ids {
            rows.push(eng.forward(t)?);
        }
        rows
    };
    // Position i row predicts the token AFTER ids[i]; the last row predicts
    // past the end. Report positions 0..n-1 with their input token.
    let mut positions = Vec::new();
    for (i, row) in per_pos.iter().enumerate().take(ids.len()) {
        let mut order: Vec<usize> = (0..row.len()).collect();
        order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal));
        let top: Vec<serde_json::Value> = order
            .iter()
            .take(topk)
            .map(|&j| serde_json::json!([j, row[j]]))
            .collect();
        let margin = if row.len() > 1 {
            row[order[0]] - row[order[1]]
        } else {
            0.0
        };
        positions.push(serde_json::json!({
            "pos": i,
            "in": ids[i],
            "top": top,
            "margin": margin,
        }));
    }
    if let Some(fp) = &full {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(fp)?);
        for row in &per_pos {
            for v in row {
                f.write_all(&v.to_le_bytes())?;
            }
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "model": path.display().to_string(),
            "device": device,
            "mode": mode,
            "n_positions": positions.len(),
            "vocab": per_pos.first().map(|r| r.len()).unwrap_or(0),
            "positions": positions,
        })
    );
    Ok(())
}

/// Probe every backend and report what this machine can actually use.
fn devices() -> Result<()> {
    let hw = onyxine::hwprobe::probe();
    println!("cpu    : {} ({} lanes) simd={}", hw.arch, hw.logical_cores, hw.simd);
    match (hw.ram_total, hw.ram_free) {
        (Some(t), Some(f)) => println!(
            "ram    : {:.1} GB total, {:.1} GB free — os-reserve {:.1} GB, auto expert tier {:.1} GB",
            t as f64 / (1u64 << 30) as f64,
            f as f64 / (1u64 << 30) as f64,
            onyxine::hwprobe::os_reserve_bytes() as f64 / (1u64 << 30) as f64,
            onyxine::hwprobe::auto_ram_tier_bytes() as f64 / (1u64 << 30) as f64,
        ),
        _ => println!("ram    : unknown (OS probe failed)"),
    }
    match onyxine::cuda::Cuda::load() {
        Some(c) => {
            println!(
                "cuda   : present, {} device(s), {} MB VRAM, budget {} MB",
                c.device_count,
                c.total_mb(),
                c.vram_mb().1
            );
            match c.require_ready() {
                Ok(()) => println!("cuda   : kernels ready (all required PTX entries resolved)"),
                Err(reason) => println!("cuda   : kernels NOT usable — {reason}"),
            }
        }
        None => println!("cuda   : unavailable (no driver/toolkit or ONYXINE_CUDA=0)"),
    }
    match onyxine::opencl::OpenCl::load() {
        Some(o) => println!(
            "opencl : ready, {} ({} MB VRAM, budget {} MB)",
            o.device_name,
            o.total_mb,
            o.vram_mb().1
        ),
        None => println!("opencl : unavailable (no OpenCL runtime or ONYXINE_OPENCL=0)"),
    }
    println!("npu    : {}", onyxine::npu::probe());
    Ok(())
}

/// GPU kernel preflight (T0): prove that the embedded PTX in THIS binary
/// exports every kernel the engines require. Exists because v0.2.0 shipped a
/// release zip whose vendored kernels.ptx predated 75 of the required entries
/// and nothing in the pipeline noticed. Release CI runs this against the
/// packaged artifact on a GPU runner; users run it after install.
fn preflight(json: bool) -> Result<()> {
    let version = env!("CARGO_PKG_VERSION");
    let git = onyxine::cuda::build_git_sha();
    let manifest = onyxine::cuda::build_ptx_manifest_sha256();
    let base_arch = onyxine::cuda::build_base_arch();
    match onyxine::cuda::Cuda::load() {
        None => {
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "version": version,
                        "git": git,
                        "ptx_manifest_sha256": manifest,
                        "cuda": "absent",
                        "ready": false,
                    })
                );
            } else {
                println!("onyxine {version} (git {git})");
                println!("ptx manifest sha256: {manifest}");
                println!("cuda   : unavailable (no driver/toolkit or ONYXINE_CUDA=0)");
                println!("status : NOT READY — no CUDA device present");
            }
            std::process::exit(1);
        }
        Some(cu) => {
            let missing = cu.missing_kernels();
            let ready = cu.device_ready();
            let mmq = cu.mmq_available();
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "version": version,
                        "git": git,
                        "ptx_manifest_sha256": manifest,
                        "base_arch": base_arch,
                        "cuda": "present",
                        "cc": format!("{}.{}", cu.cc_major, cu.cc_minor),
                        "devices": cu.device_count,
                        "vram_mb": cu.total_mb(),
                        "ready": ready,
                        "mmq": mmq,
                        "missing_kernels": missing,
                        "missing_count": missing.len(),
                    })
                );
            } else {
                println!("onyxine {version} (git {git})");
                println!("ptx manifest sha256: {manifest}");
                println!(
                    "cuda   : present, {} device(s), cc {}.{}, {} MB VRAM, base-arch floor sm_{}",
                    cu.device_count, cu.cc_major, cu.cc_minor, cu.total_mb(), base_arch
                );
                println!(
                    "mmq    : {}",
                    if mmq { "available" } else { "unavailable (dp4a fallback)" }
                );
                if ready {
                    println!("kernels: all required entries resolved");
                    println!("status : READY");
                } else if missing.is_empty() {
                    println!("kernels: PTX module did not load on this device");
                    println!("status : NOT READY");
                } else {
                    println!("kernels: {} required entries MISSING:", missing.len());
                    for chunk in missing.chunks(6) {
                        println!("         {}", chunk.join(" "));
                    }
                    println!("status : NOT READY");
                }
            }
            if ready {
                Ok(())
            } else {
                std::process::exit(1);
            }
        }
    }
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

use onyxine::cont::{ContEngine, ContEvent, ContRequest};

struct Server {
    model: std::sync::Arc<Model>,
    /// Requests go to the continuous-batching scheduler thread.
    tx: std::sync::mpsc::Sender<ContRequest>,
    template: String,
    /// Wire-visible model id (file stem of the loaded weights).
    model_id: String,
    /// Duty-cycle cap for device load (1.0 = full speed).
    util_cap: f32,
    /// Context length the engine was built with — prompts longer than this
    /// are a client error (400), not a runtime failure.
    ctx: usize,
    /// In-flight requests and their prompt-token total (A11): bounded so
    /// memory cannot grow without limit no matter how fast clients submit.
    inflight_reqs: std::sync::atomic::AtomicUsize,
    inflight_tokens: std::sync::atomic::AtomicUsize,
}

type ServerState = std::sync::Arc<Server>;

/// Sets the request's cancel flag if the handler future is dropped (client
/// disconnected before the response finished).
struct CancelOnDrop(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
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
    // qwen4exp is a hybrid GDN/QSA architecture the generic engine cannot
    // represent (recurrent layers carry no attn_q/attn_k/attn_v tensors);
    // without this dispatch the server used to die during model load, which
    // made the production model unusable from the GUI. The qwen4exp server
    // is serialized single-session — the personal-use shape the GUI drives.
    if gguf_arch(path).as_deref() == Some("qwen4exp") {
        return serve_qwen4exp(path, host, port, template).await;
    }
    if gguf_arch(path).as_deref() == Some("mistral5") {
        return serve_mistral5(path, host, port, template).await;
    }
    let dev = onyxine::gpu::Device::parse(device)?;
    // One model and one engine with a paged KV pool of `parallel` slots:
    // requests share the weights and are decoded as one batched forward per
    // step instead of time-slicing separate engines.
    let model = std::sync::Arc::new(
        Model::open_device_shares(path, dev, gpu_share, vram_share).context("loading model")?,
    );
    let template = if template == "plain" && model.cfg.arch == "muse-glimmer" {
        "muse"
    } else {
        template
    };
    let slots = parallel.max(1);
    let engine = Engine::new_batched(model.clone(), ctx, slots, kv_int8, expert_cache_mb)?;
    println!("[+] device: {}", model.device_description());
    let (tx, rx) = std::sync::mpsc::channel::<ContRequest>();
    let sched = std::thread::Builder::new()
        .name("onyxine-scheduler".to_string())
        .spawn(move || {
            let mut cont = ContEngine::new(engine);
            loop {
                loop {
                    match rx.try_recv() {
                        Ok(req) => cont.submit(req),
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            let _ = cont.run_until_idle();
                            return;
                        }
                    }
                }
                if cont.has_work() {
                    if let Err(e) = cont.step() {
                        eprintln!("[scheduler] step failed: {e}");
                        cont.fail_all(&format!("{e}"));
                    }
                } else {
                    match rx.recv() {
                        Ok(req) => cont.submit(req),
                        Err(_) => return,
                    }
                }
            }
        })
        .context("spawning scheduler thread")?;
    // The scheduler owns the engine and exits when the last sender drops;
    // keep the join handle detached, the process exit cleans it up.
    drop(sched);
    let state = std::sync::Arc::new(Server {
        model,
        tx,
        template: template.to_string(),
        model_id: model_id_from_path(path),
        util_cap,
        ctx,
        inflight_reqs: std::sync::atomic::AtomicUsize::new(0),
        inflight_tokens: std::sync::atomic::AtomicUsize::new(0),
    });
    let app = axum::Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/models", get(models_cont))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        // Permissive CORS: the server only ever binds localhost, and the
        // Tauri webview origin differs from 127.0.0.1 — without this the
        // GUI's fetch() calls are blocked as cross-origin.
        .layer(tower_http::cors::CorsLayer::permissive())
        .with_state(state);
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("binding {addr}"))?;
    println!("[+] onyxine serving on http://{addr} (template {template}, continuous batching, {slots} slots)");
    axum::serve(listener, app).await?;
    Ok(())
}

/// Model identity for wire responses: the file stem of the loaded weights —
/// a real per-deployment id rather than a brand hardcode (T5-01 direction;
/// the OpenAI contract echoes this id back in completions when the client
/// did not name a model).
fn model_id_from_path(path: &std::path::Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string()
}

async fn models_cont(
    axum::extract::State(state): axum::extract::State<ServerState>,
) -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({
        "object": "list",
        "data": [{"id": state.model_id.as_str(), "object": "model", "owned_by": "local"}],
        // T7-09 wire transition: namespaced extension key identifying the
        // engine build. `x_`-prefixed keys are the OpenAI-spec-compliant way
        // to carry vendor extensions; clients that do not know it ignore it.
        "x_onyxine": {"engine": "onyxine", "version": env!("CARGO_PKG_VERSION")}
    }))
}

async fn models_q4(
    axum::extract::State(state): axum::extract::State<Q4ServerState>,
) -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({
        "object": "list",
        "data": [{"id": state.model_id.as_str(), "object": "model", "owned_by": "local"}],
        // T7-09 wire transition: namespaced extension key identifying the
        // engine build. `x_`-prefixed keys are the OpenAI-spec-compliant way
        // to carry vendor extensions; clients that do not know it ignore it.
        "x_onyxine": {"engine": "onyxine", "version": env!("CARGO_PKG_VERSION")}
    }))
}

// ---- qwen4exp serialized server -----------------------------------------
//
// The continuous-batching machinery above is tied to the generic Engine's
// paged-KV forward and cannot drive the hybrid GDN/QSA reference engine.
// This server instead serializes requests through one persistent Q4Exp
// session — the single-user shape the GUI actually produces — and reuses
// the running state across turns: when the new prompt is a pure extension
// of the token stream already inside the recurrent/KV state (the normal
// chat growth pattern), only the suffix delta is prefilled instead of the
// whole history. A mismatch (edited history, new conversation) resets the
// state and re-prefills from scratch. Correctness invariant: `processed`
// always equals exactly the tokens inside the state, nothing else.

struct Q4Session {
    st: onyxine::qwen4exp::Q4State,
    processed: Vec<u32>,
    /// Byte-exact text representation of `processed` for prefix alignment:
    /// the last prompt text plus every generated token's decoded bytes.
    /// Reuse compares at TEXT level because retokenizing the assistant's
    /// own output is not id-injective at BPE merge boundaries — the ids
    /// diverge even when the conversation text is byte-identical, and the
    /// id-level LCP then throws away a perfectly reusable session.
    text_form: Vec<u8>,
    /// Prompt-end rewind checkpoint captured when the last prefill finished.
    /// Agentic clients do not byte-echo the generation (think re-channeling,
    /// markup normalization), so full-text alignment almost never engages
    /// for them — but their static prefix is stable, and rewinding to the
    /// prompt end re-prefills only the generation echo + new content.
    ckpt: Option<onyxine::qwen4exp::PromptCkpt>,
}

struct Q4Job {
    ids: Vec<u32>,
    segments: Vec<(String, bool)>,
    params: onyxine::sample::GenParams,
    tx: tokio::sync::mpsc::Sender<StreamMsg>,
}

struct Q4Server {
    tok: onyxine::tokenizer::Tokenizer,
    bos: Option<u32>,
    template: String,
    job_tx: std::sync::mpsc::Sender<Q4Job>,
    /// Wire-visible model id (file stem of the loaded weights).
    model_id: String,
}

type Q4ServerState = std::sync::Arc<Q4Server>;


/// mistral5 serving: same serialized single-session shape as qwen4exp — one
/// driver thread owns the engine forever, axum handlers queue jobs through a
/// channel. The devfull equipment (expert placement, device weights) is built
/// once at startup; per-job state resets reuse the recurrent-state zeroing
/// the device layer already exposes. No prefix reuse yet: every job prefills
/// its full token list — correct first, fast later.
async fn serve_mistral5(path: &PathBuf, host: &str, port: u16, template: &str) -> Result<()> {
    use axum::routing::{get, post};
    use onyxine::mistral5::{M5Ctx, M5Weights};

    m5_popularity_env(path);
    let gg = Gguf::open(path)?;
    let tok = Tokenizer::from_gguf(&gg)?;
    let bos = gg.get_u64("tokenizer.ggml.bos_token_id").map(|b| b as u32);
    drop(gg);

    let (job_tx, job_rx) = std::sync::mpsc::channel::<Q4Job>();
    let path2 = path.clone();
    std::thread::Builder::new()
        .name("mistral5-driver".into())
        .spawn(move || {
            let gg = match Gguf::open(&path2) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("[mistral5-server] gguf open failed: {e}");
                    return;
                }
            };
            let cfg = match onyxine::mistral5::M5Config::from_gguf(&gg) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("[mistral5-server] config parse failed: {e}");
                    return;
                }
            };
            let cuda = if onyxine::envcfg::var_os("M5_NOGPU").is_some() {
                None
            } else {
                match onyxine::cuda::Cuda::load_gated("mistral5-server") {
                    Ok(c) => c.map(std::sync::Arc::new),
                    Err(e) => {
                        eprintln!("[mistral5-server] {e}");
                        return;
                    }
                }
            };
            let g2 = match Gguf::open(&path2) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("[mistral5-server] gguf reopen failed: {e}");
                    return;
                }
            };
            let w = M5Weights { g: g2, cuda };
            let gg3 = Gguf::open(&path2).expect("reopening gguf for driver tokenizer");
            let dtok = Tokenizer::from_gguf(&gg3).expect("driver tokenizer");
            // device equipment once — placement uploads dominate startup
            // and must never repeat per request
            let equipped = m5_setup_devfull(&w, &cfg);
            let mut dev = equipped.dev;
            let mut exgpu = equipped.exgpu;
            eprintln!("[mistral5-server] driver ready");
            while let Ok(job) = job_rx.recv() {
                // fresh host state per job; equipment migrates in and back out
                let mut ctx = M5Ctx::new(cfg.clone());
                ctx.dev = dev.take();
                ctx.exgpu = exgpu.take();
                if let Some(d) = &ctx.dev {
                    d.reset_state();
                }
                let r = m5_drive(&w, &dtok, &mut ctx, &job.ids, &job.params, |bytes| {
                    job.tx.blocking_send(StreamMsg::Text(String::from_utf8_lossy(bytes).to_string())).is_ok()
                });
                dev = ctx.dev.take();
                exgpu = ctx.exgpu.take();
                drop(ctx);
                match r {
                    Ok((pt, ct, finish)) => {
                        let _ = job.tx.blocking_send(StreamMsg::Done { prompt_tokens: pt, completion_tokens: ct, finish });
                    }
                    Err(e) => {
                        let _ = job.tx.blocking_send(StreamMsg::Err(format!("{e}")));
                    }
                }
                let _ = job.tx.blocking_send(StreamMsg::End);
            }
        })
        .context("spawning mistral5 driver thread")?;

    let state: Q4ServerState = std::sync::Arc::new(Q4Server {
        tok,
        bos,
        template: template.to_string(),
        job_tx,
        model_id: model_id_from_path(path),
    });
    let app = axum::Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/models", get(models_q4))
        .route("/v1/chat/completions", post(q4_chat_completions))
        .route("/v1/completions", post(q4_completions))
        .layer(tower_http::cors::CorsLayer::permissive())
        .with_state(state);
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("binding {addr}"))?;
    println!("[+] onyxine serving mistral5 on http://{addr} (serialized single session, devfull)");
    axum::serve(listener, app).await?;
    Ok(())
}

/// One generation inside the mistral5 driver: serial prefill over the prompt
/// ids, then decode with the same sampling/stop/utf8 rules as the CLI. The
/// sink receives valid-utf8 chunks; false means the client hung up.
fn m5_drive(
    w: &onyxine::mistral5::M5Weights,
    tok: &onyxine::tokenizer::Tokenizer,
    ctx: &mut onyxine::mistral5::M5Ctx,
    ids: &[u32],
    params: &onyxine::sample::GenParams,
    mut sink: impl FnMut(&[u8]) -> bool,
) -> Result<(usize, usize, &'static str)> {
    use onyxine::sample::Sampler;
    if ids.is_empty() {
        anyhow::bail!("empty prompt");
    }
    let t0 = std::time::Instant::now();
    let n_embd = ctx.cfg.n_embd;
    let devfull = onyxine::mistral5::m5_devfull_enabled();
    let mut logits = Vec::new();
    let mut pos = 0usize;
    for &t in ids {
        let emb = w.embedding_row(t, n_embd)?;
        logits = if devfull {
            match ctx.forward_step_dev(w, &emb, pos) {
                Some(l) => l,
                None => ctx.forward_step(w, &emb, pos)?,
            }
        } else {
            ctx.forward_step(w, &emb, pos)?
        };
        pos += 1;
    }
    let prefill_n = ids.len();
    eprintln!("[m5job] prefill {prefill_n} tok in {:.1}s", t0.elapsed().as_secs_f64());

    // OpenAI-contract max_tokens=0: the client asked for usage accounting
    // only — no generation at all, hence no sampling and no extra forwards.
    if params.max_tokens == 0 {
        return Ok((prefill_n, 0, "length"));
    }
    let mut sampler = Sampler::new(params.seed);
    let mut recent: Vec<u32> = Vec::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut out_bytes: Vec<u8> = Vec::new();
    let stop_bytes: Vec<Vec<u8>> = params.stop.iter().map(|s| s.clone().into_bytes()).collect();
    let mut generated = 0usize;
    let mut finish = "length";
    loop {
        let next = if params.temperature <= 0.0 {
            onyxine::sample::greedy(&logits, params, &recent)
        } else {
            sampler.sample(&logits, params, &recent)
        };
        if tok.is_stop(next) {
            finish = "stop";
            break;
        }
        let piece = tok.decode_bytes(&[next]);
        out_bytes.extend_from_slice(&piece);
        pending.extend_from_slice(&piece);
        let mut good = pending.len();
        while good > 0 && std::str::from_utf8(&pending[..good]).is_err() {
            good -= 1;
        }
        if good == 0 && pending.len() >= 4 {
            good = pending.len();
        }
        if good > 0 {
            let chunk: Vec<u8> = pending.drain(..good).collect();
            if !sink(&chunk) {
                finish = "stop";
                break;
            }
        }
        recent.push(next);
        generated += 1;
        // The forward of an emitted token only feeds the NEXT sampling step —
        // when generation ends here (length cap or stop string) it is a pure
        // waste of a full model pass. Check before, not after (T1-07).
        if generated >= params.max_tokens {
            break;
        }
        if stop_bytes.iter().any(|s| !s.is_empty() && out_bytes.len() >= s.len() && out_bytes.ends_with(s)) {
            finish = "stop";
            break;
        }
        let emb = w.embedding_row(next, n_embd)?;
        logits = if devfull {
            match ctx.forward_step_dev(w, &emb, pos) {
                Some(l) => l,
                None => ctx.forward_step(w, &emb, pos)?,
            }
        } else {
            ctx.forward_step(w, &emb, pos)?
        };
        pos += 1;
    }
    if !pending.is_empty() {
        let rest = pending.clone();
        sink(&rest);
    }
    eprintln!("[m5job] done: finish={finish} generated={generated} in {:.1}s", t0.elapsed().as_secs_f64());
    Ok((prefill_n, generated, finish))
}

async fn serve_qwen4exp(path: &PathBuf, host: &str, port: u16, template: &str) -> Result<()> {
    use axum::routing::{get, post};
    use onyxine::qwen4exp::{Q4Exp, Q4State};

    // Q4Exp holds raw CUDA pointers and is deliberately !Send/!Sync. Rather
    // than papering over that with unsafe impls, the engine never crosses
    // threads at all: one driver thread loads it, owns it and the session
    // state forever, and axum handlers communicate through channels. Jobs
    // queue in arrival order inside the channel — exactly the serialization
    // the single-user GUI shape needs, with no locking anywhere.
    //
    // Serve defaults to the devres deadlock-hardened cache mode (cb2c047):
    // a long-running server cannot afford the eviction cache — eviction
    // invalidates expert pointers that in-flight resolution still consumes,
    // churn evicts even the pre-admitted shared experts (they then re-miss
    // into DMA-starved uploads mid-token), and runtime cudaMalloc blocks
    // behind spinning doorbells on WDDM. CLI/bench harnesses keep the
    // opt-in semantics for A/B; explicit ONYXINE_Q4_NODEVRES opts out.
    if onyxine::envcfg::var_os("Q4_DEVRES").is_none()
        && onyxine::envcfg::var_os("Q4_NODEVRES").is_none()
    {
        std::env::set_var("ONYXINE_Q4_DEVRES", "1");
    }
    // Windowed prefill is incompatible with popularity auto-prewarm in the
    // hardened slab cache: speculative admissions fill slab space that the
    // window's demand-union experts then cannot be admitted into, surfacing
    // as hard 'win moe incomplete' failures mid-prefill (measured: default
    // config fails the very first large prompt; noprewarm sustains 100 tok/s
    // prefill with zero failures). Serve therefore defaults prewarm off when
    // windowed prefill is active; explicit ONYXINE_Q4_PREWARM re-enables
    // it for operators pairing with the experimental WINDEVRES resolution
    // path, whose scratch fallback tolerated prewarm in sustained probing.
    if onyxine::envcfg::var_os("Q4_NOWINPF").is_none()
        && onyxine::envcfg::var_os("Q4_NOPREWARM").is_none()
        && onyxine::envcfg::var_os("Q4_PREWARM").is_none()
    {
        std::env::set_var("ONYXINE_Q4_NOPREWARM", "1");
    }
    // Slab saturation over server lifetime is the second hard-failure mode:
    // demand admissions accumulate monotonically in the no-evict hardened
    // slab, and a long/diverse enough prompt stream eventually cannot admit —
    // surfacing as 'win moe incomplete' even at the very first window of a
    // job (measured: production server fails an 11k-token prompt at l0 p2
    // after sustained load, while a fresh server completes the same prompt).
    // The WINDEVRES resolution path carries the scratch fallback: experts
    // that cannot slab-admit still resolve through scratch memory — degraded
    // but never fatal. Serve opts into it by default; ONYXINE_Q4_NOWINDEVRES
    // opts out for A/B. Sustained probing: 11/11 jobs with prewarm even
    // active, zero incompletes.
    if onyxine::envcfg::var_os("Q4_NOWINPF").is_none()
        && onyxine::envcfg::var_os("Q4_WINDEVRES").is_none()
        && onyxine::envcfg::var_os("Q4_NOWINDEVRES").is_none()
    {
        std::env::set_var("ONYXINE_Q4_WINDEVRES", "1");
    }
    let gg = Gguf::open(path)?;
    let tok = Tokenizer::from_gguf(&gg)?;
    let bos = gg.get_u64("tokenizer.ggml.bos_token_id").map(|b| b as u32);
    drop(gg);

    let (job_tx, job_rx) = std::sync::mpsc::channel::<Q4Job>();
    let path2 = path.clone();
    std::thread::Builder::new()
        .name("qwen4exp-driver".into())
        .spawn(move || {
            let eng = match Q4Exp::load(&path2) {
                Ok(e) => std::sync::Arc::new(e),
                Err(e) => {
                    eprintln!("[qwen4exp-server] model load failed: {e}");
                    return;
                }
            };
            let mut sess = Q4Session {
                st: Q4State::new(&eng.cfg),
                processed: Vec::new(),
                text_form: Vec::new(),
                ckpt: None,
            };
            eprintln!("[qwen4exp-server] driver ready");
            let gg2 = Gguf::open(&path2).expect("reopening gguf for driver tokenizer");
            let dtok = Tokenizer::from_gguf(&gg2).expect("driver tokenizer");
            while let Ok(job) = job_rx.recv() {
                let r = q4_drive(&eng, &dtok, &mut sess, &job.ids, &job.segments, &job.params, |bytes| {
                    job.tx.blocking_send(StreamMsg::Text(String::from_utf8_lossy(bytes).to_string())).is_ok()
                });
                match r {
                    Ok((pt, ct, finish)) => {
                        let _ = job.tx.blocking_send(StreamMsg::Done {
                            prompt_tokens: pt,
                            completion_tokens: ct,
                            finish,
                        });
                    }
                    Err(e) => {
                        let _ = job.tx.blocking_send(StreamMsg::Err(format!("{e}")));
                    }
                }
                let _ = job.tx.blocking_send(StreamMsg::End);
            }
        })
        .context("spawning qwen4exp driver thread")?;

    let state: Q4ServerState = std::sync::Arc::new(Q4Server {
        tok,
        bos,
        template: template.to_string(),
        job_tx,
        model_id: model_id_from_path(path),
    });
    let app = axum::Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/models", get(models_q4))
        .route("/v1/chat/completions", post(q4_chat_completions))
        .route("/v1/completions", post(q4_completions))
        .layer(tower_http::cors::CorsLayer::permissive())
        .with_state(state);
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("binding {addr}"))?;
    println!("[+] onyxine serving qwen4exp on http://{addr} (serialized single session, prefix reuse)");
    axum::serve(listener, app).await?;
    Ok(())
}

/// Encode segments for the qwen4exp server — same markup rules as the
/// generic path: markup segments parse control tokens, content stays literal.
fn q4_encode(state: &Q4Server, segments: &[(String, bool)]) -> Result<Vec<u32>> {
    let mut ids = state.tok.encode_segments(segments);
    if let Some(b) = state.bos {
        ids.insert(0, b);
    }
    if ids.is_empty() {
        anyhow::bail!("empty prompt");
    }
    Ok(ids)
}

/// Drive one full generation inside the session lock. Runs on a blocking
/// thread: forward() is synchronous CPU/GPU work. Token pieces are pushed
/// Is byte offset `off` strictly inside a `<|...|>` control-token span?
fn inside_control_token(bytes: &[u8], off: usize) -> bool {
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'<' && bytes[i + 1] == b'|' {
            let mut j = i + 2;
            while j + 1 < bytes.len() && !(bytes[j] == b'|' && bytes[j + 1] == b'>') {
                j += 1;
            }
            if j + 1 < bytes.len() {
                if off > i && off < j + 2 {
                    return true;
                }
                i = j + 2;
                continue;
            }
        }
        i += 1;
    }
    false
}

/// into `sink` as they become valid UTF-8; the return value is the finish
/// reason plus usage counters. The session's `processed` invariant is
/// maintained token-for-token with what the state actually consumed.
fn q4_drive(
    eng: &onyxine::qwen4exp::Q4Exp,
    tok: &onyxine::tokenizer::Tokenizer,
    sess: &mut Q4Session,
    ids: &[u32],
    segments: &[(String, bool)],
    params: &onyxine::sample::GenParams,
    mut sink: impl FnMut(&[u8]) -> bool,
) -> Result<(usize, usize, &'static str)> {
    use onyxine::sample::Sampler;

    // Prefix reuse: the session state is valid for exactly `processed`.
    // First try TEXT-level alignment: the reconstruction the client sends
    // is byte-identical at text level even when BPE retokenization diverges
    // at merge boundaries, so a text-prefix match means the whole session is
    // reusable and only the genuinely-new suffix needs tokenizing+prefill.
    let prompt_text: Vec<u8> = segments.iter().flat_map(|(t, _)| t.as_bytes().iter().copied()).collect();
    let mut suffix_ids: Option<Vec<u32>> = None;
    let mut delta_start = 0usize;
    if !sess.processed.is_empty() && onyxine::envcfg::var_os("REUSEDBG").is_some() {
        let sw = prompt_text.starts_with(&sess.text_form);
        let diff = sess.text_form.iter().zip(prompt_text.iter()).position(|(a, b)| a != b);
        eprintln!("[reusedbg] tf_len={} prompt_len={} starts_with={} first_diff={:?}",
            sess.text_form.len(), prompt_text.len(), sw, diff);
        if let Some(d) = diff {
            let lo = d.saturating_sub(10);
            eprintln!("[reusedbg] tf_ctx={:?} prompt_ctx={:?}",
                String::from_utf8_lossy(&sess.text_form[lo..(d + 12).min(sess.text_form.len())]),
                String::from_utf8_lossy(&prompt_text[lo..(d + 12).min(prompt_text.len())]));
        }
    }
    // Maximal alignment: the whole text form (prompt + generation echo) is a
    // byte-prefix of the new prompt — byte-exact clients (the GUI) append
    // directly at the generation end. Checkpoint alignment: only the static
    // prompt prefix matches — the normal shape for agentic clients that
    // re-render history — rewind the recurrent state to the prompt end and
    // re-prefill just the generation echo + new content.
    let mut rewind_ckpt = false;
    let align: Option<(usize, usize)> = if !sess.processed.is_empty()
        && sess.text_form.len() < prompt_text.len()
        && prompt_text.starts_with(&sess.text_form)
    {
        Some((sess.text_form.len(), sess.processed.len()))
    } else if !sess.processed.is_empty() {
        match &sess.ckpt {
            Some(ckpt) => {
                let pb = ckpt.prompt_bytes.min(sess.text_form.len());
                if pb > 0 && pb < prompt_text.len() && prompt_text.starts_with(&sess.text_form[..pb]) {
                    rewind_ckpt = true;
                    Some((pb, ckpt.prompt_tokens))
                } else {
                    None
                }
            }
            None => None,
        }
    } else {
        None
    };
    if let Some((want, tok_start)) = align
    {
        // locate the segment boundary at the aligned length. The assistant
        // content always ends where template markup resumes, so a proper
        // boundary exists in the structured chat pattern; raw completion
        // prompts are a single literal segment — splitting inside one is
        // sound because literal text carries no control-token structure, and
        // the regenerated suffix still decodes to exactly the prompt bytes.
        let mut acc = 0usize;
        let mut boundary: Option<usize> = None;
        let mut split: Option<(usize, usize)> = None; // (segment idx, byte offset)
        for (i, (t, markup)) in segments.iter().enumerate() {
            if acc == want {
                boundary = Some(i);
                break;
            }
            if acc + t.len() > want {
                let off = want - acc;
                // markup segments may also split: generation ends where the
                // template markup resumes, so the cut practically never lands
                // inside control-token text — but verify, since a control
                // token torn in half would parse as meaningless pieces
                if t.is_char_boundary(off) && !inside_control_token(t.as_bytes(), off) {
                    split = Some((i, off));
                }
                break;
            }
            acc += t.len();
        }
        if boundary.is_none() && split.is_none() && acc == want {
            boundary = Some(segments.len());
        }
        let suffix_segs: Vec<(String, bool)> = if let Some(bi) = boundary {
            segments[bi..].to_vec()
        } else if let Some((si, off)) = split {
            let mut v = vec![(segments[si].0[off..].to_string(), segments[si].1)];
            v.extend_from_slice(&segments[si + 1..]);
            v
        } else {
            Vec::new()
        };
        if onyxine::envcfg::var_os("REUSEDBG").is_some() {
            eprintln!("[reusedbg] boundary={:?} split={:?} segs={}", boundary, split, suffix_segs.len());
        }
        if !suffix_segs.is_empty() {
            let suf = tok.encode_segments(&suffix_segs);
            if onyxine::envcfg::var_os("REUSEDBG").is_some() {
                eprintln!("[reusedbg] suffix_ids={}", suf.len());
            }
            if !suf.is_empty() {
                suffix_ids = Some(suf);
                delta_start = tok_start;
            }
        }
    }
    if suffix_ids.is_none() {
        // id-level fallback: pure extension reuse, anything else resets.
        // An EXACT repeat (delta would be empty) must reset too: with no
        // prompt token consumed there are no logits to seed sampling from,
        // and the state-position bookkeeping would desync.
        let lcp = ids
            .iter()
            .zip(sess.processed.iter())
            .take_while(|(a, b)| a == b)
            .count();
        delta_start = if !sess.processed.is_empty() && lcp == sess.processed.len() && lcp < ids.len() {
            lcp
        } else {
            0
        };
    }
    if delta_start == 0 {
        sess.st = onyxine::qwen4exp::Q4State::new(&eng.cfg);
        sess.processed.clear();
        sess.text_form.clear();
        sess.ckpt = None;
    } else if rewind_ckpt {
        if let Some(ckpt) = sess.ckpt.take() {
            match eng.restore_prompt_ckpt(&mut sess.st, &ckpt) {
                Ok(()) => {
                    sess.processed.truncate(ckpt.prompt_tokens);
                    eprintln!("[q4job] ckpt-rewind to {} tokens ({} bytes)", ckpt.prompt_tokens, ckpt.prompt_bytes);
                }
                Err(e) => {
                    eprintln!("[q4job] ckpt-rewind failed: {e} — full reset");
                    sess.st = onyxine::qwen4exp::Q4State::new(&eng.cfg);
                    sess.processed.clear();
                    sess.text_form.clear();
                    delta_start = 0;
                    suffix_ids = None;
                }
            }
        }
    }
    let reused = delta_start;
    // the token sequence this drive will prefill: normally the tail of the
    // caller-encoded ids; with text alignment the freshly-encoded suffix
    let prefill_ids: Vec<u32> = match &suffix_ids {
        Some(s) => s.clone(),
        None => ids[delta_start..].to_vec(),
    };

    let t_drive = std::time::Instant::now();
    let nprefill = prefill_ids.len();
    eprintln!("[q4job] start: ids={} reused={} prefill={} processed={} textalign={}", ids.len(), reused, nprefill, sess.processed.len(), suffix_ids.is_some());
    let mut logits = Vec::new();
    let mut pf = 0usize;
    // Windowed prefill: chunks of up to win_n positions through forward_win
    // instead of the strictly-sequential loop. Besides the kernel-launch
    // amortization, the windowed device attention path avoids the sequential
    // host-side attention regime whose per-token cost grows with position —
    // measured seq throughput halves from 635 to 2563 tokens of context while
    // the windowed path holds. forward_win falls back to sequential internally
    // when device workspaces are unavailable, so this is safe on every engine
    // configuration. Opt out with ONYXINE_Q4_NOWINPF for A/B.
    let winpf = onyxine::envcfg::var_os("Q4_NOWINPF").is_none();
    let win_n: usize = onyxine::envcfg::var("Q4_WINN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4)
        .clamp(1, 4); // hc_upmix_win register cap: npos <= 4
    if winpf && nprefill > 1 {
        let mut it = prefill_ids.as_slice();
        while !it.is_empty() {
            let n = it.len().min(win_n);
            let (head, tail) = it.split_at(n);
            let batch = eng.forward_win(&mut sess.st, head)?;
            logits = batch.into_iter().last().unwrap_or_default();
            sess.processed.extend_from_slice(head);
            pf += head.len();
            if pf % 64 == 0 || pf == nprefill {
                eprintln!("[q4job] prefill {pf}/{nprefill} at {:.1}s", t_drive.elapsed().as_secs_f64());
            }
            it = tail;
        }
    } else {
        for &t in &prefill_ids {
            logits = eng.forward(&mut sess.st, t)?;
            sess.processed.push(t);
            pf += 1;
            if pf % 32 == 0 {
                eprintln!("[q4job] prefill {pf}/{nprefill} at {:.1}s", t_drive.elapsed().as_secs_f64());
            }
        }
    }
    eprintln!("[q4job] prefill done in {:.1}s", t_drive.elapsed().as_secs_f64());
    // the consumed prompt stream's text form is exactly the incoming prompt
    // text — the representation future reconstructions will byte-match against
    sess.text_form = prompt_text.clone();
    // capture the prompt-end rewind checkpoint: the recurrent state as of the
    // end of THIS prompt, before generation advances it. Next turn's static
    // prefix alignment rewinds here instead of re-prefilling everything.
    sess.ckpt = eng.capture_prompt_ckpt(&sess.st).map(|mut c| {
        c.prompt_bytes = prompt_text.len();
        c.prompt_tokens = sess.processed.len();
        c
    });
    if ids.is_empty() {
        anyhow::bail!("empty prompt");
    }

    let mut sampler = Sampler::new(params.seed);
    let mut recent: Vec<u32> = Vec::new();
    let stop_bytes: Vec<Vec<u8>> = params.stop.iter().map(|s| s.clone().into_bytes()).collect();
    let mut out_bytes: Vec<u8> = Vec::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut generated = 0usize;
    let mut finish = "length";

    for _ in 0..params.max_tokens {
        let next = if params.temperature <= 0.0 {
            onyxine::sample::greedy(&logits, params, &recent)
        } else {
            sampler.sample(&logits, params, &recent)
        };
        if tok.is_stop(next) {
            finish = "stop";
            break;
        }
        let piece = tok.decode_bytes(&[next]);
        out_bytes.extend_from_slice(&piece);
        // Emit the longest valid-UTF-8 prefix; keep the tail buffered so
        // multi-byte characters never split across chunks.
        pending.extend_from_slice(&piece);
        let mut good = pending.len();
        while good > 0 && std::str::from_utf8(&pending[..good]).is_err() {
            good -= 1;
        }
        // from_utf8 fails on truncated trailing sequences too, so back off
        // at most 3 bytes — anything longer means real corruption, emit it.
        if good == 0 && pending.len() >= 4 {
            good = pending.len();
        }
        if good > 0 {
            let chunk: Vec<u8> = pending.drain(..good).collect();
            if !sink(&chunk) {
                finish = "stop";
                break;
            }
        }
        // consume every emitted token into the session state immediately —
        // the processed invariant then covers the whole emitted stream even
        // when generation ends by length or a byte stop-sequence, which the
        // text-level reuse alignment depends on for an exact boundary
        logits = eng.forward(&mut sess.st, next)?;
        sess.processed.push(next);
        sess.text_form.extend_from_slice(&piece);
        if stop_bytes.iter().any(|s| !s.is_empty() && out_bytes.len() >= s.len() && out_bytes.ends_with(s)) {
            finish = "stop";
            break;
        }
        recent.push(next);
        generated += 1;
        if generated % 32 == 0 {
            eprintln!("[q4job] decode {generated} at {:.1}s", t_drive.elapsed().as_secs_f64());
        }
        if generated >= params.max_tokens {
            break;
        }
    }
    if !pending.is_empty() {
        let rest = pending.clone();
        sink(&rest);
    }
    eprintln!("[q4job] done: finish={finish} generated={generated} in {:.1}s", t_drive.elapsed().as_secs_f64());
    Ok((reused + nprefill, generated, finish))
}

async fn q4_run_request(
    state: Q4ServerState,
    segments: Vec<(String, bool)>,
    params: onyxine::sample::GenParams,
    model_id: String,
    chat: bool,
    stream: bool,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    use tokio_stream::StreamExt;
    let ids = match q4_encode(&state, &segments) {
        Ok(v) => v,
        Err(e) => return error_json(&format!("tokenize: {e}")).into_response(),
    };
    // Queue the job; concurrent requests serialize inside the channel in
    // arrival order. 128 chunks of backlog is minutes of generated text —
    // a client slower than that has effectively disconnected anyway.
    let (tx, rx) = tokio::sync::mpsc::channel::<StreamMsg>(128);
    if state.job_tx.send(Q4Job { ids, segments, params, tx }).is_err() {
        return error_json("generation failed: driver thread is not running").into_response();
    }
    if !stream {
        let mut rx = rx;
        let mut text = String::new();
        let mut usage = (0usize, 0usize);
        let mut finish = "stop";
        while let Some(msg) = rx.recv().await {
            match msg {
                StreamMsg::Text(c) => text.push_str(&c),
                StreamMsg::Done { prompt_tokens, completion_tokens, finish: f } => {
                    usage = (prompt_tokens, completion_tokens);
                    finish = f;
                }
                StreamMsg::Err(e) => return error_json(&format!("generation failed: {e}")).into_response(),
                StreamMsg::End => break,
                _ => {}
            }
        }
        let (pt, ct) = usage;
        let body = if chat {
            serde_json::json!({
                "id": unique_id("chatcmpl"),
                "object": "chat.completion",
                "created": now_secs(),
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish
                }],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
            })
        } else {
            serde_json::json!({
                "id": unique_id("cmpl"),
                "object": "text_completion",
                "created": now_secs(),
                "model": model_id,
                "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
            })
        };
        return axum::Json(body).into_response();
    }
    // Streaming: the driver already emits exactly the message sequence the
    // SSE mapping needs — forward the channel verbatim.
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx).map(move |msg| {
        let event = match msg {
            StreamMsg::End => axum::response::sse::Event::default().data("[DONE]"),
            StreamMsg::Done { finish, prompt_tokens, completion_tokens } => {
                // usage rides the finish chunk: clients scanning any chunk
                // for `usage` find it, and the extra keys are tolerated by
                // stricter readers — wire order stays deltas → finish → [DONE]
                let usage = serde_json::json!({
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                });
                let payload = if chat {
                    serde_json::json!({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage})
                } else {
                    serde_json::json!({"choices": [{"index": 0, "text": "", "finish_reason": finish}], "usage": usage})
                };
                axum::response::sse::Event::default().data(payload.to_string())
            }
            StreamMsg::Finish(finish) => {
                let payload = if chat {
                    serde_json::json!({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
                } else {
                    serde_json::json!({"choices": [{"index": 0, "text": "", "finish_reason": finish}]})
                };
                axum::response::sse::Event::default().data(payload.to_string())
            }
            StreamMsg::Reasoning(chunk) => {
                let payload = if chat {
                    serde_json::json!({"choices": [{"index": 0, "delta": {"reasoning_content": chunk}, "finish_reason": null}]})
                } else {
                    serde_json::json!({"choices": [{"index": 0, "text": "", "reasoning_content": chunk, "finish_reason": null}]})
                };
                axum::response::sse::Event::default().data(payload.to_string())
            }
            StreamMsg::Err(e) => {
                let payload = serde_json::json!({"error": {"message": e, "type": "internal_error"}});
                axum::response::sse::Event::default().event("error").data(payload.to_string())
            }
            StreamMsg::Text(chunk) => {
                let payload = if chat {
                    serde_json::json!({"choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": null}]})
                } else {
                    serde_json::json!({"choices": [{"index": 0, "text": chunk, "finish_reason": null}]})
                };
                axum::response::sse::Event::default().data(payload.to_string())
            }
        };
        Ok::<_, std::convert::Infallible>(event)
    });
    axum::response::sse::Sse::new(stream).into_response()
}

async fn q4_chat_completions(
    axum::extract::State(state): axum::extract::State<Q4ServerState>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> axum::response::Response {
    let segments = render_segments(&body, &state.template);
    let params = params_from(&body, 0.0);
    let model_id = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(state.model_id.as_str())
        .to_string();
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    q4_run_request(state, segments, params, model_id, true, stream).await
}

async fn q4_completions(
    axum::extract::State(state): axum::extract::State<Q4ServerState>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> axum::response::Response {
    let segments = render_segments(&body, &state.template);
    let params = params_from(&body, 0.0);
    let model_id = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(state.model_id.as_str())
        .to_string();
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    q4_run_request(state, segments, params, model_id, false, stream).await
}

async fn chat_completions(
    axum::extract::State(state): axum::extract::State<ServerState>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let segments = render_segments(&body, &state.template);
    let params = params_from(&body, state.util_cap);
    let model_id = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(state.model_id.as_str())
        .to_string();
    if body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false) {
        return stream_completion(state, segments, params, model_id, true);
    }
    let ids = match prepare_ids(&state, &segments) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match complete(state, ids, params).await {
        Ok((text, reasoning, pt, ct, finish)) => axum::Json(serde_json::json!({
            "id": unique_id("chatcmpl"),
            "object": "chat.completion",
            "created": now_secs(),
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text, "reasoning_content": reasoning},
                "finish_reason": finish
            }],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
        }))
        .into_response(),
        Err(e) => error_json(&format!("generation failed: {e}")).into_response(),
    }
}

async fn completions(
    axum::extract::State(state): axum::extract::State<ServerState>,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let segments = render_segments(&body, &state.template);
    let params = params_from(&body, state.util_cap);
    let model_id = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(state.model_id.as_str())
        .to_string();
    if body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false) {
        return stream_completion(state, segments, params, model_id, false);
    }
    let ids = match prepare_ids(&state, &segments) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match complete(state, ids, params).await {
        Ok((text, _reasoning, pt, ct, finish)) => axum::Json(serde_json::json!({
            "id": unique_id("cmpl"),
            "object": "text_completion",
            "created": now_secs(),
            "model": model_id,
            "choices": [{"index": 0, "text": text, "finish_reason": finish}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
        }))
        .into_response(),
        Err(e) => error_json(&format!("generation failed: {e}")).into_response(),
    }
}

fn error_json(msg: &str) -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({"error": {"message": msg, "type": "internal_error"}}))
}

fn random_seed() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CTR: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e3779b97f4a7c15);
    nanos ^ (std::process::id() as u64).rotate_left(32) ^ CTR.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9e3779b97f4a7c15)
}

/// Unique response id per request — the audit found one shared id across
/// 16 parallel responses, which breaks client-side correlation (A07).
fn unique_id(prefix: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CTR: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("{prefix}-{:x}{:x}", nanos, CTR.fetch_add(1, Ordering::Relaxed))
}

/// Admission control (A11): reserve budget for one request's prompt tokens,
/// or return the 429 response when in-flight work already exceeds the
/// configured budget — a fast client cannot grow memory without bound.
/// On success the caller owns the reservation and must release exactly the
/// same token count at termination (wired into the ContRequest sink).
fn admit_request(state: &Server, prompt_tokens: usize) -> Option<axum::response::Response> {
    use std::sync::atomic::Ordering;
    use axum::response::IntoResponse;
    let max_reqs: usize = onyxine::envcfg::var("MAX_INFLIGHT_REQS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let max_tokens: usize = onyxine::envcfg::var("MAX_INFLIGHT_TOKENS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(262144);
    let reqs = state.inflight_reqs.fetch_add(1, Ordering::Relaxed) + 1;
    let toks = state.inflight_tokens.fetch_add(prompt_tokens, Ordering::Relaxed) + prompt_tokens;
    if reqs > max_reqs || toks > max_tokens {
        state.inflight_reqs.fetch_sub(1, Ordering::Relaxed);
        state.inflight_tokens.fetch_sub(prompt_tokens, Ordering::Relaxed);
        let body = serde_json::json!({
            "error": {
                "message": format!("server busy: {reqs} requests / {toks} prompt tokens in flight, retry shortly"),
                "type": "rate_limit_exceeded"
            }
        });
        let mut resp = (axum::http::StatusCode::TOO_MANY_REQUESTS, axum::Json(body)).into_response();
        resp.headers_mut().insert("retry-after", axum::http::HeaderValue::from_static("1"));
        return Some(resp);
    }
    None
}

/// Account one terminated request (A11). Wired into the ContRequest sink so
/// every terminal event — finish, error, cancel — releases the budget.
fn release_request(state: &Server, prompt_tokens: usize) {
    use std::sync::atomic::Ordering;
    state.inflight_reqs.fetch_sub(1, Ordering::Relaxed);
    state.inflight_tokens.fetch_sub(prompt_tokens, Ordering::Relaxed);
}

/// Shared handler prelude: tokenize, enforce the context limit as a client
/// error (400), enforce admission. Returns Err(response) when rejected.
fn prepare_ids(
    state: &Server,
    segments: &[(String, bool)],
) -> Result<Vec<u32>, axum::response::Response> {
    use axum::response::IntoResponse;
    let ids = match tokenize_segments(state, segments) {
        Ok(v) => v,
        Err(e) => return Err(error_json(&format!("generation failed: {e}")).into_response()),
    };
    if ids.len() > state.ctx {
        let msg = format!("prompt is {} tokens, context is {}", ids.len(), state.ctx);
        return Err((axum::http::StatusCode::BAD_REQUEST, axum::Json(serde_json::json!({
            "error": {"message": msg, "type": "invalid_request_error"}
        }))).into_response());
    }
    if let Some(resp) = admit_request(state, ids.len()) {
        return Err(resp);
    }
    Ok(ids)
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
            .unwrap_or(4096) as usize,
        temperature: f("temperature", 0.8),
        top_p: f("top_p", 0.95),
        top_k: body.get("top_k").and_then(|v| v.as_u64()).unwrap_or(40) as usize,
        // OpenAI clients expect no repetition penalty unless asked; the old
        // 1.1 silently diverged every response from the reference (A07).
        repeat_penalty: f("repeat_penalty", 1.0),
        repeat_last_n: 64,
        // A fixed default seed made every unsampled request byte-identical
        // across calls; absent seed means random, present seed reproducible.
        seed: body.get("seed").and_then(|v| v.as_u64()).unwrap_or_else(random_seed),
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

/// Render the request into (text, parse_specials) segments. Template markup
/// is tagged for control-token parsing; message content is always literal,
/// so user text containing the literal string `<|im_end|>` cannot forge a
/// role boundary (A06). Raw completion prompts are a single literal segment:
/// their bytes must reach the model exactly as sent (A09).
fn render_segments(body: &serde_json::Value, template: &str) -> Vec<(String, bool)> {
    if let Some(p) = body.get("prompt").and_then(|v| v.as_str()) {
        // Raw completions are pre-rendered prompts: the client owns the
        // template (the desktop GUI renders chatml client-side and sends the
        // result here), so control tokens must parse atomically — otherwise
        // <|im_start|> reaches the model as meaningless text pieces and the
        // turn structure never forms. llama.cpp's /completion behaves the
        // same way. The injection defense still applies where it belongs:
        // user CONTENT inside server-rendered chat templates stays literal.
        return vec![(p.to_string(), true)];
    }
    let mut system = String::new();
    let mut turns: Vec<(String, String)> = Vec::new();
    let t = template.to_lowercase();
    if let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) {
        for (idx, m) in msgs.iter().enumerate() {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = m
                .get("content")
                .map(|c| match c {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .unwrap_or_default();
            if (t == "muse" || t == "muse-glimmer") && idx == 0 && (role == "system" || role == "developer") {
                system = content;
            } else if role == "system" && t != "muse" && t != "muse-glimmer" {
                system = content;
            } else {
                turns.push((role.to_string(), content));
            }
        }
    }
    let mut out: Vec<(String, bool)> = Vec::new();
    let mut push = |text: String, markup: bool| {
        if text.is_empty() {
            return;
        }
        if let Some(last) = out.last_mut() {
            if last.1 == markup {
                last.0.push_str(&text);
                return;
            }
        }
        out.push((text, markup));
    };
    if t == "muse" || t == "muse-glimmer" {
        let reasoning_effort = body.get("reasoning_effort").and_then(|v| v.as_str());
        return muse_segments(&system, &turns, reasoning_effort);
    }
    if t == "chatml" || t == "qwen" {
        if !system.is_empty() {
            push("<|im_start|>system\n".to_string(), true);
            push(system.clone(), false);
            push("<|im_end|>\n".to_string(), true);
        }
        for (r, c) in &turns {
            push(format!("<|im_start|>{r}\n"), true);
            push(c.clone(), false);
            push("<|im_end|>\n".to_string(), true);
        }
        push("<|im_start|>assistant\n".to_string(), true);
        return out;
    }
    if t == "llama2" {
        if !system.is_empty() {
            push(system.clone(), false);
            push(" ".to_string(), true);
        }
        for (r, c) in &turns {
            if r == "assistant" {
                push(c.clone(), false);
            } else {
                push("[INST] ".to_string(), true);
                push(c.clone(), false);
                push(" [/INST]".to_string(), true);
            }
        }
        return out;
    }
    // plain: join message contents, all literal
    let mut s = system;
    for (_, c) in &turns {
        if !s.is_empty() {
            s.push('\n');
        }
        s.push_str(c);
    }
    vec![(s, false)]
}

/// Encode template segments the same way the CLI does (with BOS when the
/// model uses it). Markup segments parse control tokens, content segments
/// stay literal — the same injection defense as the CLI path (A06/A09).
fn tokenize_segments(state: &Server, segments: &[(String, bool)]) -> Result<Vec<u32>> {
    let mut ids = state.model.tok.encode_segments(segments);
    if let Some(b) = state.model.bos_token() {
        ids.insert(0, b);
    }
    if ids.is_empty() {
        anyhow::bail!("empty prompt");
    }
    Ok(ids)
}

/// Submit a request to the scheduler and wait for the complete answer.
async fn complete(
    state: ServerState,
    ids: Vec<u32>,
    params: GenParams,
) -> Result<(String, String, usize, usize, &'static str)> {
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let _guard = CancelOnDrop(cancel.clone());
    let mut params = params;
    params.cancel = Some(cancel);
    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel::<ContEvent>();
    let n_ids = ids.len();
    let st2 = state.clone();
    let req = ContRequest::new(ids, params, move |ev| {
        if let ContEvent::Done { .. } = &ev {
            release_request(&st2, n_ids);
        }
        let _ = ev_tx.send(ev);
    });
    if state.tx.send(req).is_err() {
        release_request(&state, n_ids);
        anyhow::bail!("scheduler is not running");
    }
    let mut out = Vec::new();
    let mut reasoning = Vec::new();
    let muse_filter = matches!(state.template.to_lowercase().as_str(), "muse" | "muse-glimmer")
        .then(|| onyxine::tokenizer::MuseOutputFilter::new(&state.model.tok));
    let mut muse_filter = muse_filter;
    loop {
        match ev_rx.recv().await {
            Some(ContEvent::Token(tokid, bytes)) => {
                if let Some(f) = muse_filter.as_mut() {
                    let tagged = f.push_tagged(tokid, &bytes);
                    out.extend_from_slice(&tagged.content);
                    reasoning.extend_from_slice(&tagged.reasoning);
                } else {
                    out.extend_from_slice(&bytes);
                }
            }
            Some(ContEvent::Done { prompt_tokens, generated, error, finish }) => {
                if let Some(e) = error {
                    anyhow::bail!("{e}");
                }
                return Ok((String::from_utf8_lossy(&out).to_string(), String::from_utf8_lossy(&reasoning).to_string(), prompt_tokens, generated, finish));
            }
            None => anyhow::bail!("scheduler stopped"),
        }
    }
}

/// One outbound stream message: generated text, the terminal finish frame,
/// a structured mid-stream error (never disguised as model text, A11), or
/// the end-of-stream marker.
enum StreamMsg {
    Text(String),
    Reasoning(String),
    Finish(&'static str),
    Done {
        prompt_tokens: usize,
        completion_tokens: usize,
        finish: &'static str,
    },
    Err(String),
    End,
}

/// StreamMsg variant of flush_utf8 for the reworked SSE path.
async fn flush_utf8_stream(pending: &mut Vec<u8>, tx: &tokio::sync::mpsc::Sender<StreamMsg>, reasoning: bool) -> bool {
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                if !s.is_empty() && tx.send((if reasoning { StreamMsg::Reasoning(s.to_string()) } else { StreamMsg::Text(s.to_string()) })).await.is_err() {
                    return false;
                }
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    if let Ok(s) = std::str::from_utf8(&pending[..valid]) {
                        if tx.send((if reasoning { StreamMsg::Reasoning(s.to_string()) } else { StreamMsg::Text(s.to_string()) })).await.is_err() {
                            return false;
                        }
                    }
                    pending.drain(..valid);
                }
                match e.error_len() {
                    Some(n) => {
                        pending.drain(..n);
                        if tx.send((if reasoning { StreamMsg::Reasoning("\u{FFFD}".to_string()) } else { StreamMsg::Text("\u{FFFD}".to_string()) })).await.is_err() {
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

fn stream_completion(
    state: ServerState,
    segments: Vec<(String, bool)>,
    params: GenParams,
    _model_id: String,
    chat: bool,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    use tokio_stream::StreamExt;
    let ids = match prepare_ids(&state, &segments) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel2 = cancel.clone();
    let mut params = params;
    params.cancel = Some(cancel.clone());
    // A04: bounded event backlog. Token events are a few bytes each, so the
    // 256-deep channel caps the queue at tens of KB; try_send never blocks
    // the scheduler, and a full queue cancels the sequence (A04).
    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::channel::<ContEvent>(256);
    let cancel_sink = cancel.clone();
    let n_ids = ids.len();
    let st2 = state.clone();
    let req = ContRequest::new(ids, params, move |ev| {
        if let ContEvent::Done { .. } = &ev {
            release_request(&st2, n_ids);
        }
        let est = match &ev {
            ContEvent::Token(_, b) => b.len() + 64,
            _ => 64,
        };
        if cancel_sink.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        if ev_tx.try_send(ev).is_err() {
            // 256-deep backlog means the client is not reading; cancelling
            // beats both unbounded memory and silently dropped tokens.
            let _ = est;
            cancel_sink.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    if state.tx.send(req).is_err() {
        release_request(&state, n_ids);
        return error_json("generation failed: scheduler is not running").into_response();
    }
    let (tx, rx) = tokio::sync::mpsc::channel::<StreamMsg>(64);
    let muse_filter = matches!(state.template.to_lowercase().as_str(), "muse" | "muse-glimmer")
        .then(|| onyxine::tokenizer::MuseOutputFilter::new(&state.model.tok));
    let mut muse_filter = muse_filter;
    tokio::spawn(async move {
        let mut pending: Vec<u8> = Vec::new();
        let mut pending_reasoning: Vec<u8> = Vec::new();
        loop {
            match ev_rx.recv().await {
                Some(ContEvent::Token(tokid, bytes)) => {
                    if let Some(f) = muse_filter.as_mut() {
                        let tagged = f.push_tagged(tokid, &bytes);
                        pending.extend_from_slice(&tagged.content);
                        pending_reasoning.extend_from_slice(&tagged.reasoning);
                    } else {
                        pending.extend_from_slice(&bytes);
                    }
                    if !flush_utf8_stream(&mut pending_reasoning, &tx, true).await
                        || !flush_utf8_stream(&mut pending, &tx, false).await
                    {
                        // Client disconnected: ask the scheduler to stop this
                        // sequence instead of generating into the void.
                        cancel2.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Some(ContEvent::Done { error, finish, .. }) => {
                    if !pending_reasoning.is_empty() {
                        let _ = tx.send(StreamMsg::Reasoning(String::from_utf8_lossy(&pending_reasoning).to_string())).await;
                    }
                    if !pending.is_empty() {
                        let _ = tx.send(StreamMsg::Text(String::from_utf8_lossy(&pending).to_string())).await;
                    }
                    if let Some(e) = error {
                        let _ = tx.send(StreamMsg::Err(e)).await;
                    } else {
                        let _ = tx.send(StreamMsg::Finish(finish)).await;
                    }
                    let _ = tx.send(StreamMsg::End).await;
                    break;
                }
                None => {
                    let _ = tx.send(StreamMsg::End).await;
                    break;
                }
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx).map(move |msg| {
        let event = match msg {
            StreamMsg::End => axum::response::sse::Event::default().data("[DONE]"),
            // usage-carrying terminal message of the qwen4exp driver; the
            // continuous-batching server never emits it, the Finish arm below
            // covers its own terminal frame — map identically for completeness.
            StreamMsg::Done { finish, .. } => {
                let payload = if chat {
                    serde_json::json!({
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]
                    })
                } else {
                    serde_json::json!({"choices": [{"index": 0, "text": "", "finish_reason": finish}]})
                };
                axum::response::sse::Event::default().data(payload.to_string())
            }
            StreamMsg::Reasoning(chunk) => {
                let payload = if chat {
                    serde_json::json!({
                        "choices": [{"index": 0, "delta": {"reasoning_content": chunk}, "finish_reason": null}]
                    })
                } else {
                    serde_json::json!({"choices": [{"index": 0, "text": "", "reasoning_content": chunk, "finish_reason": null}]})
                };
                axum::response::sse::Event::default().data(payload.to_string())
            }
            StreamMsg::Finish(finish) => {
                // Terminal frame carries the factual reason (A11); content
                // frames before it always report null.
                let payload = if chat {
                    serde_json::json!({
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]
                    })
                } else {
                    serde_json::json!({"choices": [{"index": 0, "text": "", "finish_reason": finish}]})
                };
                axum::response::sse::Event::default().data(payload.to_string())
            }
            StreamMsg::Err(e) => {
                let payload = serde_json::json!({
                    "error": {"message": e, "type": "internal_error"}
                });
                axum::response::sse::Event::default()
                    .event("error")
                    .data(payload.to_string())
            }
            StreamMsg::Text(chunk) => {
                let payload = if chat {
                    serde_json::json!({
                        "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": null}]
                    })
                } else {
                    serde_json::json!({"choices": [{"index": 0, "text": chunk, "finish_reason": null}]})
                };
                axum::response::sse::Event::default().data(payload.to_string())
            }
        };
        Ok::<_, std::convert::Infallible>(event)
    });
    axum::response::sse::Sse::new(stream).into_response()
}

