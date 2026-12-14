# TensorHive

A GGUF inference engine in Rust with **three-tier weight placement**: GPU-less
CPU compute, a RAM hot-cache for dequantized experts, and the model file itself
(`mmap`) as the SSD cold tier. It reads the same GGUF files as llama.cpp and
speaks an OpenAI-compatible HTTP API.

> **Authorized use only.** Model licenses and the content you generate are your
> responsibility.

## Why

Strata-class engines win by not fitting the whole model in VRAM/RAM: sparse MoE
experts are streamed from disk and prefetched ahead of use. TensorHive is a
small, readable Rust implementation of that idea plus the pieces usually found
in competitor engines:

| Feature | TensorHive | Strata (CUDA) | Magnitude | llama-modchip | llama.cpp |
|---|---|---|---|---|---|
| Language | Rust | C++/CUDA | Rust + TS | C++ | C++ |
| GGUF | yes | yes | yes | yes | yes |
| CPU inference | yes | fallback | yes | yes (main) | yes |
| NVIDIA/CUDA kernels | no | yes | yes | no | yes |
| MoE expert tiering | mmap + RAM LRU + `WILLNEED` prefetch | VRAM/RAM/disk | GPU/RAM/SSD prefetch | RAM/disk mmap | mmap |
| int8 KV cache | yes | yes | yes | yes | yes |
| OpenAI API | yes (streaming + parallel) | yes | yes | yes | yes |
| Speculative/MTP | no | yes | yes | yes | optional |
| Continuous batching | no | yes | yes | no | yes |

## Features

- **GGUF v2/v3** metadata, tensor table and mmap weights (no full-file copy).
- **Tensor formats**: F32, F16, Q8_0, Q8_1, Q4_0, Q4_1, Q5_0, Q5_1 and the
  K-quant family Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K. IQ-quants are rejected with a
  clear error instead of silent corruption.
- **Architectures**: Llama / Qwen2-style dense transformers and MoE blocks
  (`ffn_gate_inp` + 3-D `ffn_*_exps`), GQA, RoPE, RMSNorm, SwiGLU, tied output.
- **Tokenizer**: GPT-2 byte-level BPE and Llama SentencePiece (score-based
  merges, byte fallback), including Cyrillic/UTF-8 round-trips.
- **Sampling**: greedy, temperature, top-k, top-p, repetition penalty, seeded
  RNG.
- **KV cache**: f32 or **int8** (per-head scale), configurable context.
- **Expert tiering**: dequantized expert FFNs are kept in an LRU cache up to
  `--expert-cache-mb`; misses advise the OS (`madvise(WILLNEED)` /
  `PrefetchVirtualMemory`) before reading the expert slice from the mmap.
  Hit/miss/eviction/prefetch counters are printed after generation.
  Dense layers can be read ahead with `--prefetch N` (default 1).
- **Speculative decoding**: `--speculative` (greedy only) drafts tokens from
  earlier n-grams and verifies them against the target; output is token-identical
  to plain greedy decoding (`--draft-n`, `--draft-k`).
- **HTTP server**: `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
  `/health`; chat templates `plain`, `chatml`/`qwen`, `llama2`.
  - **Streaming** (`stream: true`) with SSE deltas and `[DONE]`.
  - **Concurrent engines** (`--parallel N`): separate KV caches, shared mmap and
    page cache, real parallel requests instead of one global mutex.

## Usage

```powershell
# Inspect a model
.\tensorhive.exe info --model stories15M-q4_0.gguf --json

# Generate (CPU)
.\tensorhive.exe generate --model stories15M-q4_0.gguf --prompt "Once upon a time" `
  --max-tokens 128 --ctx 512 --temp 0.8 --top-k 40 --top-p 0.95 --kv-int8 `
  --expert-cache-mb 512 --threads 8

# Throughput
.\tensorhive.exe bench --model model.gguf --tokens 64 --ctx 512

# OpenAI-compatible server
.\tensorhive.exe serve --model model.gguf --host 127.0.0.1 --port 8080 --ctx 1024 --parallel 2

# Speculative + K-quant example
.\tensorhive.exe generate --model qwen2.5-0.5b-q4_k_m.gguf --prompt "The capital of France is" `
  --temp 0 --speculative --draft-n 3 --draft-k 4 --prefetch 2 --kv-int8
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":64}'
```

A tiny model for smoke tests:
[stories15M-q4_0.gguf](https://huggingface.co/ggml-org/models-moved/resolve/main/tinyllamas/stories15M-q4_0.gguf)
(19 MB, Llama architecture, 6 layers). Any compatible GGUF works; MoE models
exercise the tiering path.

## Build

```powershell
.\build.ps1              # Windows
cargo build --release    # Linux / macOS
```

## Tests

```powershell
.\verify.ps1
```

Runs 13 unit tests plus a synthetic MoE integration test (router, expert cache
hit/miss/eviction, prefetch counters, int8 KV, generation), then — when a model
is present — info/JSON, tokenizer round-trip, greedy generation, int8-KV
generation, bench and the OpenAI endpoints. If no model is available it
downloads stories15M (and falls back to a DoH-resolved address when UDP DNS is
blocked on the host).

## Limitations

- CPU only; no CUDA/Metal/Vulkan kernels and no GPU/VRAM tier.
- Speculative decoding is prompt-lookup n-gram only (no trained MTP head); it is
  exact and helps repetitive output, but can be slower on creative text.
- No continuous batching inside a single engine; concurrency comes from
  `--parallel` separate engines.
- IQ-quants (IQ2/IQ3/IQ4) are not implemented; K-quants and classic quants are.
- Tokenizer pretokenization for GPT-2 is an approximation (Rust regex has no
  lookahead); SentencePiece mode is score-based like llama.cpp.
- The OpenAI server handles one request at a time (a mutex around the engine).

## License

GPL-3.0-or-later.
