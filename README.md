# TensorHive

A local GGUF inference engine in Rust, built around one idea: **you should not
need to fit the whole model in VRAM to run it fast**. Sparse MoE experts are
tiered — VRAM hot cache, DMA-registered RAM slabs, NVMe cold tier — and the
engine streams them ahead of use. Ships with a desktop GUI and an
OpenAI-compatible server.

> **Authorized use only.** Model licenses and the content you generate are
> your responsibility.

## Production model

The engine is tuned and validated for **Qwen4-35B-A3B** (`qwen4exp` hybrid
GDN/QSA architecture, Q4_K_M GGUF). Other architectures load through the
generic path with varying maturity — treat them as experimental.

## Honest performance

Measured on the same machine, same GGUF file, against llama.cpp (CUDA build,
full offload) — no cherry-picking, this is where the engine stands today:

| workload | vs llama.cpp | notes |
|---|---|---|
| **decode (generation)** | **~65–80%** of llama.cpp throughput | ~20–35% slower; run-to-run variance comes from expert cache hit rate, not noise |
| **prefill (prompt processing)** | **~1–3%** of llama.cpp throughput | the known structural gap: prefill runs as sequential decode steps, not batched GEMM |
| **CPU-only fallback** | works, coherent | a few tokens per second — usable, not fast |

What this means in practice:

- The first answer in a session pays a one-time expert-cache warmup
  (~2 seconds); subsequent turns in the same session reuse both the cache
  and the conversation state (prefix reuse — only new tokens are prefilled).
- Long generations are where the engine belongs: decode throughput is the
  design center, and the tiered memory system is what lets a 33 GiB model
  run on machines that cannot hold it in VRAM at all.
- If your workload is many short prompts with long inputs, the prefill gap
  will hurt. If it is chat and long-form generation, the warmup amortizes
  within the first turn.

## Download & run

Grab `tensorhive-x86_64-windows.zip` from Releases, unpack anywhere:

```
tensorhive-gui.exe      — desktop chat application
tensorhive.exe          — CLI engine
```

The GUI looks for `tensorhive.exe` next to itself and spawns it as a local
server; no manual setup. Point it at a GGUF file and chat.

CLI usage:

```
tensorhive generate --model model.gguf -p "The capital of France is" -n 100
tensorhive serve --model model.gguf --port 8080     # OpenAI-compatible API
tensorhive memory-plan --model model.gguf           # memory preflight report
```

The server exposes `/v1/chat/completions` and `/v1/completions` with SSE
streaming. qwen4exp models run serialized single-session (the personal-use
shape); generic-architecture models get continuous batching.

## Requirements

- **Windows/Linux/macOS**, x86_64 or aarch64.
- **NVIDIA GPU optional.** The Windows package bundles the CUDA 13 runtime
  (driver r580+ required); without a GPU or without the runtime the engine
  falls back to CPU automatically — slower but fully functional.
  PTX for the compute kernels is embedded in the binary; no CUDA toolkit
  installation is needed. Optional cuBLAS acceleration (batched prefill
  GEMM in the generic path) activates if the CUDA toolkit happens to be
  installed — decode never depends on it.
- RAM: the engine sizes its expert slabs to what the machine can actually
  spare (measured free memory minus reserve), so it degrades gracefully on
  smaller machines instead of thrashing.

## First-run auto-tuning

On the first load the engine measures the machine — disk read speed of the
model's own device, core count, memory headroom — and derives worker pool
sizing from it. The probe takes milliseconds, creates no test files (it reads
the model itself), and is cached per machine. Controls:

- `TENSORHIVE_TUNER_OFF=1` — use legacy static defaults
- `TENSORHIVE_REPROBE=1` — re-measure (e.g. after moving the model to another drive)
- `TENSORHIVE_Q4_WORKERS` / `TENSORHIVE_Q4_READERS` / `TENSORHIVE_Q4_CPUWORKERS` — manual overrides, always win

## Large pages (Windows, recommended)

2 MiB pages measurably improve memory-tier bandwidth. This requires the
`SeLockMemoryPrivilege` right, which Windows grants only through elevation:

```
tensorhive setup-large-pages
```

elevates via UAC, grants the right to the current user, and prints whether a
reboot is needed (it usually is — the right enters the process token at
login). The engine runs fine without it, just slower on the RAM tier.

## Environment highlights

- `TENSORHIVE_Q4_NOGPU=1` — force CPU-only (useful for validation)
- `TENSORHIVE_Q4_EXPCACHE_MB` — VRAM expert cache size (default: derived from free VRAM)
- `TENSORHIVE_Q4_SLABRESERVE_MB` — RAM reserved from expert slabs (default 4096)

## Building from source

```
cargo build --release
cargo build --release --manifest-path desktop/Cargo.toml
```

CUDA kernels are compiled by nvcc when a toolkit is present; otherwise the
build falls back to the vendored precompiled PTX — GPU support is complete
either way.

## License notes

Contains vendored MMQ kernel infrastructure from llama.cpp (MIT) — see
`src/cuda/mmq/ATTRIBUTION.md`.
