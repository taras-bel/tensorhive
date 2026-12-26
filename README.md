# Onyxine

A local GGUF inference engine in Rust, built around one idea: **you should not
need to fit the whole model in VRAM to run it fast**. Sparse MoE experts are
tiered — VRAM hot cache, DMA-registered RAM slabs, NVMe cold tier — and the
engine streams them ahead of use. Ships with a desktop GUI and an
OpenAI-compatible server.

> **Authorized use only.** Model licenses and the content you generate are
> your responsibility.


## Rebrand transition (TensorHive → Onyxine)

Onyxine is the new name of the engine formerly called TensorHive. During the
transition window:

- **Environment variables**: every `TENSORHIVE_*` variable has an `ONYXINE_*`
  canonical spelling. The engine reads the canonical name first and falls
  back to the legacy one (with a one-time deprecation warning per process);
  if both are set, the canonical `ONYXINE_*` value wins. Nothing needs to
  change in existing scripts, but please migrate when convenient.
- **Data directories**: state under `%LOCALAPPDATA%	ensorhive` and
  `%APPDATA%	ensorhive` is migrated to the `onyxine` siblings on first run —
  small files are copied (atomic, idempotent, never overwriting), large model
  files are *moved* rather than copied. The legacy directory is only removed
  when fully empty.
- **Release assets**: canonical archives are `onyxine-*`; byte-identical
  `tensorhive-*` aliases ship during the transition for existing updater
  integrations.
- **HTTP headers**: the server emits both `x-onyxine-*` and legacy
  `x-tensorhive-*` response headers with identical values for one minor
  version.


## Production model

The engine is tuned and validated for **Qwen4-35B-A3B** (`qwen4exp` hybrid
GDN/QSA architecture, Q4_K_M GGUF). Other architectures load through the
generic path with varying maturity — treat them as experimental.

## What a session feels like

- The first answer in a session pays a one-time expert-cache warmup
  (a couple of seconds); subsequent turns reuse both the cache and the
  conversation state — only new tokens are processed, not the whole history.
- Long-form generation is where the engine belongs: decode throughput is
  the design center, and the tiered memory system is what lets a 33 GiB
  model run on machines that cannot hold it in VRAM at all.
- CPU-only fallback exists for machines without a GPU — usable, but slow
  by nature; the engine is built for GPU-resident decoding.

## Download & run

Grab `onyxine-x86_64-windows.zip` from Releases, unpack anywhere:

```
onyxine-gui.exe      — desktop chat application
onyxine.exe          — CLI engine
```

The GUI looks for `onyxine.exe` next to itself and spawns it as a local
server; no manual setup. Point it at a GGUF file and chat.

CLI usage:

```
onyxine generate --model model.gguf -p "The capital of France is" -n 100
onyxine serve --model model.gguf --port 8080     # OpenAI-compatible API
onyxine memory-plan --model model.gguf           # memory preflight report
```

The server exposes `/v1/chat/completions` and `/v1/completions` with SSE
streaming. qwen4exp models run serialized single-session (the personal-use
shape); generic-architecture models get continuous batching.

## Requirements

- **Windows/Linux/macOS**, x86_64 or aarch64.
- **NVIDIA GPU optional, Turing (sm_75) or newer for custom kernels.** The
  Windows package bundles the CUDA 13 runtime (driver r580+ required);
  without a GPU or without the runtime the engine falls back to CPU
  automatically — slower but fully functional.
  PTX for the compute kernels is embedded in the binary; no CUDA toolkit
  installation is needed. CUDA 13 no longer emits pre-Turing PTX targets,
  so Pascal/Volta cards (GTX 10 series, TITAN V) cannot JIT the embedded
  kernels: the engine detects this at startup, prints an explicit
  unsupported-hardware line, and runs the CPU path — it never silently
  loads an empty module. Optional cuBLAS acceleration (batched prefill
  GEMM in the generic path) activates if the CUDA toolkit happens to be
  installed — decode never depends on it.
- **Verify the GPU path after install:** `onyxine preflight` loads the
  embedded kernel module exactly the way the engines do and exits non-zero
  if any required kernel is missing (run `onyxine devices` for the
  shorter version).
- RAM: the engine sizes its expert slabs to what the machine can actually
  spare (measured free memory minus reserve), so it degrades gracefully on
  smaller machines instead of thrashing.

## First-run auto-tuning

On the first load the engine measures the machine — disk read speed of the
model's own device, core count, memory headroom — and derives worker pool
sizing from it. The probe takes milliseconds, creates no test files (it reads
the model itself), and is cached per machine. Controls:

- `ONYXINE_TUNER_OFF=1` — use legacy static defaults
- `ONYXINE_REPROBE=1` — re-measure (e.g. after moving the model to another drive)
- `ONYXINE_Q4_WORKERS` / `ONYXINE_Q4_READERS` / `ONYXINE_Q4_CPUWORKERS` — manual overrides, always win

## Large pages (Windows, recommended)

2 MiB pages measurably improve memory-tier bandwidth. This requires the
`SeLockMemoryPrivilege` right, which Windows grants only through elevation:

```
onyxine setup-large-pages
```

elevates via UAC, grants the right to the current user, and prints whether a
reboot is needed (it usually is — the right enters the process token at
login). The engine runs fine without it, just slower on the RAM tier.

## Environment highlights

- `ONYXINE_Q4_NOGPU=1` — force CPU-only (useful for validation)
- `ONYXINE_GPU_STRICT=1` — treat an unusable CUDA device path (missing
  kernels, module JIT failure) as a hard startup error instead of the
  default CPU fallback; use this when a silent 3 tok/s host path is worse
  than no answer at all
- `ONYXINE_Q4_EXPCACHE_MB` — VRAM expert cache size (default: derived from free VRAM)
- `ONYXINE_Q4_SLABRESERVE_MB` — RAM reserved from expert slabs (default 4096)

Boolean environment variables follow one rule everywhere in the engine:
mere presence means nothing, the VALUE decides — `=1`/`true`/`yes`/`on`
enable, `=0`/`false`/`no`/`off` disable, anything else is the default.

## Building from source

```
cargo build --release
cargo build --release --manifest-path desktop/Cargo.toml
```

CUDA kernels are compiled by nvcc when a toolkit is present, and a nvcc
error FAILS the build — the fallback exists only for toolkit-less machines,
never as a way to ship stale kernels. Without nvcc the build uses the
vendored precompiled PTX, but only after verifying its freshness manifest
against the current CUDA sources (a stale vendored blob is a hard error,
not a silent 129-of-204-kernels binary — that exact mismatch shipped as
v0.2.0 and is the reason for the contract). Maintainers refresh the vendored
payload after kernel work with `ONYXINE_PTX_REFRESH=1 cargo build --release`
on a toolkit machine and commit the regenerated `src/cuda/prebuilt/`.

## License notes

Contains vendored MMQ kernel infrastructure from llama.cpp (MIT) — see
`src/cuda/mmq/ATTRIBUTION.md`.
