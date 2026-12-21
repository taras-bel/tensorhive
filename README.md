# TensorHive

A GGUF inference engine in Rust with **tiered weight placement**: SIMD CPU
compute, optional CUDA/OpenCL GPU offload, a RAM hot-cache for dequantized
experts, and the model file itself (`mmap`) as the SSD cold tier. It reads the
same GGUF files as llama.cpp and speaks an OpenAI-compatible HTTP API.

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
| CPU inference | yes (AVX2/NEON) | fallback | yes | yes (main) | yes |
| NVIDIA/CUDA | yes (runtime-loaded) | yes | yes | no | yes |
| Portable GPU (OpenCL) | yes | no | no | no | Vulkan |
| Intel NPU | probe + OpenVINO bridge | no | no | no | no |
| MoE expert tiering | static VRAM placement + zero-copy mmap/overlapped-IO streaming | VRAM/RAM/disk | GPU/RAM/SSD prefetch | RAM/disk mmap | mmap + direct-io cache |
| int8 KV cache | yes | yes | yes | yes | yes |
| OpenAI API | yes (streaming + parallel) | yes | yes | yes | yes |
| Speculative | n-gram prompt lookup | MTP/DFlash | yes | yes | optional |
| Continuous batching | yes | yes | yes | no | yes |

## Features

- **GGUF v2/v3** metadata, tensor table and mmap weights (no full-file copy).
- **Tensor formats**: F32, F16, BF16, Q8_0, Q8_1, Q4_0, Q4_1, Q5_0, Q5_1,
  IQ4_NL and the K-quant family Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K. Other IQ-quants
  are rejected with a clear error instead of silent corruption.
- **Architectures**: Llama / Qwen2-style dense transformers and MoE blocks
  (`ffn_gate_inp` + 3-D `ffn_*_exps`), GQA, RoPE, RMSNorm, SwiGLU, tied output,
  plus specialized CUDA paths for Qwen4 (`qwen4exp` hybrid GDN/QSA) and Muse
  Glimmer 1.5 (`muse-glimmer`). Muse is numerically validated against llama.cpp
  across the 2048-token sliding-window boundary and has tensor-core Q4_K MMQ
  prefill; the remaining large performance gap is flash/batched attention.
- **Tokenizer**: GPT-2 byte-level BPE and Llama SentencePiece (score-based
  merges, byte fallback), including Cyrillic/UTF-8 round-trips. Verified
  token-for-token against the original Qwen4 tokenizer files.
- **Sampling**: greedy, temperature, top-k, top-p, repetition penalty, seeded
  RNG.
- **KV cache**: f32 or **int8** (per-head scale), configurable context, on both the
  CPU path and the CUDA device path. KV lives in 16-token blocks mapped by
  per-sequence block tables over a shared pool; the pool's physical pages are
  currently reserved for `slots * ctx` at startup (lazy physical commit is a
  planned improvement). int8 KV is lossy by nature, so CPU and GPU outputs can
  diverge in text while staying coherent.
- **Memory preflight**: `tensorhive memory-plan --model m.gguf --ctx 4096
  --parallel 2` reads only GGUF headers and prints exact packed-weight bytes by
  component, KV bytes per slot, batch workspace (activations, scores, probs,
  logits stage, attention f16 scratch) and a verdict (`fits-resident`,
  `fits-tiered`, needs smaller slots/context, etc.), with `--json` for scripts.
  The device ledger now counts scratch/attention staging under the same
  `--vram-share` budget and tracks its high-water mark; transient driver peaks
  are still estimated in the report rather than measured automatically. The
  batch workspace uses one backing arena and shrinks back to decode size after a
  large prefill chunk finishes (`TENSORHIVE_KEEP_BATCH_WORKSPACE` keeps it).
- **CPU kernels**: hand-written AVX2+FMA (x86_64) and NEON (aarch64, i.e.
  phones) dot products with runtime dispatch; the quantized row kernel avoids
  per-row allocation and runs f32 lanes with f64 block accumulation.
- **Tiled batch GEMM engine** (`src/tiled.rs`, a port of llama.cpp's tiled
  matmul design): for prefill batches, Q2_K/Q3_K expert and dense weights are
  unpacked **once per tile** into u8 256x256 blocks and multiplied by a 16x16
  register-tile microkernel instead of re-decoding every weight row per token.
  On AVX-VNNI machines (Arrow Lake, Zen 5) the kernel uses `dpbusd` with
  weights pre-scaled at unpack time (`code*scale <= 45` fits u8 for Q2_K), so
  the inner loop carries no scale arithmetic at all; Q3_K uses a dpbusd/mullo
  hybrid. Machine calibration on a Core Ultra 9 285HX: 58.5 GMAC/s per core,
  ~1.1 TMAC/s across 24 cores for the pure kernel; production paths measure
  ~450-520 GMAC/s (memory/driver bound, not ALU bound). Numerics validated
  bit-exact against the row kernels and end-to-end (greedy batch output ==
  sequential greedy output).

### Measured on a laptop RTX 5090 (24 GB) + Core Ultra 9 285HX, 64 GB RAM

Generation speed (tok/s, higher is better); llama.cpp = `llama-bench` with its
Vulkan backend, same GGUF files, greedy settings:

| Model | Device | llama.cpp | TensorHive | Ratio |
|---|---|---|---|---|
| Qwen2.5-0.5B Q4_K_M | GPU | 523 | ~209 | 2.5x slower |
| Qwen2.5-0.5B Q4_K_M | CPU (24 threads) | 34.2 | 15.5 | 2.2x slower |
| Qwen2.5-Coder-7B Q4_K_M | GPU | 68.1-97 | ~65-100 tok/s (p50 10-16 ms) | 4.2 GB resident in VRAM |
| Qwen2.5-Coder-7B Q4_K_M | CPU (24 threads) | 10.8 | 2.6 | 4.2x slower |
| Devstral-Small-2 24B Q4_K_M | GPU | 13.6 | ~7 | 1.9x slower |
| Mixtral-8x22B Q2_K (tiered) | hybrid | 2.8 (real `llama-cli`) | **~8 decode** / ~60+ prefill (warm tier) | see tiering section |

Decode captures one step into a CUDA graph and replays it (dense models;
`TENSORHIVE_NO_CUDA_GRAPH` disables it), which removes the per-kernel launch
gaps: 7B p50 19.3 -> 15.4 ms. The MoE path stays outside the graph because it
does host-side expert work between kernels.

Prompt processing (prefill) uses a layer-major batched path: norm/RoPE/KV/
attention/silu/residual are launched once per layer instead of once per token,
and each weight matrix is applied to the whole batch. Three matmul paths are
available: the exact integer dp4a batch GEMV, cuBLAS f16 GEMM on tensor cores
with fp32 accumulation, and an int8 tensor-core GEMM (`gemm_q8_batch`,
`mma.sync.m16n8k32.s8`, 128x256 tile, `cp.async` double-buffered shared tiles).
The int8 path uses Q8 weight replicas built once on the GPU by fused
dequant kernels (Q4_K/Q6_K/Q8_0 blocks straight to int8 + per-32 scales, one
byte per weight instead of two), so weight syncs stop at 64+ tokens
(`TENSORHIVE_F16_MIN_BATCH`) and it is selected for batches of 384+ tokens
(`TENSORHIVE_Q8_MIN_BATCH`); it also serves as a fallback when the f16 replica
does not fit in VRAM. Attention picks the cheapest kernel for the context so
far: a scalar batched kernel for tiny batches, the shared-memory
flash-attention kernel (`attn_flash`) for medium ones, and tensor-core
attention (strided-batched cuBLAS f16 GEMMs for QK^T and PV with a causal
softmax in between) once the context is long enough. `TENSORHIVE_ATTN`
forces `batch` / `flash` / `cublas` for testing. With tensor-core attention,
batched Q/K/V bias adds and the int8 GEMM, 961 tokens prefill at ~2,280 tok/s
(0.42 s median, 0.42-0.49 s across runs) and 481 tokens at ~2,740 tok/s
(0.18 s), versus ~31 tok/s for dp4a. On one 18944x3584 GEMM at batch 512 the
int8 kernel reaches ~104 TOPS against 91-95 TFLOPS for a single cuBLAS f16
call; at model level 961 tokens took 421 ms against 485 ms for f16 (interleaved
runs) and 481 tokens 176 ms against 182 ms. Greedy output was verified
identical to the per-token path on prompts with both f16 and int8 prefill; the
Q8 weight replica is lossy (0.46% RMS error against f16), so rare token
divergences remain possible, like with the f16 rounding (~0.1 logit shift).
`TENSORHIVE_NO_Q8_GEMM`, `TENSORHIVE_NO_PREFILL_F16` and
`TENSORHIVE_NO_BATCH_PREFILL` force the alternatives. The remaining gap to
llama.cpp (~3,240 tok/s at 512 tokens) is that we carry one byte per weight
(Q8) instead of native 4-bit blocks dequantized inside the MMA kernel.

For MoE models the attention/dense projections are batched on the GPU and each
routed expert is loaded once per layer and reused by every token that selected
it, instead of being read again for each token. Expert FFNs in the batch use
the tiled GEMM engine over expert-grouped tokens. f16 GEMM is disabled for MoE
because its rounding can flip a discrete top-k routing decision. On
Qwen1.5-MoE-A2.7B Q4_K_M an 86-token prefill takes ~7 s instead of ~26 s
(~3.8x), with token-identical greedy output. The batched prefill path is on by
default for K-quant models whose projection dtypes are covered (Q2_K-Q6_K,
Q8_0, F16/F32); greedy output was verified token-identical to the sequential
path. `TENSORHIVE_NO_BATCH_PREFILL` forces sequential.

**Continuous batching** (server): one engine and one paged KV pool serve all
requests. Every active request holds a block table and a length; each decode
step forwards one token per active request as a single mixed batch (one row per
sequence, its own position and block table), so each weight matrix is read once
per step regardless of how many requests are decoding. A new request is
prefilled in 256-token chunks (`TENSORHIVE_CONT_PREFILL_CHUNK`) interleaved with
the decode rows in the same mixed forward, so a long prompt no longer freezes
already-generating requests; it starts sampling after its final chunk.
Complete 16-token prompt blocks are cached by a chained token hash with
refcounts and LRU eviction, so a later request with the same prompt prefix
reuses those KV blocks directly (`TENSORHIVE_NO_PREFIX_CACHE` disables it). Prefill attention gathers the sequence's
blocks into a contiguous scratch copy for the tiled kernels; batched decode
runs one paged-attention launch over the block tables. `--parallel N` now sets
the number of KV pool slots (N sequences of up to `--ctx` tokens). Measured on
Qwen2.5-Coder-7B Q4_K_M with four concurrent 48-token requests: 3-4x the
aggregate decode throughput of `--parallel 1` (60.7 vs 19.9 tok/s in one pair
of runs, 41.7 vs 10.4 in another; the laptop throttles, so absolute numbers
drift), with greedy text identical to the sequential engine (covered by the
`cont::tests` suite). Server decode prefers the cuBLAS f16 GEMM over the dp4a
batch GEMV for small batches because a decode step is one GEMM over all rows
and cuBLAS streams f16 weights much faster; that costs a ~14.4 GB f16 weight
cache on the 7B (VRAM budget permitting, otherwise it falls back to gemv).

What TensorHive does do differently: weights are streamed from mmap/VRAM per
layer instead of being copied into RAM as f32, so a 24B model runs inside
24 GB of VRAM and MoE models larger than RAM are supported by design.

Large models work because weights are streamed from the mmap/VRAM cache per
layer instead of being copied into RAM as f32.
- **GPU offload** (`--device auto|cuda|opencl`):
  - **CUDA**: runtime-loaded (`libloading`, no build-time toolkit dependency).
    Quantized GEMV kernels (PTX from `src/cuda/kernels.cu`, JIT via the driver
    API) keep weights compressed in VRAM. Dense layers run as a
    **device-resident forward**: RMSNorm, RoPE, QK-norm, causal GQA attention,
    SwiGLU and the residual adds are all kernels on the same stream, so a token
    is one launch burst with a single sync and one logits copy. MoE expert FFNs
    stay in the CPU tier and hand the activation over. Any failure falls back to
    CPU. `TENSORHIVE_CUDA=0` disables it.
  - **OpenCL**: the portable path for Android/Adreno/Mali and desktop GPUs,
    workgroup-per-row kernel with local-memory reduction (matrix-vector
    products only; the rest runs on the CPU with one sync per matvec).
  - GPU tensors live in the shared model (`Arc<Model>`), and the server runs
    one engine whose paged KV pool is shared by every request.
  - **Work partition**: `--gpu-share 0.85` sends 85% of each matvec's output
    rows to the GPU while the CPU computes the rest at the same time (0 = CPU
    only, 1 = GPU only). Verified token-identical to pure CPU output.
  - **Memory headroom**: `--vram-share 0.85` caps how much of the free VRAM the
    weight cache may reserve, leaving the rest for the display and other apps.
- **Load cap**: `--util-cap 0.85` (CLI) or `"util_cap": 0.85` (OpenAI request)
  throttles generation with a duty cycle so the average device load stays at
  or below the given fraction instead of pegging the hardware. It is a
  configurable work/sleep ratio, not a hardware utilization meter (no OS
  exposes one), and it does not change the generated tokens.
- **NPU**: `tensorhive devices` probes Intel NPU (AI Boost) through the
  OpenVINO runtime; `tensorhive npu --model <openvino-model> --target NPU`
  runs generation on it through the bundled OpenVINO GenAI bridge. The bridge
  is verified end-to-end on CPU; loading GGUF files directly on the NPU is
  blocked by the OpenVINO GGUF frontend's dynamic shapes, which the NPU plugin
  rejects (use an IR export with static shapes).
- **Expert tiering (static placement + zero-copy streaming)**: the decode path
  was rebuilt end-to-end after measuring where the time actually goes
  (see `AGENTS.md` for the machine calibration chain). A fixed set of experts
  is placed in VRAM once at startup (`TENSORHIVE_STATIC_PER_LAYER`, ~9 s for
  168 experts) and runs its whole FFN on the GPU permanently — no admission
  worker, no eviction churn, which measured as a net loss against cyclic
  MoE routing. Placement is popularity-aware: per-layer routing is measurably
  non-uniform (top-3 experts cover 53-58% of a layer's decode visits), and
  persistent per-layer routing statistics in a sidecar file next to the
  model (`<model>.gguf.pop`) lift the placement hit rate from the uniform
  37.5% to a measured 52.8% — every point converting a 3-5 ms memory-
  bandwidth-bound CPU layer into a 0.27 ms device layer. Misses compute
  zero-copy straight off the
  mmap, so the page cache is the only RAM tier and there are no copies at all
  in steady state. Cold misses can instead stream through a zero-copy
  overlapped-IO engine (Windows `FILE_FLAG_OVERLAPPED|NO_BUFFERING`, 16 MiB
  requests at depth 3) that DMAs directly into aligned pooled expert storage:
  measured 10.8-15.6 GB/s sequential on the test NVMe vs 6.9 GB/s for mmap
  demand paging, with size-class memory recycling that removes the ~30 ms of
  first-touch page faults a fresh 109 MB expert triple otherwise pays.
  `TENSORHIVE_IO_MODE=sync` selects buffered positioned reads instead;
  `TENSORHIVE_IO_CHUNK_KB` / `TENSORHIVE_IO_DEPTH` tune the pipeline.
  `TENSORHIVE_TOKEN_TRACE=1` and `TENSORHIVE_MOE_PROF=1` print per-token and
  per-phase tier telemetry.
  With `SeLockMemoryPrivilege` granted (`tools/grant-large-pages.ps1` once,
  elevated, then reboot — see `docs/large-pages.md`) the miss tier moves to
  a contiguous non-pageable large-page arena: measured streaming bandwidth
  at the 30 GB working set doubles (28 -> 58 GB/s, TLB/page-walk scaling
  was the wall) and residency stops depending on page-cache luck. The tier
  enables itself automatically when the privilege is present.
- **Speculative decoding**: prompt-lookup drafting (greedy only) is **on by
  default** — drafts come from earlier n-grams and are verified against the
  target, so output is token-identical to plain greedy decoding. Measured
  +43-54% decode on repetitive/agentic workloads (100% acceptance on
  repeat-back); an adaptive self-tuner suppresses drafting within one
  measurement window on non-repetitive text (~3% worst-case cost), so it is
  never meaningfully slower. Opt out with `--no-speculative`; tune with
  `--draft-n` (default 4), `--draft-k` (default 8).
- **Stop sequences**: `--stop` on the CLI and `stop` (string or array) in the
  OpenAI API; matched across token boundaries with streaming holdback, and the
  stop text itself is never emitted.
- **HTTP server**: `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
  `/health`; chat templates `plain`, `chatml`/`qwen`, `llama2`, `muse` (auto-selected for `muse-glimmer` models).
  - **Streaming** (`stream: true`) with SSE deltas and `[DONE]`.
  - **Continuous batching** (`--parallel N`): N paged-KV slots in one engine;
    concurrent requests decode together as one batched forward per step, and
    streaming responses keep working per request.


### MoE tiering: Mixtral-8x22B (141B) Q2_K on 64 GB RAM + 24 GB VRAM

`dolphin-mixtral-8x22b` Q2_K (52.1 GB — nearly the whole 64 GB host) is the
most-developed path in the engine. The current decode architecture was
measured into existence layer by layer; the chain of bottlenecks and the
measurements behind every decision are in `AGENTS.md` and
`docs/open-search-port/`:

- **Dense/attention** weights live in VRAM (~4-5 GB); attention, routers and
  norms run on the GPU.
- **Static expert placement** (`TENSORHIVE_STATIC_PER_LAYER=3` +
  `TENSORHIVE_EXPERT_GPU_MB=20480` on this machine): 168 of 448 expert keys
  (18.4 GB VRAM) loaded once at startup; those experts cost ~0.23 ms per
  layer-visit on-device instead of ~3.3 ms of CPU work.
- **Zero-copy mmap compute** for misses: no copies, no allocation churn; the
  page cache serves warm bytes at memory bandwidth (~33 GB/s per expert
  stream — the measured roofline of this host).

Measured end-to-end (48 decode tokens, greedy, matched warm state; single-run
numbers are meaningless here — the model barely fits RAM and page-cache
residency swings results 2x, so every figure is the warm steady state):

| Configuration | Decode tok/s | Notes |
|---|---|---|
| **+ large-pages RAM tier + dp4a gemv kernels, topk1** | **7.8-8.4** | recommended on this host; prefill of a 9-token prompt ~7.7 s |
| **same, mmap zero-copy instead of the RAM tier** | **6.4** | prefill 8.2 s |
| **static k=3 VRAM + mmap zero-copy, topk2 (full quality)** | **3.4** | |
| all-CPU experts, no VRAM placement | 3.4-3.8 (topk1) | page-cache warm |
| dynamic admission cache (previous design) | 1.1-2.0 | churn cost exceeded hit value |
| original mmap-collapsed baseline | 0.71-0.76 | starting point of the tiering work |
| llama.cpp reference point | ~2.8 (real `llama-cli`) | older measurement, mmap-based |

Key measured facts behind the design: host memory bandwidth is not a
constant — it scales down with the cycling working set (53 GB/s at 4 GB,
28-30 at the 30 GB the miss tier cycles; examples/bigfootprobe.rs), which
makes small-page footprint the wall every coprocessor design hits on this
machine — large pages roughly double the large-footprint figure (~45-55
GB/s at 30 GB); per-layer routing is NOT uniform — popularity-aware
placement (persistent `<model>.gguf.pop` table) lifts VRAM hit rate from
37.7% to 52.8%; the CPU expert kernels are throughput-bound per core
(~5.6 GB/s/core DRAM-streaming == hot-cache), and the parallel flat pass
saturates near 45-55 GB/s machine-wide — measured memory-system, not
instruction, limits; `TENSORHIVE_TOPK_DECODE=1` halves expert traffic by
routing to a single expert per layer with renormalized weight — opt-in
because it changes model quality, but it is the single largest free
performance lever (disk traffic and CPU bandwidth both halve). GPU-side,
the custom dp4a gemv kernels for Q2_K/Q3_K/Q5_K weights (the dominant
quant types in this GGUF) read VRAM at 470-950 GB/s vs 65-480 for the
float fallback — the attention chain execution dropped from 25 ms to
~12-14 ms per token.

Measured dead ends, so they are not re-attempted: kernel-reads of host
memory over PCIe (UVA) sustain only 8.2 GB/s; copy-engine DMA streaming
out of the registered large-page tier hits 55 GB/s solo but collapses to
~15 GB/s while the CPU lane streams at full intensity, so split-compute
offload (implemented, `TENSORHIVE_SPLIT=1`) is net-negative on this host;
speculative n-gram decode inflates distinct-expert traffic more than its
acceptance rate repays in the bandwidth-bound regime.

`TENSORHIVE_TOPK_DECODE`, `TENSORHIVE_STATIC_PER_LAYER`,
`TENSORHIVE_EXPERT_GPU_MB`, `TENSORHIVE_IO_MODE`, `TENSORHIVE_MOE_PROF` are
the main knobs; see `AGENTS.md` for the full list and the measured constants.

## Usage

```powershell
# What can this machine do?
.\tensorhive.exe devices

# Inspect a model
.\tensorhive.exe info --model stories15M-q4_0.gguf --json

# Preflight memory plan (headers only, no weights loaded)
.\tensorhive.exe memory-plan --model qwen2.5-coder-7b-q4_k_m.gguf --ctx 4096 --parallel 2

# Generate on the GPU (falls back to CPU automatically)
.\tensorhive.exe generate --model qwen2.5-0.5b-q4_k_m.gguf --prompt "Once upon a time" `
  --max-tokens 128 --ctx 512 --temp 0.8 --top-k 40 --top-p 0.95 --kv-int8 `
  --expert-cache-mb 512 --threads 8 --device auto

# Same, but capped at 85% device load and 85% of free VRAM
.\tensorhive.exe generate --model qwen2.5-0.5b-q4_k_m.gguf --prompt "Once upon a time" `
  --device cuda --util-cap 0.85 --vram-share 0.85 --gpu-share 0.85

# Throughput (also prints p50/p95 inter-token latency)
.\tensorhive.exe bench --model model.gguf --tokens 64 --ctx 512

# Sweep expert-cache sizes and get a recommendation (MoE models)
.\tensorhive.exe tune --model moe.gguf --tokens 32 --sizes 0,512,2048,4096

# Multi-shard GGUF sets open as one model: point at any shard
.\tensorhive.exe info --model "model.Q4_K_M-00001-of-00002.gguf"

# OpenAI-compatible server
.\tensorhive.exe serve --model model.gguf --host 127.0.0.1 --port 8080 --ctx 1024 --parallel 2

# Speculative + K-quant example
.\tensorhive.exe generate --model qwen2.5-0.5b-q4_k_m.gguf --prompt "The capital of France is" `
  --temp 0 --speculative --draft-n 3 --draft-k 4 --prefetch 2 --kv-int8

# Intel NPU (needs an OpenVINO IR model + pip install openvino-genai)
.\tensorhive.exe npu --model path\to\openvino-model --prompt "Hello" --target NPU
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

The CUDA kernels are optional: if `nvcc` is not found at build time the PTX is
empty and the engine uses cuBLAS or the CPU. Cross-compiles for
`aarch64-linux-android` (phones, CPU + OpenCL) and `aarch64-apple-ios`.

## Tests

```powershell
.\verify.ps1
```

Runs the unit tests (quant formats, SIMD kernels, speculative drafts, memory
plan formulas, continuous batching), the
synthetic MoE integration test (router, expert cache hit/miss/eviction,
prefetch counters, int8 KV, generation) and, on a machine with a GPU, the CUDA
kernel-vs-CPU parity test. Then, when a model is present: info/JSON, tokenizer
round-trip, greedy generation, int8-KV generation, bench, the OpenAI endpoints,
K-quant models, speculative parity, streaming, `--parallel 2`, memory-plan
text/JSON, and CUDA/OpenCL output parity with the CPU. If no model is available it downloads
stories15M (falling back to a DoH-resolved address when UDP DNS is blocked).

## Limitations

- GPU offload: the CUDA device forward covers attention, norms, RoPE, dense
  FFNs and statically-placed MoE experts; MoE experts outside the VRAM
  placement still run in the CPU tier (one activation round trip per MoE
  layer), and the OpenCL backend offloads only the matrix-vector products.
- Speculative decoding is prompt-lookup n-gram only (no trained MTP head); it is
  exact and helps repetitive output, but can be slower on creative text.
- Continuous batching interleaves one prompt chunk per step with decode rows;
  the mixed decode+prefill step is not CUDA-graph captured yet (the
  single-sequence CLI path is), and prefill attention for the chunk falls back
  to per-row paged attention for singleton rows in the mixed batch.
- IQ-quants beyond IQ4_NL are not implemented; K-quants and classic quants are.
- Tokenizer pretokenization for GPT-2 is an approximation (Rust regex has no
  lookahead); SentencePiece mode is score-based like llama.cpp.
- NPU execution of GGUF LLMs is blocked by OpenVINO's dynamic shapes on the NPU
  plugin; the OpenVINO bridge itself works (verified on CPU).

## License

GPL-3.0-or-later.
