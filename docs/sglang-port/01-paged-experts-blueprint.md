# 01 — Paged Experts: the complete blueprint port

Source: upstream sglang `python/sglang/srt/layers/moe/paged_experts/` (5,180 lines) + `docs/docs/advanced_features/paged_experts.mdx`. Production-measured: DeepSeek-V4-Flash (137 GiB experts) on RTX 5070 Ti 16GB + 62GB RAM → ~14 tok/s decode.

## Why this document exists

This is the only production implementation across all studied ecosystems of exactly tensorhive's three-tier problem (VRAM slots / pinned RAM rows / NVMe backing). It is more mature than anything we would design from scratch: correctness invariants, startup validation, failure discipline, and hardware-calibrated overlap parameters are all documented. Port the architecture, adapt the details to GGUF/Windows/Rust.

## Architecture

```
GPU:   K slots per layer (K ≥ top_k; auto-sized from leftover VRAM after KV)
RAM:   R pinned rows per layer (R ≤ E; budget-limited)
NVMe:  per-layer .experts flat file, all E experts, read-only after build

Per-layer file format:
  [4 KiB header: magic "SGLPEXC\0" + u32 len + JSON metadata]
  [expert 0 object][expert 1 object]...  each object 4 KiB-aligned
  object = concatenation of each paged tensor's row for that expert, rows 4 KiB-aligned
```

Key design decisions and their rationales:
- **File per layer, expert-contiguous objects**: one expert = one contiguous read range. (htsglang independently confirmed: non-contiguous safetensors layout was a measured deficit; GGUF expert-contiguity is our existing advantage — keep it.)
- **4 KiB alignment everywhere**: enables O_DIRECT/no-buffering IO and preadv directly into pinned row memory with zero copies when rows are aligned and full.
- **Read-only after build**: eviction NEVER writes back. Tiering is pure LRU on rows and slots; disk file is the immutable source of truth. This eliminates the entire write-back consistency problem.
- **Nothing is ever computed on CPU**: experts are always copied to GPU and computed there. (Contrast with doc 04's CPU lane — a separate decision.)

## The decode step mechanics

1. Router produces topk ids → distinct experts ordered: **resident first, then host-row, then disk-only** — "a disk read never evicts a host row a later wave still needs" (`plan_waves`).
2. Waves of ≤K experts; resident waves run immediately; missing experts page in.
3. Routed ids remapped through `expert→slot` map; fused-MoE kernel runs per wave WITHOUT final top-k sum; outputs merged in FP32, then standard top-k reduction — **result independent of wave splitting** (correctness invariant, bit-identical for unquantized/FP8/INT8 verified).
4. LRU eviction: OrderedDict expert→slot, move-to-end on use, evict from tail. htsglang adds: resident+scratch split `[R+C]` slots, scratch for streaming misses.

## Device-planned decode (CUDA-graph path — informational)

JIT kernel does the LRU decide ON GPU; writes page-in plan + doorbell bitmap; mailbox in pinned memory (host polls flags every ~50µs); GPU kernel spins on reply ticket up to 2000ms; on timeout the step runs with stale slots and **is replayed after page-in completes** (recurrent state saved/restored first on hybrid models).

For tensorhive: we don't use CUDA graphs for the expert path — simpler host-orchestrated version: host computes the plan synchronously (it's microseconds), issues reads, GPU waits per-wave. The timeout-replay discipline is still worth copying as a correctness fallback.

## Precopy (the measured prediction mechanism)

After layer i's gather, a **side CUDA stream runs layer i+1's router GEMV** (`x @ gate.T`, trivially cheap — for Mixtral gate is [8, hidden]) on the SAME hidden input, then copies up to `MAX_COPIES=3` predicted non-resident experts into the next layer's LRU slots (never evicting a predicted expert), at a narrow grid: `copy_blocks = min(32, SMs//2)`.

**Measured on RTX 5070 Ti (70 SMs)**: copy at 32 blocks costs −1.6% layer compute bandwidth; at 256 blocks it slows the layer 1.7-2×. Grid discipline matters — half the SMs at most.

Margin rule: predicted expert must beat the (top_k+1)-th logit by `MARGIN=0.0` — i.e., must be in the top-k prediction set at all. Counters track planned/used/wasted/skipped.

**NOTE**: their precopy covers host→GPU only. The disk-tier read path has NO prediction — that's doc 02, our extension.

## Startup and the expert cache

- First start writes every layer's file once (~size of expert weights), keeping 8 GiB disk free; `posix_fallocate` before writing (ENOSPC fails early, not as SIGBUS); pwrite in ≤64 MiB batches; fsync; **publish = atomic rename**; concurrent starts can share the directory safely.
- Later starts read files straight into host store — Qwen3-30B GPTQ-Int4: 33s cold → 22s warm; FP8: 51s → 29s.
- **Staleness validation**: after reading cache, still load checked groups from checkpoint with current code — first topk experts, last topk, first-shifted-by-one, and a freshly random-sampled group per start — byte-compare; mismatch → rebuild file. Over restarts every expert gets checked. Self-healing.
- Cache key covers: checkpoint files (path+size+mtime), package versions, per-layer format/runner/repack-source-content. One set per model — no unbounded growth.
- `MADV_WILLNEED` on checkpoint pages during startup replay; `MADV_PAGEOUT` after — checkpoint pages don't push memory to swap. Windows equivalents: `PrefetchVirtualMemory` / `DiscardVirtualMemory` (verify) or rebuild-based fallback.

## IO parameters (calibrated)

- `_READ_WORKERS = 6` threads for single-expert reads — "a few keep an NVMe queue busy"
- `_READERS = 4` for bulk startup fill
- `_BATCH_BYTES = 64 MiB` write batches; `IOV_MAX = 1024` segments per preadv
- preadv segments: aligned+full rows go directly into destination row memory (zero-copy); others into page-aligned staging then memmove

## O_DIRECT decision — resolving with our NO_BUFFERING negative

They use O_DIRECT everywhere including runtime disk-tier reads, rationale: host rows are the managed cache; file cache would duplicate managed content and "crowd out the memory the host store pins". **This is consistent with our reconciliation rule** (bypass is correct when managed-tier coverage is high). Our measured negative came from a design WITHOUT a proper row cache — the file cache was the accidental second tier. Decision for tensorhive: implement the row cache FIRST with buffered IO (current behavior), measure; then A/B no-buffering once rows cover the hot set. Windows: `FILE_FLAG_NO_BUFFERING` + aligned reads + `ReadFileScatter` as preadv equivalent.

## Sizing discipline

- K auto-sized: KV cache aim reserved first, expert slots take leftover static budget in one allocation. `K // top_k` caps concurrent rows in graph decode — **verify rows multiply slot demand** (relevant for speculation: Mixtral top-2, K slots must be ≥ 2 × verify_rows for full residency... in practice waves handle overflow).
- htsglang KV-regain ordering: `gc → empty_cache → barrier → mem_get_info` — size pools only after release actually happened; refuse rather than oversize.
- WSL2 caveat: pinned memory capped at ~half system RAM — relevant if user runs under WSL; native Windows has its own pinning limits (doc 07).

## Port order for tensorhive

1. Repack/reuse GGUF expert-contiguous layout (already close — verify alignment to 4 KiB; pad if needed)
2. Pinned row store in RAM with LRU (R rows per layer)
3. VRAM slot table with slot-remap + wave execution (replaces current cache)
4. Demand-read path: overlapped ReadFile/ReadFileScatter directly into row memory
5. Precopy host→GPU on side stream (their design verbatim)
6. THEN doc 02: extend prediction to disk reads
