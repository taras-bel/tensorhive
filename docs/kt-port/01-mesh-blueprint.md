# 01 — MESH: the disk-streaming expert residency blueprint (raqiu fork)

## Source

`raqiu/ktransformers` diff — `kt-kernel/operators/mesh/` ~3,900 lines of new C++ + Python wiring. Measured on a 2-NUMA 8-GPU server, but the architecture is single-GPU applicable. **This is the only measured, working implementation of tensorhive's exact architecture found in nine ecosystem studies.**

## Measured results (their MESH_BENCHMARK_GUIDE.md)

| Config | Decode | RAM | Disk reads |
|---|---|---|---|
| 397B BF16 (~794GB on SSD), stock kt | 14.20 tok/s | 750 GiB | 4,250 MB/s |
| 397B BF16, MESH cap=256 | **20.56 tok/s (+45%)** | **391 GiB** | **200 MB/s** |
| 35B BF16, stock | 37.6 tok/s | 87 GiB | — |
| 35B BF16, MESH cap=64 | **77.3 tok/s (+105%)** | 42 GiB | — |
| AMXINT4 | +9-11% decode | — | — |
| **Long prefill** | **−16% to −46% WORSE** | — | — |

The disk-read reduction (4,250→200 MB/s) is the headline: most demand reads are eliminated by caching+deferred compute; the few that remain are the true misses. Long-prefill regression is the documented weakness: slot-management overhead exceeds cache gain on bulk streaming — **bypass mode mandatory** (see below).

## Architecture — verified components

### 1. Expert file layout (`mesh_config.hpp`)

Per-expert offsets+byte-counts for gate/up/down/scale/mins in one file; `down_stride` for non-contiguous TP slices. Scale/mins (small) preloaded once per layer at boot into NUMA-local buffers — steady-state reads are just 3 SQEs (gate/up/down). **tensorhive note**: GGUF expert triples are already contiguous per tensor; the repacked per-layer layout (sglang-01) achieves the same single-read property. Preloading scales separately is GGUF-N/A (scales inline) — skip.

### 2. Slot pool (`mesh_slot_pool.hpp`)

Per-(layer,TP) NUMA-local slot array, one bulk `numa_alloc_onnode` at startup, **no alloc/free on hot path** (converges with lmdeploy-01/mlc-02 — fourth confirmation). State machine per slot: `BASELINE→LOADING→CACHED→DEMOTING` with `active_readers` refcount + mutex/CV. **Critical correctness lesson**: lookup+state+reader+pointer must be acquired inside ONE lock — their earlier split-lock version segfaulted when a slot was evicted+rebound mid-acquire (TOCTOU). In Rust: the slot table entry behind a single RwLock or atomic-packed state, never separate queries.

### 3. I/O engine (`mesh_io_uring.hpp`)

io_uring + O_DIRECT, **no mmap, no page cache** — SQ depth 256, per-expert 3 SQEs chained, refcounted `PendingRequest` across SQEs → `on_complete` → `mark_cached`. Scattered non-contiguous reads issued as per-row pread AFTER `io_uring_submit` so they overlap DMA. Failed reads never mark CACHED.

**Windows port mapping** (nobody has done this — tensorhive-specific):
- io_uring → IOCP with `ReadFile` scatter at offsets (our existing overlapped read path)
- O_DIRECT → `FILE_FLAG_NO_BUFFERING` — **but careful**: our measured negative at low coverage (vllm-06/mlxlm-01). MESH can bypass cache because its slot pool IS the cache (coverage ~managed). Adopt NO_BUFFERING only for reads landing in managed slots, keep buffered reads for anything else. This resolves the tension precisely: cache bypass correct only when the managed tier is the residency mechanism.
- numa_alloc_onnode → plain VirtualAlloc (single socket) or VirtualAllocExNuma if ever multi-socket.

### 4. Scheduler (`mesh_scheduler.hpp`) — the priority key design

Global priority queue keyed by `schedule_key`: prefill = `layer_idx`; decode immediate = `timeline_step × total_layers + layer_idx`; **deferred = +1** — deferred experts are scheduled at the same priority as the NEXT layer, which is exactly the overlap window. Per-TP drain. **This is a concrete implementation of the lookahead concept** — sglang-02's SSD prefetch fits into this key structure naturally: speculative/lookahead reads get keys further out (`+2`, `+3` layers) so demand always preempts them.

### 5. Decode path split (`mesh_decode.hpp`)

Per token: top `original_k − defer` experts by router score → immediate (GPU-resident or CACHED; missing → **blocking read** — the critical path cost); remainder → deferred (async read + compute next layer). First N layers get full residency cap (front-loading). **The blocking read on miss is the honest cost** — MESH does not pretend misses are free; it minimizes their probability × cost product.

### 6. Eviction (`mesh_eviction.hpp`)

Two predictors: **HeatTracker** — EMA of gating scores (γ=0.7 in-layer, β=0.5 cross-token decay); **MarkovTracker** — sparse inter-layer transition matrix T[L][s][t] = P(expert t at L+1 | expert s at L), 16 entries/row. Score = policy_rank + lookahead_weight × max(heat, markov_prior); victim = lowest score. **Documented bug they hit**: β applied per-layer instead of per-token destroys all history in 40 layers — EMA timescale discipline matters; validate with synthetic traces.

NOTE: Markov used only for eviction scoring, never prefetch. tensorhive can test whether it works for prefetch too — offline replay decides.

### 7. Prefill (`mesh_prefill.hpp`) — temporal double buffer

Layer-major streaming: buffer A computes layer L while buffer B prefetches layer L+1's non-resident experts; roles swap per layer. Pointer-swap promotes high-frequency temporal experts into the persistent slot pool. **This IS sglang-06 expert-major prefill implemented independently** — second working example, convergent design.

### 8. Their known gaps (honesty)

- `submit_gating_scores_with_cuda_stream` never wired — stats counters read 0 (even production forks ship loose ends; our telemetry-first plan avoids this).
- cap=128 trips memory-balance checks — capacity accounting must be consistent end-to-end.

## Integration into tensorhive — the hybrid design

MESH is the architectural backbone; combine with:
- sglang-01 file format/wave correctness invariants (merge-invariant bit-identical ordering)
- modular-01/02 Rust idioms (PriorityPool, lanes, Pollable) for the IOCP implementation
- springrain GEC semantics (doc 02) for admission/eviction refinement
- cfao doorbell (doc 04) for compute-completion signaling

## Validation plan

1. Offline trace replay validates Markov/heat eviction vs LRU/LFU baselines BEFORE building (trtllm-02 telemetry).
2. Microbench: IOCP scatter-read throughput at MESH-like access pattern (3 tensors/expert, 2 experts/layer, random layer order) on our NVMe.
3. A/B: demand-only vs MESH-with-deferred at fixed RAM budget — expect their +45-105% class improvement, scaled by our smaller E=8.

## Effort

This is the core of program items 2-3 combined: 1-2 weeks for the skeleton (slot pool + IOCP engine + scheduler + deferred split), incrementally refined. Highest-value work in the entire program.
