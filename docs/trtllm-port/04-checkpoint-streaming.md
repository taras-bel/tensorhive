# 04 — Striped Read-Ahead Checkpoint Streaming (load-path and prefill patterns)

## Source

Verified in upstream clone, `tensorrt_llm/_torch/models/checkpoints/hf/rank_striped_read_ahead.py` — exact constants:

- `_CHUNK_SIZE = 256 MiB` — extents striped across node-local ranks.
- `_READ_SIZE = 8 MiB` — one pread per I/O step (also the cancellation granularity).
- `_WORKERS_PER_RANK = 16`, `_WORKERS_PER_LOAD_GROUP = 64` — reader thread concurrency.
- `_HOST_MEMORY_HEADROOM_BYTES = 16 GiB`, `_HOST_MEMORY_HEADROOM_FRACTION = 0.1` — admission check: read-ahead is admitted only if `checkpoint_bytes <= available - max(16GiB, 10%·total)`; otherwise fall back to native lazy mmap.
- Residency refresh loop: `_RESIDENCY_POLL_SECONDS = 5.0`, `_REFRESH_MAJOR_FAULTS = 1024`, cooldown doubling `_REFRESH_INITIAL_COOLDOWN_SECONDS = 10` → max 60s. Rationale documented in their comments: page cache may drop clean read-ahead pages before materialization consumes them (their example: Lustre DLM lock cancellation); materialization then faults pages back **one mapping at a time, far slower than parallel preads**. Node major-fault count is the observable signal; readers re-read their disjoint extents.
- `TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE=1` — `POSIX_FADV_DONTNEED` after load completes, moving latent page-cache-drop stalls into startup where they are parallel instead of runtime where they are serial.
- `TRTLLM_HF_WEIGHT_CACHE` — tiny fingerprint (shape/dtype/sampled sum) detects checkpoint mutation; mismatch triggers self-healing re-read.

## Applicability to tensorhive — honest assessment

This system solves **one-shot load**, not steady-state expert paging. But four of its patterns transfer:

### 1. Parallel striped prefetch into page cache — for prefill

tensorhive prefill is ~8.2 tok/s and touches most experts per chunk. The expert-major prefill plan (sglang-port/06) already restructures prefill into expert-major waves; this TRT-LLM pattern is the read engine for it: ahead of the wave, K reader threads pread the needed expert extents at 8MiB granularity into memory (or directly into pinned staging rows), overlapped with the previous wave's compute. The striping is trivial at batch=1 single-file: stripe = round-robin over the sorted extent list.

On Windows: no `posix_fadvise`; use overlapped `ReadFile` into our own buffers (the direct-admission path already exists), or `PrefetchVirtualMemory` for the mapped view. Their 8MiB read granularity matches NVMe sweet spot measurements from strata (merged reads 2.3→6.6 GB/s) — validate against our drive.

### 2. Admission check before prefetching

`checkpoint_bytes <= available - max(16GiB, 10%)` — a one-line guard that prevents read-ahead from causing the very eviction pressure that destroys it. For tensorhive the analog: **never prefetch expert bytes beyond (RAM tier budget − resident working set − headroom)**; the byte-budget scheduler (strata-port/02) needs exactly this admission rule. Their headroom formula (max of absolute and fractional) is worth copying verbatim.

### 3. Residency refresh — the page-cache betrayal detector

Key insight: reading ahead into page cache is not a guarantee the pages stay. On Windows the analog of major faults is hard faults visible via performance counters / `GetProcessMemoryInfo` (or per-map fault counts in ETW). **For our tier-managed design this is mostly moot** — we read into owned buffers, not page cache — but the *diagnostic pattern* transfers: if we ever use the file-backed mapping as a second-chance tier (vllm-port/06), we need the fault-rate monitor to detect the OS dropping pages underneath us, because a "hit" that hard-faults is secretly a disk read on the critical path.

### 4. Fingerprint self-heal

Cheap sampled fingerprint of weight files (shape + dtype + sampled sum) verified at load; mismatch → rebuild cache artifacts. sglang paged_experts does the same with digests for its `.experts` cache files. When tensorhive gains a repacked per-layer expert-file layout (sglang-port/01), copy this validation discipline: **detect staleness, never serve corrupt**; self-heal by rebuild, never fail hard.

## What does NOT transfer

- Rank striping itself (multi-GPU load balancing) — batch=1 single GPU.
- Native lazy safetensors mmap as fallback — GGUF layout differs; our mmap story is the Windows file-backed mapping analysis in vllm-port/06.
- The `DONTNEED` release step — Windows has no equivalent; closest is `VirtualUnlock`/`DiscardVirtualMemory` (Windows 8+), which exists and should be evaluated for the same purpose: moving eviction cost to a controlled moment. Unmeasured — flag for the Windows I/O experiment matrix in vllm-port/06.

## Integration points

- Prefill expert-major waves (sglang-port/06): reader-thread pool + 8MiB preads + admission check.
- Byte-budget scheduler (strata-port/02): adopt the headroom formula as the admission gate.
- Repacked cache validation (sglang-port/01): fingerprint + self-heal rebuild.

## Validation plan

1. Measure pread size sweep (1/2/4/8/16 MiB) on our NVMe through the direct-admission path; confirm or adjust 8MiB.
2. Prefill A/B: expert-major waves with and without striped parallel prefetch. Expectation from sglang/htsglang measurements: prefill chunk times should drop several-fold on long prompts.
3. Fault-monitor experiment (only if mapped second-chance tier is built): induce memory pressure, measure hard-fault rate on "resident" pages.

## Effort

Folded into sglang-port/06 implementation — this doc contributes constants and the admission/validation rules, not a standalone system. ~1 day of the work is attributable here.
