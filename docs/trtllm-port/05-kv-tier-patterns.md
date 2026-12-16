# 05 — Multi-Tier Eviction Patterns from KV Cache Management (conceptual reuse)

## Source

Upstream `cpp/tensorrt_llm/batch_manager/storageManager.h`, `config.h`, `batchedPageCopy.h`, `page.h` — a production GPU/host/disk KV cache tiering system. KV is not tensorhive's bottleneck at batch=1, so this doc is **pattern extraction for the expert tiering system**, not a KV implementation plan.

## Patterns worth extracting

### 1. Batched page-copy granularities

Offload copies batched at ~32KiB granularity, onboard at ~64KiB. The general principle: **there is a minimum copy granularity below which per-copy overhead dominates** — for expert H2D staging in the slot pager, batch small expert tensors into single copies rather than per-tensor memcpys. Our experts are ~100MB triples, far above these granularities, so this matters mainly if we ever page at sub-expert granularity (partial expert rows — a documented future option in sglang-port/01, which pages per-row already).

### 2. Keep-disk-copy (write-through retention)

A page restored from disk **retains its immutable disk slot**; later eviction can skip rewriting if the copy survives. Disk-copy counters distinguish retained/created/reused/reusedPending/writeThrough.

**Direct transfer to expert tiering**: tensorhive experts are *immutable* — the GGUF on disk IS always a valid copy. This means eviction from RAM tier is always free (drop, never write back). TRT-LLM's machinery for tracking whether a disk copy exists is trivially satisfied in our case — worth stating explicitly in the tier design because it makes our eviction strictly cheaper than any KV-tier design in any of the studied systems. The one exception: if we introduce a **repacked layout** (sglang-port/01 per-layer `.experts` files), the "disk copy" for eviction purposes is the repacked file, not the GGUF — the tier system must know which file backs each resident extent.

### 3. Priority-based drop-vs-offload

`coldTierOffloadMinPriority`: low-priority unreferenced pages are **dropped rather than offloaded** — i.e., eviction cost is paid only for pages valuable enough to justify it. For tensorhive: since drop is always free (immutable weights), the analog decision is not drop-vs-write but **drop-vs-keep-in-RAM**, which is just eviction policy. The transferable idea is *cost-aware eviction*: eviction should prefer victims whose re-read cost is lowest (small experts, fast-to-read extents) when hit probability is comparable. This is a refinement over pure recency+frequency (mlxlm-port/01): weight the frequency by re-read cost. Cheap to test in the trace-replay simulator (trtllm-port/02) before implementing.

### 4. Cold-page quantization

`tensorrt_llm/_torch/kv_cache_compression` — quantize pages only when they go cold. Not applicable to expert weights (already Q2_K; no headroom to quantize further without quality collapse). Recorded as a dead end for weights. BUT the *tiered-fidelity* idea has one possible echo: if a future RAM tier stores experts in a *more compact* representation than the read format... no — Q2_K is already the compact representation. True dead end, documented so nobody revisits.

### 5. Stream-ordered migration

Eviction migrations GPU→host→disk are stream-ordered copies, consistent with the no-host-sync discipline of trtllm-port/03. Reinforces the same pattern from a second subsystem.

## What does NOT transfer

- The entire KV problem itself: at batch=1 with moderate context, KV is small and resident. The mlxlm-port/04 KV compression reference covers the future 100k+ context case.
- Multi-priority request-level scheduling — batch=1.
- Their disk tier for KV is a write-back cache of *computed* data; our expert tier is a read-through cache of *immutable* data. Read-through is strictly simpler; do not import write-back complexity anywhere.

## Integration points

- Tier-cost-aware eviction variant → trace-replay simulator experiment (trtllm-port/02 item 3).
- Immutable-weight simplification → documented invariant in the paged-experts port (sglang-port/01).
- Repacked-file backing awareness → cache metadata design (sglang-port/01 + trtllm-port/04 fingerprint validation).

## Effort

Zero standalone. These are design constraints folded into the paged-experts port and the eviction-policy simulation.
