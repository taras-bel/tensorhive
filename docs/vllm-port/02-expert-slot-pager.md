# 02 — Expert slot pager: leoustc blueprint + upstream ring + device semaphores

## Why this document exists

leoustc/vllm-moe is the only fork implementing exactly tensorhive's core problem: paging expert weights from a host tier into a bounded VRAM slot cache with prefetch overlap. Combined with upstream's PrefetchOffloader ring arithmetic and the sm80 fork's device-semaphore signaling, this is the complete execution substrate for expert streaming — absorbing strata-port 01-03 into one coherent design.

## leoustc architecture (measured: slots 16/32/64/72 → 21/34/53/59 tok/s on A100)

**Slot cache**: compact numbered GPU slots; `slot_map[expert_id] → slot_id` dense array (−1 absent). Fused-MoE runs on the compact staged weight tensor with remapped topk_ids. Weights of tokens routed to absent experts are zeroed so multi-wave outputs sum correctly.

**Waves**: per forward, count tokens per expert (bincount on topk ids) → sort descending → split into waves of ≤ active_expert_budget. Resident waves execute immediately; missing waves wait on the pager.

**Pager thread**: per-layer daemon (5ms poll + condition variable). `pager_step()` picks highest-token-count missing expert, reserves a slot (evicting non-executing non-protected victim), issues H2D on a **pool of 2 dedicated copy streams**, records a `ready_event` per load. Compute stream `wait_event` — no host sync in the hot path. `_slot_safe_events`: slot refill waits until prior reads finish.

**Eviction**: victim = min(recent_token_count, last_used_step) — LFU-primary, LRU-tiebreak. States: loading/resident/executing/evicting. Executing + currently-requested are protected.

**Guardrails**: hard error if a batch routes to more experts than slots; auto-budget = free_vram // max_expert_bytes measured with mem_get_info; startup prefetch of budget random experts per layer.

**Measured locality effect**: repeated-prompt workload 76-82 tok/s vs 59 random (+30-40%) — expert locality is real and exploitable.

## Upstream PrefetchOffloader ring arithmetic (config/offload.py, offloader/prefetch.py)

- `StaticBufferPool`: pre-allocated GPU slots; **layer i permanently owns slot `i % prefetch_step`** — compute never swaps pointers, CUDA-graph friendly.
- Fork-join: record event on compute stream → copy stream waits it → async copy from pinned storage → record copy-done event. Event-based (not wait_stream) for graph compatibility.
- For tensorhive: expert granularity instead of layer granularity; slot ownership keyed by expert id, not position.

## Device semaphore signaling (sm80 PLE fork — cleaner than events)

`cuStreamWriteValue32` after H2D completes on copy stream; compute stream `cuStreamWaitValue32` on the device flag — **the GPU stream itself waits, no host round-trip, no event objects**. Works under graph capture. In Rust/cudarc: raw driver API calls, ~30 lines of glue. This is the preferred signaling primitive; events are the fallback.

## Quest negative result (kvoffload fork) — the protected-scratch rule

Cross-layer speculative prefetch measured: **in the worst case (zero overlap between speculation and reality) Mode 2 can be 2× SLOWER than no speculation**. Their mitigation: `block_ordering="mixture"` — previously-selected blocks protected from eviction. **Rule for tensorhive: speculative prefetch may only fill FREE/SCRATCH slots — it must never evict an LFU-hot resident on a guess.** Eviction pressure comes only from demand misses. This unifies with strata's lookahead design: lookahead drives prefetch into scratch capacity sized by the byte budget (strata-port 02 scheduler).

## tensorhive design synthesis

```
Demand path (per layer, per step):
  router logits → topk expert ids (K rows in verify mode)
    → partition: resident (hit) / RAM-tier / SSD-miss
    → resident rows start compute immediately (wave 0)
    → RAM-tier: pinned H2D copy on copy-stream pool → device-semaphore per slot
    → SSD-miss: overlapped ReadFile (direct admission, strata/evl3 design)
                → pinned staging → H2D → semaphore
    → compute stream waits per-expert semaphore, executes wave as experts land

Prefetch path (predictive, scratch-only):
  RouterLookahead (strata 01) and/or momentum predictor (mlxlm 01)
    → byte-budget scheduler (strata 02) admits prefetch jobs
    → scratch slots only; demand misses may preempt/scratch-evict freely

Eviction: LFU(token-count) primary, LRU(step) tiebreak; hysteresis window (already have);
  scan-resistance (mlxlm ipsupport: prompt-phase accesses don't count toward eviction);
  recency+frequency counters (FlashMoE: +51% hit rate).
```

## Key integration points in tensorhive

- `src/expert_cache.rs` (VRAM tier): add slot_map indirection + states + LFU/LRU victim selection — currently hysteresis-only.
- `src/moe.rs` forward: wave-partition execution instead of all-or-nothing expert gathering.
- Copy-stream pool: currently single-stream reads; add 2 CUDA streams + per-slot semaphore/ring.
- Verify-mode batching (doc 01): the dedup requirement means expert loading is keyed by (layer, expert) for the whole verify batch, not per row — one fetch serves K rows. This is where speculation pays in a disk-bound engine.

## Numbers to reproduce / calibrate

- leoustc slot-scaling curve on our hardware: slots per layer vs tok/s (their knee was ~64-72 of 128 experts; Mixtral has 8 experts/layer × 56 layers — the analog is VRAM slots for hottest experts across all layers).
- Copy-stream count: 2 was their default; measure H2D overlap efficiency 1/2/4 streams.
- Wave-0-first latency win: time-to-first-compute when some experts resident vs all-miss.

## Dead ends recorded

- expandable_segments / allocator GC knobs: measured net negative for fragmentation (ampere production forensics). Pre-sized arena instead (doc 06).
- Hard error on batch > slots is unacceptable for us: guarantee ≥ top_k=2 slots per layer minimum (Mixtral top-2 of 8 — trivially satisfiable), wave the rest.
