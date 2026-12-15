# 03 — Expert streaming ring: state machine, fences, copy-ahead

**Value: HIGH | Effort: MEDIUM | Phase B**

The architectural pattern four independent sources converge on for moving weights between
tiers without stalling compute. masterlego built it for KV cache (measured), duyyudus for
prefill expert streaming (+5-11%), qlora for training-time expert parking, upstream for
weight-staging slots. tensorhive's tier.rs has the bones (WarmPool, prefetch) but not the
discipline.

## Sources

- masterlego `exllamav3/cache/stream.py` (~1100 lines) + `doc/kv_streaming.md` +
  `doc/kv_streaming_report.md` — measured on RTX 3090 (19-21 GB/s effective streaming)
- duyyudus `model/moe_cpu_host.py` — `EXL3_MOE_STREAM_AHEAD_MB` copy-ahead ring, +5-11% prefill
- qlora `training/expert_stream.py` (diff line 10222) — direction-aware prefetch, exact-size arenas
- upstream `cpu/moe_handoff.h` — STAGE job kind, dedicated stager thread, `pinned_free` ordering
- glm4x `util/xtier.py:95-115` — zero-copy device alias: cold experts read through the same
  pointer tables, arithmetic unchanged, only the address differs

## The state machine (masterlego §4.6, adapted to experts)

Per expert-slot in the ring:
```
HOST_ONLY → IN_FLIGHT → RESIDENT → CONSUMING → (free)
                ↑ ready event (copy stream)      ↑ consumed event (compute stream)
```

Key rules:
1. **Two events per slot**: `ready` recorded on the copy stream when DMA completes;
   `consumed` recorded on the compute stream after the last read. Slot reuse waits on
   `consumed`, NOT on `ready` or copy completion — the next tenant may issue on a different
   stream than the previous reader.
2. **Publication ledger is an end-cursor, not a max** — masterlego's bug story: a stale
   high-water mark forced full refills every step (142 vs 407 tok/s). Track "contiguous
   published prefix", not "highest written".
3. **Span coalescing**: merge adjacent expert/page ranges into contiguous runs — one copy
   per run. (cascade fork of strata measured the same at disk level: 2.3→6.6 GB/s.)
4. **Auto-sizing**: resident window sized at init as free-VRAM − ring − partials-reserve
   − 512MiB headroom. While everything fits, run the stock fast path with an identity map —
   zero streaming overhead when not needed.

## Copy-ahead scheduling (duyyudus)

Split the layer pass into `submit_begin`/`finish`: as soon as **routing is known** for a
layer, the selected experts' DMA into the ring starts; GPU-resident-expert compute enqueues
next; streamed-expert compute enqueues behind the copies. Copies overlap compute instead
of gating it. Measured +5-11% on 60K prefill.

**tensorhive decode translation**: routing for layer L is known after layer L's router
matmul (~tiny). But we want experts BEFORE the layer starts — that's what strata-port 01
RouterLookahead provides (run layer L+1's router on the hidden state during layer L).
The ring is the *execution substrate*; lookahead is the *demand oracle*. They compose:
```
layer L compute starts
  → lookahead router L+1 runs (microseconds, CPU)
  → predicted experts for L+1 enter ring as IN_FLIGHT (disk or RAM→VRAM)
  → layer L compute proceeds (~20ms disk-bound)
  → layer L+1 starts: hits compute from ring, misses fall back to zero-copy/CPU
```

## Direction-aware prefetch (qlora expert_stream.py)

`ensure(layer)` prefetches the next `slots-1` layers **in the current traversal direction**
(forward/backward inferred from access order). Evicted entries rebind to host views so
stale reads fail loudly (tripwire, not silent corruption). Exact-size pinned arenas per
layer — torch's allocator would round 31GB→48GB locked; ours must not.

## Zero-copy fallback, not copy-everything (glm4x xtier)

The end-state design from glm4x: cold experts don't get copied at all — kernels read them
**in place over PCIe through aliased pointers**; the CLOCK cache copies only repeat-hit
experts into VRAM slots. Measured miss cost: 9.4MB expert ≈ 0.75ms on PCIe 3.0 (~12.5 GB/s);
on our measured 48GB/s zero-copy, a 100MB expert triple reads in ~2ms vs ~8ms from NVMe.
This is the fusion point with strata-port 04: the ring handles *hot* residents; zero-copy
handles *warm* ones; disk reads only truly cold experts.

## tensorhive implementation shape

```rust
struct StreamRing {
    slots: Vec<Slot>,            // fixed VRAM or pinned-RAM buffers, exact expert size
    states: Vec<SlotState>,      // Free | InFlight(seq) | Ready(seq) | Consuming(seq)
    ready_events / consumed_events,  // CUDA events or our interrupt-based equivalents
    published_cursor: ...        // contiguous completion, not max
}
```
Integration points:
- `src/tier.rs` — WarmPool becomes a ring client; `load_expert_copy_direct` becomes a
  ring fill operation; the parallel positioned-read path (35% win) becomes the disk leg
- `src/cuda.rs` — events already exist via our interrupt-based sync; stream ordering is
  single-stream today, copy stream is new work
- `src/engine.rs` — layer loop calls `ring.ensure(layer+1, predicted)` right after the
  router of layer L completes

## What NOT to do (measured negatives in sources)

- Don't reuse slots on copy-completion alone — consumed-event ordering (masterlego)
- Don't publish by high-water mark — contiguous cursor (masterlego, 2.9× regression when wrong)
- Don't memcpy evicted experts back to RAM when zero-copy re-read is faster (strataq copy-back
  rule: copy only if ≥1.2× faster than re-read — at 48GB/s zero-copy the answer is usually NO)
- Don't round buffer sizes to pow2 — exact sizes (kytael/qlora: 31→48GB waste measured)

## Validation

1. Ring microbench: fill/consume overlap, measure effective overlap %
2. e2e decode with ring+lookahead (needs strata 01): ms/token decomposition — the `load`
   term should partially hide under compute; target: decode 0.85 → 1.1+ tok/s
3. Regression test: all-resident fast path must be byte-identical performance to today
   when everything fits (identity map, zero ring overhead)
