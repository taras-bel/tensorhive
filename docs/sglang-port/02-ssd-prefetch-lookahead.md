# 02 — SSD prefetch lookahead: the gap upstream left open

## Why this document exists

sglang's disk tier reads experts **on demand at routing time** — every disk read sits on the critical path of decode. Their mitigation is only a 2s-timeout-then-replay discipline. Their precopy mechanism predicts the next layer's experts but only uses the prediction for host→GPU copies. **Nobody in any studied ecosystem drives SSD reads from router-lookahead predictions** — this is the single biggest performance opportunity identified across all five fork studies, and it is ours to take.

## The math

tensorhive decode today: ~1150ms/token over 56 layers ≈ 20ms per layer. A single expert triple is ~100MB; at 5-6.5 GB/s parallel NVMe reads, fetching one expert takes ~15-20ms, two experts (top-2) ~30-40ms with overlap — the read essentially IS the layer time. Router-lookahead by ONE layer provides ~20ms of cover — exactly the magnitude needed. Two layers of lookahead provides ~40ms.

Compare with upstream sglang's regime: they target compute-bound-ish decode where host→GPU copies (~50-200µs at PCIe Gen5) are the cost — one layer of lookahead there covers microseconds. For disk-bound tensorhive the same mechanism covers the SSD latency, which is 50-100× larger. **The lookahead architecture is identical; only the target tier changes.**

## Design

```
Layer i execution:
  1. hidden_i available (input to layer i's MoE)
  2. [side stream] router GEMV for layer i+1 on hidden_i → predicted topk+margin experts
  3. partition predictions:
     - in VRAM slots → nothing
     - in RAM rows → precopy H2D (upstream design, narrow grid)
     - NOT in RAM rows → **SSD read into free/scratch host rows, started NOW**
  4. layer i compute proceeds (~20ms of cover)
  5. layer i+1 routing decision: compare actual vs predicted
     - hit: expert already in row or in flight — wait only for remainder
     - miss: demand-read starts here (today's behavior, worst case)
```

Refinements:
- **Depth-2 lookahead**: layer i+2's router can't run yet (needs layer i+1 output), but Mixtral routing momentum (mlxlm/SwiftLM: adjacent tokens reuse experts ~70%) means the CURRENT layer's expert set is itself a usable prediction for layer i+1 of the NEXT token. Two independent predictors: within-token lookahead (exact router math) + cross-token momentum (statistical). Evaluate both, cheaply, on real traces before building (doc 05 instrumentation).
- **Byte budget** (strata-port 02): prefetch competes with demand reads for disk bandwidth. EWMA byte budget; prefetch only idle capacity; demand always preempts.
- **Scratch rows only** (Quest negative result in vllm study): predictions fill FREE rows or a scratch partition — they never evict LFU-hot rows. A wrong prediction costs disk bandwidth, never cache content.
- **Margin/depth adaptation**: sglang uses MARGIN=0.0, MAX_COPIES=3 for copies. For disk reads the cost of a wrong prediction is higher (bandwidth + wear) — consider margin > 0 or top-1-only prefetch initially; calibrate from measured hit rates.

## Why prediction quality is probably adequate

- deepseek/strata measured next-layer router lookahead recall 59% at distance 1 (on their model)
- mlxlm/SwiftLM measured ~70% hit for momentum-based next-token expert prediction
- Even 40-50% hit rate is a win: hits save the FULL read latency (~15-20ms); misses cost only bandwidth that was idle (byte-budget enforcement)
- htsglang's two-grain measurement warns: activation-grain hit 0.82 translated to unique-grain 0.62 — measure unique-grain, it's what fetch traffic sees

## Interaction with speculation (doc 03)

Verify batches amplify the value: a correct prediction serves K rows at once. Conversely verify batches widen the expert union per layer — prediction must cover the union, not just top-2. Router-lookahead naturally produces the union: run lookahead for the verify block's first row; the experts it predicts serve all rows whose routing overlaps (which is most — ornith's fanout formula quantifies the disjoint fraction).

## Implementation outline

1. `src/lookahead.rs`: router weight extraction at load (tiny — Mixtral gate [8, 4096] per layer ≈ 64KB fp16); per-layer predicted-experts computation on CPU or GPU side stream
2. `src/prefetch.rs`: prediction → scratch-row assignment → overlapped ReadFile chain; completion integration into row LRU
3. Byte-budget scheduler integration (strata-port 02 — shared component)
4. Metrics: predicted/used/wasted per layer; critical-path wait time before/after

## Validation plan

1. Offline first: instrument current engine to log per-layer expert sequences; replay traces through both predictors; measure hit rates per lookahead distance on REAL agentic workloads — cost: hours, risk: zero
2. Then wire depth-1 lookahead with scratch rows; measure critical-path expert wait time (should drop 40-70% if hit rates confirm)
3. A/B: tok/s end-to-end at batch=1. Target: decode 0.8 → 1.5-2.5 tok/s before any other optimization, purely from latency hiding
