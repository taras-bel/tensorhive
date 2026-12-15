# 01 — Router lookahead predictive prefetch

## Source

- `deepseek/src/ds41/lookahead.cpp` (144 lines, complete implementation)
- upstream `engine/src/core/expert_source.cpp:3634-3922` (RouterLookahead) +
  io budget scheduler `:1216-1411`
- Measured recall (deepseek, Qwen 512-expert topology): distance 1 → 59%,
  distance 2 → 53%, distance 3 → 43% with 6 guesses
- deepseek decode result: 11.4 → 19.9 tok/s when combined with adaptive RAM tier

## Why our earlier negative result does not apply

tensorhive measured 38.7% hit for *static top-2 frequency* prediction and 36.9%
for *previous-token same-layer* (random baseline 25%). Those are blind
statistical guesses. The lookahead runs the **actual router matrix** on the
**actual hidden state**: transformer residual streams change slowly across
layers, so router(x_L) is a strong predictor of the layer L+1 decision.
The router weights are tiny (Mixtral: 8×6144 floats = 196 KB per layer —
the full set of 56 layers is 11 MB, permanently resident).

## Algorithm (from deepseek/lookahead.cpp, verbatim structure)

1. Dedicated pinned thread owns copies of all layers' router weights (bf16/f16)
   plus biases.
2. When layer L begins MoE compute, `post(layer, x)` hands the hidden state x
   (the router input, before routing) to the thread. Zero-drop overwrite:
   only the latest x matters.
3. Thread computes `cpu_router_topk(x, w[L+A], bias)` — 16-lane partial-sum
   dot products (they measured 1.6 ms/layer scalar, hence lane-split SIMD).
   For Mixtral: 8 experts × 6144 dim = 49K MACs — trivially fast even scalar,
   microseconds with AVX2.
4. Predicted experts not already warm are submitted to the prefetch source
   (for us: parallel positioned reads into free RAM-tier slots).
5. `observe(layer, actual_ids)` scores useful/wasted for telemetry and for
   the budget feedback loop.

Key details worth copying exactly:
- confidence per guess: upstream uses `(k - rank)/k * 0.5^distance`
- zero-drop latest-submission overwrite in the post channel
- prediction for L+1 only feeds the VRAM/swap tier; deeper guesses only feed
  the cheap disk-warming tier (upstream:3911 — deeper guesses are too often
  wrong to spend PCIe on; for us: deeper guesses are fine for disk reads
  because disk is the slowest tier anyway)

## tensorhive integration points

- `src/engine.rs` — the decode loop: after computing router input h for layer L
  (we already download h to CPU for routing — the exact bytes the lookahead
  needs are already host-side!), call `lookahead.post(L, &h)`.
- `src/tier.rs` — new `Lookahead` struct thread, mirroring WarmPool's pattern.
  Router weight copies: extracted once at load from `blk.N.ffn_gate_inp` tensors
  (they are F32/F16/BF16 small dense — verify dtype in gguf).
- Prefetch target: free RAM-tier slots / `ram_shared`. **Do not** prefetch into
  VRAM — admission stays demand-driven (upstream ForesightSwap does use a
  small VRAM tier for L+1 only — phase 2 refinement).
- Existing `ExpertTier::predict` Markov-chain machinery becomes the fallback
  when lookahead confidence is low; keep `note_prefetch_result` telemetry.

## Mixtral-specific considerations

- top-2 of 8 experts per layer: each layer needs BOTH correct. Prediction hit
  means "expert in top-k of prediction"; prefetch budget should cover the
  predicted top-2 plus optionally rank 3-4 at lower confidence.
- 109 MB per expert prefetch is expensive: wrong guesses cost 8.4 ms of disk
  bandwidth each. Hence the byte-budget scheduler (doc 02) is *mandatory*, not
  optional — prefetch only with budget slack.
- Measure per-layer recall: some layers route more predictably than others.
  Per-layer confidence gates (lighttransport uses per-layer affinity profiles
  for the same reason).

## Validation plan

1. Instrument-only first: run lookahead in shadow mode (no prefetch), log
   recall per layer per distance over 200+ tokens. Decide prefetch depth from
   measured recall, not from upstream's topology.
2. Then enable prefetch with strict budget; measure: tokens/s, ssd_bytes/token,
   useful/wasted ratio, RAM pressure.
3. A/B/A paired runs, median of 3. Success bar: +30% decode or better with
   useful/(useful+wasted) > 40%.
4. Kill criterion: if shadow recall at distance 1 is < 35% (worse than deepseek
   because Mixtral uniform routing), the feature stays off — document it.

## Effort estimate

1-2 days: thread + router extraction + shadow measurement half a day,
prefetch integration + budget half a day, validation half a day.
