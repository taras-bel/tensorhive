# 02 — Expert-Selection Telemetry (measure-first instrumentation)

## Source

`tensorrt_llm/_torch/moe/expert_statistic.py` (verified verbatim in upstream clone).

Design:
- Env-gated: `EXPERT_STATISTIC_ITER_RANGE=start-stop` — zero cost when unset (the whole object is never constructed).
- Singleton `ExpertStatistic` with `set_iter(iter_id)` / `set_layer(layer_id)` called from the model forward loop.
- At each MoE routing decision, when recording: `scatter_add` of expert-selection counts into int64 `[num_experts]` histograms, per (iteration, layer).
- Dumps safetensors + JSON metadata at end of range.

## Why port this exactly

This is the "measure first" protocol item shared by all five studies (sglang-port/05, vllm-port/08). TRT-LLM's version is the minimal correct design: env-gated, per-layer, per-iteration, histogram not raw dumps (compact), no sampling noise. tensorhive currently has MOE_PROF decomposition but not per-layer expert-ID traces — which sglang/htsglang proved essential (their activation-grain 0.82 vs unique-grain 0.62 discovery was only possible with this data).

## tensorhive implementation

```
Rust side (src/moe/trace.rs):
  - env TENSORHIVE_EXPERT_TRACE=iter_start-iter_stop (or CLI flag)
  - per decode step, per layer: record the top-2 expert IDs selected by the router
    (for Mixtral: 8 experts/layer, 56 layers -> 112 small ints per step; trivial)
  - ALSO record: whether each selected expert was a RAM-tier hit, VRAM hit, or disk read
    (extends TRT-LLM design with what WE need — tier outcome per selection)
  - flush JSONL per step: {step, layer, experts: [e0, e1], tier: [ram|vram|disk, ...], read_ms}

Offline analysis (python or rust bin):
  1. per-layer/per-expert frequency histograms (uniformity check: confirm 445/448 distinct keys)
  2. activation-grain vs unique-expert-grain hit rates (htsglang two-grain protocol)
  3. tier-size simulation: replay trace against LRU/LFU/recency+freq policies at
     RAM tier sizes 8/10/16/24/32GB -> hit-rate curves BEFORE building anything
  4. momentum measurement: P(expert i at layer L active at step t+1 | active at t)
     -> validates the mlxlm SwiftLM ~70% momentum claim on OUR model/workload
  5. lookahead validation: correlation between router output at layer L and
     selections at layer L+1..L+k -> validates sglang-port/02 SSD prefetch oracle
```

## Integration points

- Router output already computed on CPU in tensorhive (the input hidden state is there) — the recording point exists, cost is one array write.
- Tier outcome: the cache admission path already knows hit/miss; thread it into the trace record.
- No GPU involvement — pure host-side logging, zero risk to the hot path when disabled.

## Validation plan

The artifact IS the validation: traces from 3 representative workloads (long chat session, agentic coding loop, repetitive/copy-heavy generation). Analysis answers, in order:
1. Is momentum high enough for a momentum oracle? (cheap)
2. Is router-lookahead correlation high enough for the SSD prefetch oracle? (the big one)
3. Which eviction policy wins at our actual tier size?

## Effort

Recorder: 2-3 hours. Analysis notebook/script: half day. This unblocks the ordering of every other work item in all port docs.

## Dead ends avoided by doing this first

- Building eviction policy tuning without trace replay (guessing).
- Building the SSD prefetch oracle on faith — sglang's gap is only worth closing if OUR router lookahead actually correlates; Mixtral's near-uniform routing (38.7% statistical prediction) is a warning sign that must be measured per-layer, not assumed.
