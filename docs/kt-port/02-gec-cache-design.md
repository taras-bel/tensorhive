# 02 — GEC Cache Semantics, Frequency Placement, and the Estimator Formula (springrain fork)

## Source

`springrain/ktransformers` diff — `kt-kernel/include/kt/gec/*.hpp` (~6,000 lines header-only + 1,400 lines of contract tests) and three design docs including `doc/PERF-REPORT-deepseek-v4-flash-kt-offload.md` — called out by the analysis agent as the single most valuable artifact in the big diffs. Hardware: ARM64 + 2× RTX PRO 6000 (SM120!), 1TB RAM, DeepSeek-V4-Flash.

## The estimator formula — our physical-bound sanity check, now industry-validated

Their universal decode-time model:

```
token_time ≈ (cpu_experts_per_layer × layers × bytes_per_expert) ÷ effective_bandwidth + GPU_segment
```

With kernel efficiency η ≈ 0.85 of STREAM bandwidth, format economics: MXFP4 0.625 B/param → 28-30 t/s vs FP8 ~20 vs BF16 ~12 — **bytes/param dominates; kernel differences ≤5%**. thymos2027 independently measured CPU experts at 91-96% of DRAM roofline — same conclusion: at the wall, only byte-count and placement matter.

**tensorhive application** (lmdeploy-03 harness requirement 1): our bound is `(distinct_experts_per_token × ~100MB) ÷ NVMe_effective_bw`. This formula is now triple-validated. It also gives the optimization target ordering: (a) reduce distinct experts per token (placement+dedup), (b) raise effective bandwidth (merged/aligned reads), (c) kernel work only after.

## Frequency placement — the cheap big win, measured

`--kt-expert-placement-strategy frequency --init-expert-location <logical_count.pt>`: offline router-frequency profiling → hot experts placed on GPU (for us: pinned in RAM tier). Result: CPU experts/layer 5.3 → ~1.5, predicted **+~80% decode** — called "the single biggest lever" in their report.

**tensorhive adaptation**: our RAM tier (~10GB of 45GB) should hold the globally-hottest experts selected by offline frequency profiling, not a dynamic-only cache. This is cheap (count once, pin permanently) and precedes all dynamic machinery. BUT see the tension below — placement for us must be per-layer uniform-capped, not global-greedy: a layer whose experts are all cold becomes the bottleneck stride.

## The static-vs-dynamic tension — honest documentation

Two forks contradict, both measured:
- springrain/GEC: dynamic LFU caching with probation and demand counting is the design center.
- thymos2027: online hot-expert residency hit-rate 28.8%→54.6% on frozen workloads, **but only 6-17% cross-task hit on real heterogeneous data** — "static placement/demand statistics beat dynamic caching unless workloads repeat".

Resolution for tensorhive: the answer is workload-dependent and measurable. Our telemetry replay (trtllm-02) must test: frequency-static-only vs LFU-dynamic vs heat/markov-dynamic on REAL session traces, including cross-session reuse. Expectation for agentic coding loops (repetitive file contexts): dynamic helps. For diverse chat: static wins. The tier system must support both policies behind a flag; default decided by measurement. Also note mlxlm-01's independent evidence: SwiftLM momentum hit ~70% within generation — within-session dynamics are real even if cross-task reuse is weak. The correct synthesis is probably: static frequency placement for the RAM-resident floor + small dynamic window for within-session momentum.

## GEC cache semantics — the admission/eviction ruleset worth copying

Verified design rules from their docs/implementation:

1. **Global LFU counting router-token demand ONLY** — cache hits and prefetches NEVER inflate frequency. Only authentic routing decisions count. (Pollution guard, same family as mlc-03 verify-commit discipline.)
2. **Probation protection** — fresh admissions are protected from immediate eviction for a grace window; prevents thrash when a scan touches many cold experts once.
3. **Lifecycle state machine** — Absent→Scheduled→Loading→Ready→Evicting, with inflight dedup: a second request for an in-flight expert joins rather than re-issues (the `inflight_registry`). TP-atomic READY for multi-rank (N/A for us).
4. **Miss → CPU fallback, never demand-H2D on the critical path** — the GEC motto. For tensorhive: miss → compute-from-direct-read or defer, never stall the pipeline waiting for a slot-copy hierarchy.
5. **Per-round transfer budgets** (`h2d_round_budget`) — admission bounded per round so prefetch can't flood bandwidth; converges with strata-02 byte-budget scheduler (independent confirmation).
6. **Look-ahead staging ring** — "a round whose layer L starts submits layer L+K's misses as a look-ahead pass … retires at the next round boundary" with ring-buffer generation protection. THE prefetch architecture, fully designed.
7. **Background transfer pause during decode-critical windows**; P99 TPOT delta as the acceptance metric for background traffic.
8. WDDM-specific note (the only one in all forks!): **a freed pinned page can alias an in-flight copy** — they keep `in_flight` rows out of the eviction gate. Windows-relevant correctness rule, free of charge.

## Contract-test discipline

1,400+ lines of contract tests for cache semantics — lifecycle transitions, probation, inflight dedup, generation protection. tensorhive: the tier system gets property tests of the same shape (state machine legality, no double-fetch, no use-after-evict) from the start.

## Integration points

- Frequency profiler: extends trtllm-02 telemetry — one extra aggregation mode.
- Static placement manifest: a build-time/config artifact listing per-layer RAM-pinned experts, loaded at startup.
- GEC rules feed the MESH eviction/admission implementation (kt-01).
- Budget enforcement merges into strata-02 scheduler.

## Validation plan

1. Replay analysis: static-frequency coverage curves on traces — how much traffic do the top-X% hottest experts capture per layer?
2. Policy comparison in simulator: static vs LFU vs heat-EMA vs combined.
3. Online A/B once tier exists.

## Effort

Frequency profiler + static manifest: 1 day including analysis. GEC semantics: part of MESH implementation.
