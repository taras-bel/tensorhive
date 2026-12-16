# 01 — Verification Economics at the Bandwidth Floor (the speculation depth question, measured)

## Source

cortexist/mlc-llm Xavier fork — measured on Jetson AGX Xavier 32GB (memory-bandwidth-bound edge device), documented in `deploy/xavier/README.md` and `docs/deploy/xavier_*.md` within the diff.

## The key measurement and its logic

Their finding, verbatim logic: "A one-row step reads the Q4 weights at memory bandwidth (about 40 ms), so short-context decode was already near its floor." Verify rows 1-4 with their grouped Q4 kernel cost 65/69/68/67 ms vs ungrouped 70/85/79/91 — i.e. **once row 1 has paid for the weight read, rows 2-4 are nearly free arithmetic**. 4-row verify ≈ 1-row cost (87 vs 83 ms).

This is the dense-model version of tensorhive's disk-bound truth: our decode reads ~45GB of expert weights per token regardless; the question is whether verifying k tokens instead of 1 costs extra *traffic*.

## The MoE fanout correction — where dense logic breaks

For dense models the weight set per step is constant: deeper verify is free. For MoE the weight set DEPENDS on the verify rows: k rows can touch up to `E·(1−(1−topk/E)^k)` distinct experts (sglang-03). For Mixtral (E=8, top-2): k=4 touches ~6 of 8 experts vs 2 for k=1. **But** — and this is the synthesis both studies point to — the correct cost function is not rows but *expert traffic per emitted token*:

```
cost_per_token(k) = distinct_experts_touched(k) / accepted_tokens(k)
```

- If drafts are random garbage (acceptance→0): cost explodes — experts fetched for nothing.
- If acceptance is high: cost per emitted token DROPS below the k=1 baseline because the shared experts amortize.
- Crossover depends on measured acceptance and measured expert-overlap of the verify window — both obtainable ONLY from offline replay on real traces (trtllm-02 telemetry first).

Xavier's measured acceptance anchors: DFlash first-draft 60.94%; MTP head 68% at 3 proposals; Gemma MTP 59.9%/46% for 1/2 drafts. Retrieval drafting on repetitive agentic workloads (vllm/jsboige, sglang/SSSD) hits similar or higher. At these rates with Mixtral's tiny E=8, expect net win at k=3-5 — to be confirmed by replay.

## The fixed-vs-adaptive depth tension — honest documentation

Xavier measured: "how many proposals a round accepts does not predict the next round (after a fully accepted round of three, 4 of 14 prose rounds were fully accepted again; after any other, 11 of 39), so the number of proposals is fixed."

This contradicts four other studies prescribing adaptive depth (vllm-03 survival-probability controller, sglang-03 ridge-point, mlxlm-02 closed-form controllers, MAX adaptive-widths). Resolution:

- Xavier's measurement concerns **per-round acceptance autocorrelation within one session** — they found it weak, so they fixed depth.
- The other studies' adaptivity addresses **across-workload and within-session-phase variation** (repetitive vs creative phases) — a different signal at a longer timescale.
- Synthesis for tensorhive: use a fixed *maximum* depth tuned offline per workload class, and the trtllm-01 SpeculationGate as a coarse on/off circuit breaker (long-timescale adaptivity). Do NOT build per-round fine-grained depth prediction — Xavier measured it doesn't pay. This simplifies the controller considerably.

## Draft-cost bounds depth, not verify cost

Their other conclusion: since verify rows are free, the cost of drafting dominates. For weightless retrieval drafting (our only option) draft cost is ~zero CPU work — meaning **the depth constraint for tensorhive is neither verify nor draft cost, but expert fanout traffic**. The depth controller is therefore a traffic controller: cap k where marginal expert traffic per emitted token turns positive, measured online via the telemetry counters.

## Integration points

- Offline replay harness (trtllm-01 validation) must measure: acceptance-length distribution AND distinct-experts-touched per verify depth, jointly.
- The verify kernel design: shared-weight-read rows — Xavier's `mat_q4_grouped` loads weights once for 1-4 rows; our Q2_K verify GEMV must do the same (this aligns with exl3-01 paired-row kernels and thireus 8-rows/CTA — fourth independent convergence on multi-row-shared-weight GEMV).
- Gate policy: trtllm-01 + fixed max depth per workload class.

## Validation plan

1. Offline: replay traces, compute cost_per_token(k) curves for k=1..8 with momentum/suffix oracle. Decision gate: curve minimum must beat k=1 baseline by ≥1.3× to justify implementation.
2. Verify-parity harness before any integration (exl3-04) — Xavier also confirms: non-bit-exact kernels need near-tie logit analysis and output-hash divergence tracking.
3. A/B online with gate forced-off baseline.

## Effort

Analysis is part of measure-first phase. Implementation part of speculation program item. No standalone work.
