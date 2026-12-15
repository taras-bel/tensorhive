# 03 — Adaptive verify-depth controller

## Why this document exists

Every measurement across all four studies agrees: fixed speculation depth is wrong. 5060ti measured depth-7 beating depth-5 by +20.5% on repetitive content but LOSING −3.8% on mixed content. mlxlm/meow optimizes E[tokens]/cost in closed form. Upstream vLLM now ships a complete implementation: per-position survival probabilities + profiled cost tables + argmax budget selection. This document ports that controller to tensorhive's batch=1 disk-bound regime.

## Upstream adaptive verification anatomy (adaptive_verification.py)

**Budget selection** (`get_num_tokens`): survival probability per draft position = cumprod of per-position confidence. Estimated accepted for budget B = 1 + cumsum(survivals). Cost = draft_cost + verify_cost(B) from **profiled cost tables**. Choose `B = argmax(accepted(B)/cost(B))`.

**Cost tables** (`build_cost_tables_from_curves`): profile (rows→ms) curves once at warmup; step-function under cudagraph sizes, linear interpolation above. For tensorhive: measure verify-time vs K (rows) once — note this table is hardware+workload dependent and should be re-profiled if the expert-residency regime shifts (a verify of K rows hitting resident experts is much cheaper than one hitting SSD).

**tensorhive-specific cost model refinement**: in a disk-bound engine, verify_cost(K) is NOT monotonic in the usual way — it depends on the UNION of experts touched by K rows (ornith's formula: E·(1−(1−topk/E)^k) distinct experts). The cost table should be measured empirically per K with realistic routing, not extrapolated linearly. Measured quantities needed: verify_time(K) for K=1..8 on representative content, split by expert-hit/miss composition.

## Upstream acceptance estimator (acceptance_estimator.py) — online logistic regression

- **Feature**: log-odds of the top draft prob: `logit(q_max) = −log(Σ_{z≠argmax} e^{z−max})` over temperature-scaled draft logits. Clamped ±40.
- **Model**: `p_accept(k) = sigmoid(ω·feature + β_k)` — one shared slope, per-position intercepts.
- **Cold start**: ω=0.5, β=−0.2 fitted across DeepSeek-V4-Flash, MiMo-V2.5-Pro, Kimi-K2.5 and others — transfers across model families.
- **Online fitting**: labels accepted→1 / first-rejected→0; accumulates XᵀWX statistics; every 100 steps solves arrowhead Newton-IRLS in closed form with damping (n/(n+50)) and ridge 1e-3.

**But**: ngram/suffix drafting has no logits! Use the suffix speculator's statistics instead: acceptance buckets by (source, match-length bucket, position) — Laplace-smoothed, halved every 1024 steps. Confidence class of the current proposal (match length, source) → per-position survival estimate → same argmax controller. If a learned drafter is ever added, the logistic estimator applies directly (~50 lines of Rust).

## mlxlm convergence

- meow: closed-form E[tokens]/cost optimization with probe rounds — same objective.
- avlp12 rollback-by-carry: rejected tokens carry into next verify; naive replay = 0.4× plain decode.
- Kernel-window constraint: keep verify rows ≤ 8 (weight-reuse GEMM window, measured by two forks: weight traffic falls 92→30-58 GB/s outside it).

## Design for tensorhive

```
Every step:
  1. proposer emits draft tokens + confidence class (match-length bucket, source)
  2. per-position survival estimate from stats buckets:
       p(i) = smoothed acceptance rate for (class, position i)
       survival(i) = Π_{j≤i} p(j)
  3. candidate depths K ∈ {0,1,2,3,4,6,8}:
       expected_accepted(K) = 1 + Σ_{i≤K} survival(i)
       cost(K) = verify_cost_table[K]  (profiled, expert-composition-aware)
       choose K* = argmax expected_accepted/cost, tiebreak toward smaller K
  4. bounds: K* ≤ 8 (kernel window); K* = 0 disables speculation adaptively
  5. post-verify: update stats buckets with observed accept/reject per position
```

Probe rounds (meow): occasionally use K=8 regardless to keep statistics fresh for rarely-chosen depths — prevents the controller from collapsing to a self-confirming shallow optimum.

## Calibration measurements to run first

1. verify_cost(K) table on our machine for K=1..8: rows×ms in decode regime, with SSD-miss composition typical of real routing.
2. Acceptance-rate priors by workload class before any controller: greedy ngram drafting on logged agentic sessions — measure survival curves offline. This is free (pure replay of existing token traces) and tells us whether speculation pays AT ALL on our actual workloads before building verify infrastructure.
3. expert-union cost: measure how distinct-expert count grows with K on real verify batches — validates or refutes the dedup assumption.

## Validation

- Regression guard: controller must never do worse than K=0 (plain decode) on any workload class — measured per class, not in aggregate.
- Target: within 10% of oracle-depth performance (post-hoc best fixed K per workload).
