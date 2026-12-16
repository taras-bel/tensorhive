# 05 — The Speculation Traffic Verdict (final synthesis on depth economics)

## The tension — two measured findings in apparent conflict

**mlc/Xavier** (mlc-01): "verify rows are free when bandwidth-bound" — 4-row verify ≈ 1-row cost because weights are read regardless; decode was already at the floor.

**springrain** (kt PERF-REPORT): speculative decoding warning for high router-entropy CPU-offload MoE — **acceptance ~2.2 tokens/round vs expert-union inflation 1.8-2.5×** → bytes per accepted token goes UP, not down.

Both are correct. They measure different regimes, and tensorhive lives in the second one's neighborhood with better tools. The reconciliation is the most important analysis in this study.

## Reconciliation: the fanout arithmetic, now with real numbers

Dense models (Xavier): weight set constant → verify rows free. MoE with large E and offloaded experts (springrain, DeepSeek-class E=256): each extra verify row likely routes to DIFFERENT experts → union inflates toward E → traffic per accepted token explodes unless acceptance is very high.

Mixtral (ours): E=8, top-2. The fanout saturates fast: k=1 touches 2 of 8; k=4 touches at most ~6 of 8. Worst-case inflation is bounded at 4×, realistic inflation ~1.5-2.5×. The springrain warning applies with our smaller but non-trivial factor.

The decision quantity remains (mlc-01):

```
cost(k) = distinct_experts_touched(k) / accepted_tokens(k)
```

springrain's data point says: at acceptance ~2.2 with inflation 1.8-2.5×, cost is flat-to-worse. For tensorhive to WIN, we need either:
- higher acceptance per round (retrieval drafting on repetitive agentic workloads — jsboige/SSSD evidence suggests yes, workload-dependent), or
- lower inflation — and HERE tensorhive has a lever nobody in these studies had: **the draft proposer can be made traffic-aware**. A suffix-automaton draft proposes tokens; if we could bias toward drafts whose predicted routing overlaps the resident/union set, inflation drops. Even simpler: since our proposer is free, we can evaluate depth adaptively per round by predicted union — but Xavier measured per-round predictability is weak.

## What settles it: offline replay, now sharper

The measure-first replay (trtllm-02) must produce, per workload class, for k=1..8:
1. acceptance-length distribution
2. distinct-experts-union per verify window (routing replay)
3. cost(k) curve = union/accepted

Decision gates:
- If cost(3) < 0.7 × cost(1) on agentic traces → implement speculation, expect real win.
- If cost(3) ≈ cost(1) → implement only if prefill/pipeline overlaps benefit anyway; otherwise skip.
- If cost(3) > cost(1) → **speculation is dead for decode on this model, permanently documented**; spend the effort on the tier system instead.

Note the free parameters that can still rescue it: top-k reduction (vproxy measured top-6→4 = +10% decode with no quality loss on probes — for Mixtral top-2 is fixed, but UNION pruning — dropping lowest-weight deferred experts in verify — is a knob), and eviction protection of the union set during verify.

## Additional kt data point: deferred experts as lossy acceleration

springrain measured `--kt-max-deferred-experts-per-token` giving +61% decode — rejected as approximate (deferred experts' outputs are skipped/merged late). This is NOT speculation but adjacent: trading exactness for traffic. It tells us the market price of exactness on their rig: users accept ~approximation for 1.6×. tensorhive stays exact — but this data point calibrates how much headroom traffic reduction has.

## Integration points

- Offline replay harness: union measurement added to spec list (trtllm-01/mlc-01 already assume this).
- Verify window design: shared-weight-read GEMV rows (mlc-01, converged).
- Gate config: per-workload-class max depth table, populated by replay.

## Effort

Zero additional — the analysis folds into the measure-first replay spec. The verdict it produces gates program item 4 entirely.
