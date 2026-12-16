# 05 — Speculation: the reckoning

This ecosystem contains the richest speculation evidence anywhere: three drafter families in production (MTP, DFlash/DFlash2, DSpark), n-gram copy drafting, adaptive controllers of several designs — and brutally honest measurements of what failed. Combined with mlc/trtllm/kt evidence, the design space is now closed.

## 1. The corpus acceptance trap — the measurement warning of the year

ninfer-3090 TODO.md (RTX 3090, measured): DFlash2 **K=7: 249.3 tok/s on synthetic corpus but 172.3 real**; **K=15: 326.2 corpus / 156.3 real** — deeper looks better on the corpus and *worse* on real generation. Acceptance differs corpus-vs-real enough to invert the ranking. **Rule: never tune or gate speculation depth on synthetic corpora; use real-generation replay.** Also their correction history: a "thinking mode left on" configuration error inflated acceptance for weeks — verify sampling-mode flags in every measurement.

## 2. Verify-round economics — measured again, same answer

ninfer-3090: "a verify round of 16 columns ≈ one weight sweep (~21 ms vs 22 ms single token) — extra columns are nearly free; acceptance is the only thing that converts them into tokens". Same as mlc/Xavier's bandwidth-floor finding (rows 2–4 nearly free after the first). For disk-bound MoE, the analog: verify cost is dominated by *which distinct experts the union of draft rows touches*, not by row count — the cost model must be expert-union-aware.

**Upstream ninfer has exactly this feature**: `SpeculativeCostModel` scores `Σ L_i(v_i)/cost_ns` with features covering attention-by-context, **nonlinear saturation in unique MoE expert count**, MTP steps, DFlash block work (`speculative-decoding.md:49–60`). The independent invention of our `cost(k) = distinct_experts_touched(k)/accepted(k)` formula — validation that this is the right objective.

## 3. Adaptive depth: three negative measurements, one positive — resolved

| Who | What | Result |
|---|---|---|
| ninfer-3090 `--adaptive-draft-tokens` | second graph family K=3 beside K=7, decayed acceptance estimate + expected-tokens/cost model + hysteresis | **misses the 1.05× gate: +2.94% best, −0.50% worst — shipped off** |
| mlc/Xavier | per-round acceptance doesn't predict next round | fixed depth per workload |
| lmdeploy/oliveagle | DFlash integration | net negative, reverted |
| **capy-flash `--spec auto`** | **NOT depth adaptation: drafter choice + on/off** | **+24% prose greedy, net 205→255 tok/s, shipped on** |

The resolution: **adaptive *depth* is dead; adaptive *drafter choice and on/off* is alive.** capy-flash's mechanism (Inkling 2): fixed K=3 always; choose *which* drafter (DSpark vs DFlash2) and *whether* to draft at all, using (a) a far-copy prior (4-gram hash map: if ≥10% of last 16 tokens copy from >2048 positions back, prefer the full-context drafter), (b) per-drafter EMA acceptance ÷ **measured wall-clock round cost** (7 context knots, rescaled online), hysteresis + exploration probes every 64th round, (c) off-switch: if best rate < (1−0.09)/ordinary-step cost, run plain steps — with every 16th plain step running one probe round to refresh stats. Negative results documented honestly: −4 to +12% vs best fixed drafter on long documents; sampled long free writing still faster undrafted.

**For tensorhive**: fixed depth per workload class + coarse on/off gate (the mlc/trtllm plan) is confirmed. The one addition: cost must use *measured* round times per context size, not models — and for us, per expert-union size.

## 4. N-gram copy drafting — the weightless win, quantified in production

ninfer-3090 (`--ngram-draft-tokens 15`): n-gram copies verified in 16-column rounds beside DFlash2 — **+42% decode on agent replay, +76% on file-return turns**; copy-miss backoff fix took it from −3.7% to −0.1% on non-repetitive text (the cost when wrong is ~zero with proper backoff). capy-flash's far-copy prior independently exploits the same signal. **This is the strongest possible evidence for tensorhive's weightless-first speculation plan** — and agentic/coding workloads (our target use) are exactly where copy drafting wins biggest.

Also: MTP positional acceptance measured honestly per position: 0.782/0.617/0.457 (V100 Q8_0) — the third position barely pays; K=2–3 is the natural depth for MTP-style drafters.

## 5. Lattice trees (for the eventual multi-draft future)

infernix RESEARCH_NOTES: static fan-out draft trees measured and rejected (+14.6%/+23.8% ms/round cost at C=4/8; 26% of rounds end at proposal 1). Adopted: **per-round lattice trees** — tree rebuilt per round from the drafter's candidate lattice, best-first by reach-and-accept probability, ≤32 columns/≤8 paths, width picked per batch size/context by measured cost. Not for tensorhive v1 (single-sequence, disk-bound) but the design is filed.

## 6. The distribution-exactness requirements

- Greedy verify: accept matching-argmax prefix, correction at first mismatch, bonus token — **byte-identical output required and md5-verified** in their harnesses (they caught llama.cpp's MTP being non-identical to greedy and *say so in their perf docs* — that's the bar).
- Sampled: exact spec rule `min(1, p/q)` with residual resampling (`exact_accept(pd,qd,u) = pd >= qd || u·qd < pd`). Optional relaxed drafting `p(d)≥τ` changes output distribution — opt-in only, documented.
- ReplaySSM for hybrid recurrent layers: verify records only raw transition inputs, replays accepted prefix from committed checkpoint — must reproduce verify's finite-precision transitions bit-exactly. (Not needed for Mixtral — pure attention — but the two-phase-commit principle already lives in mlc-03.)

## 7. Final speculation design for tensorhive — updated

1. **v1: n-gram copy drafting only** (weightless; +42–76% evidence on exactly our workloads; zero training risk). Depth fixed at ~7–15 with measured backoff; cost per round = union-experts-touched bytes, gated by measured round times.
2. **v2: offline replay decides everything** — cost(k) curve with expert-union accounting on real traces; possible outcome remains "speculation dead for this workload", now with a precise way to measure it.
3. Two-phase commit of predictor/cache metadata during verify (mlc-03) — composes: cache frequency updates from speculative rows must commit only for accepted rows, or the cache policy poisons itself.
4. If a trained drafter ever appears for Mixtral: the acceptance×cost evidence says K≤3 MTP-style; but the lmdeploy/mlc negative evidence stands — not our investment to make.
