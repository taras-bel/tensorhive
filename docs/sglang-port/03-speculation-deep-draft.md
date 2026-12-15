# 03 — Speculation: deep weightless drafts for a disk-bound engine

## Why this document exists

The sglang fork study produced the strongest speculation evidence of all five ecosystems AND a regime inversion argument specific to disk-bound MoE: because verification reads each expert once regardless of draft depth (rows dedupe), the marginal cost of deeper drafts is far lower for us than for compute-bound engines. The optimal depth may be 16-32, not the 2-8 that compute-bound engines converged on. This document consolidates the sglang evidence with prior studies into the final speculation design.

## The evidence base

**SSSD (huawei-csl, ACL 2026 paper, measured)**:
- Model-free retrieval drafting over an n-gram datastore; proposals are **token TREES** (branching top-k continuations), not chains — verified in one pass with tree attention masks
- **Live datastore**: every accepted token streams back into the index — the speculator learns the session's own output distribution in real time. Self-repetition (code, chat templates, tool output) is the highest-value corpus for single-user agentic workloads
- Measured: up to 2.9× latency reduction; cold-start 1.1-1.23×; after 1000 conversations 1.4× EN, 1.6-1.8× lower-resource languages; PG-19 long-context summarization: EAGLE-3 **0.80× — SLOWER than baseline** while SSSD 1.23-1.26× — trained drafters REGRESS on repetitive workloads, retrieval wins exactly there
- **Hardware-ratio adaptive depth**: benchmark device at startup (GEMM GFLOPs ÷ copy GB/s = ridge ratio) → depth = ratio // batch_size, snapped to [2,3,4,5,6,8,10,12,16,20,24,32]; bs=1 cap 32

**PHANTOM (1bit-turbo, measured on consumer GPU)**:
- N-gram drafts generated entirely on CPU threads (GIL-released C++), written into a **pinned-memory ring zero-copy visible to GPU** — draft costs zero GPU time
- Bloom negative filter caches rejected bigram transitions — failed drafts don't repeat
- Hill-climbing adaptive γ: add draft depth only when ≥2% throughput improvement measured over 100-round trials
- Critical negative: GPU-driven NGRAM implementation REGRESSED (3.3-4.4 vs 12.4 baseline) — draft placement matters; CPU+pinned-ring is the correct architecture
- Measured DMA baselines on PCIe 4.0 x16: pinned ~14 GB/s, pageable ~8 GB/s

**lossy-specdec**: chunk perplexity of draft tokens under target logits `exp(−mean log p_target(draft))` — computed nearly free during verify. Dual use: lossy-accept threshold AND a cleaner confidence signal for adaptive depth than accept-length EMA. Methodology: calibrate mode logs scores to JSONL, sweep thresholds, pick by quality budget.

**tails-mpt FLy verify**: relaxed acceptance — accept draft iff `p_target(draft)/p_target(argmax) ≥ threshold` (0.7-0.9). ~20 lines in the accept check. Lossy but bounded; measured quality gate ±3% in the paper.

**DMTP calibration warning**: acceptance ~4.2 of 7 proposals with a TRAINED parallel drafter + native MTP head. Weightless ngram drafting will be lower — expect 1.5-3 on mixed content, 4-8+ on repetitive/agentic content. Plan economics accordingly.

**Upstream sglang ngram infrastructure** (production, portable): trie with incremental MatchState advance (extend cached anchors by new tokens — no O(depth²) rewalk); suffix automaton for external corpus (JSONL docs, INT32_MIN separators, occ_count frequency propagation); BFS-recency and frequency-proportional draft tree construction; corpus budget split across multiple SAMs; EMA depth controller with hysteresis.

## The disk-bound depth inversion argument

Compute-bound verify cost ≈ linear in rows (GPU FLOPs). tensorhive verify cost decomposition per layer:
- expert reads: **constant in K** (union dedup — the dominant term, ~90% of step time)
- attention/router/lm_head compute: grows with K but small absolute cost
- expert GEMM compute: grows with K but overlapped and small (10% of step)

So marginal cost per additional draft token is SMALL — dominated by the fanout of the expert union (ornith: E·(1−(1−topk/E)^k) distinct experts for k rows — for Mixtral E=8, topk=2: k=4 → 6.5 experts vs k=1 → 2; NOTE: Mixtral's small E=8 makes fanout saturation fast — by k=8 nearly all 8 experts are touched. This CAPS the dedup benefit: deep drafts eventually read all experts per layer, ~4× the bytes of top-2).

**Resolution of the depth question for Mixtral specifically**: E=8 is small. k rows touch min(8, ~2k) experts. k=2 → 3.4 experts expected; k=4 → 5.9; k=8 → 7.8. So verify cost in expert bytes grows ~1.7× from k=1 to k=2, ~3× to k=4, ~3.9× to k=8 — while accepted tokens grow linearly if acceptance holds. **Break-even: depth k pays if mean accepted length > cost_ratio(k)**. With momentum acceptance ~60-70% on agentic content: k=4 costs ~3× but yields ~2.5-3 tokens — roughly break-even; k=2 costs ~1.7× yields ~1.6-1.9 — marginal. Hmm — Mixtral's small expert count makes speculation LESS attractive than in large-E models. The decision MUST be measurement-driven per workload class. The adaptive controller is not optional — it IS the feature.

Countervailing factor: verify rows READ THE SAME BYTES — if k=4 touches 6 experts those reads happen once and serve 4 rows. The alternative without speculation: 2.5-3 sequential decode steps each reading ~2-4 experts = 5-12 expert-reads worth of traffic. Speculation at k=4: ~6 expert reads once. Net traffic win even at moderate acceptance. The real comparison is amortized: traffic per EMITTED token.

## Final design for tensorhive

```
Drafter: pure-Rust suffix automaton + trie hybrid (port upstream design)
  - self-history trie with incremental match advance
  - session-live insertion of accepted tokens
  - external corpus (optional, phase 2): past session logs — agentic workloads repeat massively across sessions
  - negative filter: bloom of rejected (context-suffix, draft) pairs
  - output: token TREE (branching top-2-3 continuations by frequency), not just a chain

Controller: adaptive depth per step
  - confidence feature: match-length bucket + frequency stats (upstream buckets)
  - cost model: measured verify_cost(k) including expert-union growth for Mixtral's E=8 fanout
  - objective: argmax_k expected_accepted(k) / cost(k) — traffic-per-emitted-token, not tokens-per-step!
  - probe rounds occasionally at large k (statistics freshness)

Verify: tree verification with standard causal masks; greedy exact-match initially
  - rollback-by-carry (mlxlm): rejected tokens carry into next verify, never naive replay
  - verify rows ≤ 8 kernel window (mlxlm weight-reuse constraint)
  - expert loading keyed by (layer, expert) across the whole verify batch — dedup is the point
```

## Validation protocol (measure-first, cheap)

1. **Offline replay before building anything**: instrument engine for token traces (exists); implement ngram proposer as a pure replay script; measure survival curves per workload class: agentic coding, JSON/tool output, prose. Cost: hours. Decides whether to build at all.
2. Verify-parity harness (exl3-port 04) — non-negotiable prerequisite.
3. Acceptance instrumentation per (source, matchlen, position) from day one.
4. A/B end-to-end per workload class; regression guard: never worse than K=0.

## Explicit dead ends (all five studies)

- Draft MODEL that reads weights (thrash) — unless tiny and fully resident
- GPU-driven ngram drafting (PHANTOM measured regression) — CPU + pinned ring
- Naive replay rollback (0.4×) — carry instead
- Fixed depth (losses on mixed content) — adaptive always
- Trained drafters on repetitive workloads (EAGLE-3 0.80×!) — retrieval wins there
- Tree width explosion — cap total draft tokens at 32 (SSSD bs=1 cap), prune by frequency
