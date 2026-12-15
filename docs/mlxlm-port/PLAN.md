# mlx-lm Fork Research — Implementation Plan for tensorhive

Companion to `docs/strata-port/PLAN.md` and `docs/exl3-port/PLAN.md`. Source corpus:
all 1,302 forks of ml-explore/mlx-lm (compare-scanned 625 own-commit forks, 101 ahead,
38 cloned, 30+ diffs analyzed by 3 parallel agents) plus upstream mlx-lm master.

Research data: `D:/infer_research/mlxlm_forks/` (forks_db.json, compare_db.json, diffs/, repos/).

## Why Apple-Silicon research matters for a Windows/CUDA engine

mlx-lm is Python/MLX — **no code transfers**. But the Mac ecosystem is the world's largest
laboratory for exactly our problem shape: big MoE models on machines where weights don't
fit memory. M-series unified memory removes the PCIe dimension but keeps the fundamental
one: **SSD bandwidth is the floor, and the game is hiding it**. Three independent measured
results in this corpus are the closest existing analogs of tensorhive's situation:

| System | Result |
|---|---|
| SwiftLM `--stream-experts` (via phrz survey) | **0.58 → 5.9 tok/s** Qwen3.5-122B/64GB: queue-depth-24 concurrent NVMe prefetch + speculative next-token expert prefetch at **~70% hit** |
| FlashMoE (arXiv:2601.17063, via phrz) | recency+frequency eviction beats LRU: **+51% hit rate, 2.6× end-to-end** |
| mlx-moe | 46GB model on 32GB Macs at 6-23 tok/s; pinned "universal" experts — without pinning quality degrades after ~300 tokens |

And the key speculative-decoding measurement for MoE, independently confirming ornith's
verify-cost math (exl3-port 04):

| phrz EAGLE3 on MiniMax-M3 | block 2 = 32 tok/s, block 4 = 24, block 6 = **17** — wider drafts LOSE because verify pages a larger union of experts |

## What this corpus adds beyond strata-port/exl3-port

1. **Measured end-to-end proof** that expert streaming + prefetch works at our exact scale
   (strata gave mechanisms; mlx gives the integrated recipe and honest hit rates)
2. **Adaptive draft-depth controllers** — the missing control theory for speculation
   (exl3 04 said "cost-aware windows"; meow/ipsupport show exactly how: closed-form
   E[tokens]/cost optimization with probing)
3. **Rollback machinery consensus** — 5 forks independently converged on the same design
4. **SSD prompt-cache tier measured at scale** — shivam: cross-session prefill
   **4.5 → 2,418 tok/s** — plus the complete failure-mode list
5. **KV compression measured tables** — TurboQuant rotate+Lloyd-Max exact-greedy at K3/V4
6. **Small-batch kernel window discipline** — verify passes must stay in the weight-reuse
   window M≤8 or bandwidth collapses (30-58 GB/s vs 92 GB/s measured)

## Document map

| # | Doc | Value | Effort |
|---|---|---|---|
| 01 | Expert streaming recipes — the measured integrated playbook | HIGH | validates strata 01/02/03 |
| 02 | Adaptive speculation — controllers + rollback consensus | HIGH | extends exl3 04 |
| 03 | SSD prompt-cache tier — TTFT lever with failure modes | HIGH for agentic loads | med |
| 04 | KV compression measured tables (DEFERRED reference) | low now | — |
| 05 | Small-batch kernel window + warmup + measurement discipline | MED | low |

## Consolidated priority actions (merged with other two plans)

Immediate cheap wins this corpus adds:
1. **Prompt-lookup drafting** (krystophny `_find_suffix_draft`, ~15 lines, zero weights) —
   the zero-risk first step of speculation; conservative gate min_match=4 because
   mis-speculated wide verifies cost ~0.3 plain-steps/extra token on MoE (measured)
2. **Scan-resistant eviction**: bulk prompt reads must not evict the decode working set
   (ipsupport `keep=len(used) <= capacity`)
3. **Recency+frequency eviction** beats LRU +51% hit — two counters per expert (FlashMoE)
4. **Pin universal experts permanently** — mlx-moe's quality-degradation warning
5. **PERF-line observability**: one line per request with pref_tok/block_hit/acceptance_ema

Validation discipline additions:
- **Measure slot-bound vs byte-bound before any dedup work** (adurham's 1.6-2.1× negative)
- **Host-park crossovers are machine-specific** — implement runtime-switchable thresholds,
  measure both arms (joshua: 0% cost on one machine, 1.37-1.75× penalty on another)
- **decode_prime**: absorb pipeline warmup at end of prefill — first decode step was
  10-12× steady-state without it (adurham, measured)
