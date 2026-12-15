# sglang Fork Study — Implementation Plan for tensorhive

Source data: `D:/infer_research/sglang_forks/` (forks_db.json: 11,237 records; compare_db.json: 507 resolved, 99 ahead; 40+ diffs). Analysis: 4 parallel agents (upstream deep-dive + 3 fork batches).

## What this study changes — the crown jewel

**Upstream sglang contains `layers/moe/paged_experts/` (5,180 lines + full design docs): a production disk-tiered expert paging system that IS tensorhive's exact problem.** Measured on hardware nearly identical to ours: DeepSeek-V4-Flash (137 GiB experts — 3× our working set) on a 16GB RTX 5070 Ti + 62GB RAM + PCIe 5.0 NVMe → **~14 tok/s decode**. Single GPU, batch=1, experts on disk. This is the reference implementation we no longer need to invent — only port and improve.

**And its one significant gap is our opportunity**: disk reads in their disk tier are demand-driven at routing time — they sit ON the critical path, softened only by a 2s-timeout-step-replay discipline. Their precopy prediction covers only host→GPU copies, not disk→host reads. Extending router-lookahead one tier deeper (doc 02) is the single biggest performance delta available anywhere in this research program.

## Documents

| # | Doc | Content | Phase |
|---|---|---|---|
| 01 | paged-experts-blueprint | Complete port spec: file format, tiers, waves, precopy, correctness invariants, startup validation | A |
| 02 | ssd-prefetch-lookahead | THE GAP: router-lookahead driving SSD reads into host rows ahead of demand | A — biggest win |
| 03 | speculation-deep-draft | SSSD tree drafts + live self-index; PHANTOM pinned-ring CPU drafting; depth inversion for disk-bound: 16-32 not 4-8 | B |
| 04 | cpu-expert-lane-verdict | htsglang dead-end arithmetic; native-quant-only rule; decision gate for CPU compute lane | C (careful) |
| 05 | placement-instrumentation | thireus hot/cold manifest; two-grain hit rates; honest floor math; measure-first protocol | A (before everything) |
| 06 | prefill-expert-major-waves | measured 7-16× H2D reduction, 55min→3.4s prefill fix | B |
| 07 | windows-porting-checklist | fork-documented Windows pitfalls incl. WSL2 pin cap | A |
| 08 | fastfile-kv-tier | fast_file backend patterns for NVMe KV/prompt cache | C |

## Measured numbers worth remembering

| Source | Measurement |
|---|---|
| upstream paged_experts | 137 GiB experts / 16GB VRAM / 62GB RAM → ~14 tok/s decode; Qwen3-30B load 33s cold, 22s warm |
| upstream precopy | copy at 32 blocks (~half SMs) costs only −1.6% compute bandwidth; 256 blocks slow layer 1.7-2× |
| htsglang | activation-grain hit 0.82 vs unique-grain hit 0.62 — fetch traffic ~40% larger than headline hits |
| htsglang | CPU dequant-per-event: 6.177ms/expert = 17× over budget; bf16 CPU GEMM = 400× cliff |
| htsglang expert-major prefill | 331-token chunk 9.37s→1.27s; 6601-token chunk 55min abort→3.38s |
| htsglang honest floor | 4.5× cache lifting hit 14%→50% still loses to 7.1× bandwidth deficit — bandwidth is the binding term |
| SSSD | up to 2.9× latency reduction; cold-start 1.1-1.23×, +1000 conversations 1.4-1.8×; EAGLE-3 goes BELOW 1.0× on repetitive long-context — retrieval wins there |
| thireus (RTX 5090!) | vector MoE 1.63→0.48ms via 8 rows/CTA; unpack is 62-77% of kernel time — memory-bound regime confirmed on same GPU |
| PHANTOM | ngram on GPU-driven impl REGRESSED (3.3-4.4 vs 12.4 baseline); CPU+pinned-ring implementation positive — draft placement matters |
| DMTP | acceptance ~4.2/7 with TRAINED parallel drafter — calibrate expectations for ngram (lower) |

## Convergence across all five studies

Every ecosystem independently converged on the same architecture: hot VRAM slots + pinned RAM rows + NVMe backing, LRU variants with protection, router-lookahead prediction, weightless speculation with adaptive depth, CPU expert compute ONLY in native-quant form. tensorhive's design space is no longer uncertain — what remains is execution and measurement.
