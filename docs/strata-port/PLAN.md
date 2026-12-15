# Strata-ecosystem port plan for tensorhive

Source research: 7,123 forks of Niko1221/Strata triaged, 56 cloned
(`D:/infer_research/strata_forks/repos/`), 25+ deep-analyzed.
Full report: `D:/infer_research/STRATA_FORK_REPORT.md`.
Machine calibration: `AGENTS.md` in repo root.

## Current tensorhive state (baseline for all measurements)

- Mixtral-8x22B Q2_K, 52.1 GB, 56 layers, 8 experts/top-2, expert = 109 MB
- prefill 8.2 tok/s (tiled VNNI GEMM, batch by default)
- decode 0.75-0.85 tok/s, disk-bound: load:compute = 96.6s:10.3s per 80 tokens
- tiers: VRAM freq-admitted cache 15.4 GB (~35-40% hit) / RAM copies w/ pressure
  eviction / NVMe parallel positioned reads (13.1 GB/s peak, 5.4-6.7 in prod)
- routing near-uniform: hit-rate ceiling is capacity, not policy
- measured zero-copy PCIe pinned read bandwidth: **48 GB/s** (zc.cu bench)

## Priority table

| # | Feature | Source fork | Expected | Effort | Doc |
|---|---|---|---|---|---|
| 1 | Router lookahead predictive prefetch | deepseek + upstream | decode 1.5-2.5x | 1-2 days | 01 |
| 2 | I/O scheduler: byte budget + deadlines + merge | upstream + cascade | decode +20-40% | 1 day | 02 |
| 3 | Batched contiguous reads | cascade | reads 2-3x faster | hours | 02 |
| 4 | Exchange rotation (no-memcpy tier swap) | exl3/dacan | +8% decode | hours | 03 |
| 5 | PCIe zero-copy expert compute | upstream/dgxspark | up to 3.7x disk-path | 2-3 days | 04 |
| 6 | ssd_bytes instrumentation + idle refill | strataq | visibility + correctness | hours | 05 |
| 7 | Copy-back cost rule | strataq | avoid wasted copies | hours | 05 |
| 8 | Adaptive RAM tier (settle+LRU,leases) | deepseek/lighttransport | hit-rate RAM tier | 1 day | 05 |
| 9 | Core/tail elastic cache split | turing22g | protect hot experts | hours | 05 |
| 10 | Route-resident bias (opt-in, lossy) | lighttransport/v100 | hit 35→60%+ | 1 day | 06 |
| 11 | Host-lane hygiene (TSC clock, misc) | strataq | 1-3% free | hours | 07 |
| 12 | KV+MTP snapshot persistence | turing22g/mnemosyne | TTFT −73-90% | 1-2 days | 08 |
| 13 | MXFP4/VNNI kernel LUT tricks | mxfp4rdna | prefill kernels | 1-2 days | 09 |
| 14 | MTP speculative controller | mtp/upstream | decode 2-3x (needs Flash-Next) | large | 10 |
| 15 | CPU pre-combine of miss experts | inkling | PCIe traffic −8x on CPU path | 1 day | 07 |

## Sequencing rationale

Phase 1 (this week): 6+3+4 — instrumentation first (you cannot optimize what
you cannot see), then the two cheapest measured wins.
Phase 2: 1+2 — the lookahead + scheduler pair; they are one system.
Phase 3: 5+8+9 — RAM tier rebuild around leases/settle/copy-back.
Phase 4: 10 — opt-in quality lever, needs KL measurement harness.
Phase 5: 12/13/15 as bandwidth permits. Phase 6: 14 — separate project.

## Validation discipline (from pancake/pancake LEADS.md methodology)

- paired A/B/A runs, median of 3+, same prompt set, greedy where possible
- every opt-in feature defaults OFF unless bitwise-identical
- dead ends get documented in the feature doc, not just forgotten
- measure disk bytes/token before and after (strataq lesson: the bottleneck
  is not always where you think — their decode was CPU-bound with disk at 0)
