# ktransformers Fork Study — Implementation Plan for tensorhive

Source data: `D:/infer_research/kt_forks/` (forks_db: 1,600 records; compare scan: 118 resolved, 18 ahead; 17 diffs; 3 parallel analysis agents — upstream deep-dive + 2 fork batches).

## Why this is the most important study of the program

ktransformers is THE existing engine for giant-MoE-on-consumer-hardware: experts in RAM computed on CPU, attention on GPU. Its fork ecosystem contains what no other ecosystem had: **two independent, measured, production-quality implementations of exactly tensorhive's architecture** — experts-on-SSD streaming engines — plus a shelf of measured consumer-hardware optimization journals. Nothing here is datacenter-speculative; it is all measured on Xeon/EPYC + single consumer GPU rigs like ours.

## The crown jewels

1. **raqiu MESH** (`kt-kernel/operators/mesh/`, ~3,900 lines): complete disk-streaming expert residency — io_uring+O_DIRECT into a fixed NUMA-local slot pool, deferred-expert split as the miss-tolerance mechanism, EMA+Markov eviction scoring, temporal double-buffer prefill. Measured on 397B BF16 weights-on-SSD: **20.56 tok/s vs 14.20 stock (+45%), RAM 391 vs 750 GiB, disk reads 200 MB/s vs 4,250**; 35B: **77.3 vs 37.6 (+105%)**.
2. **springrain GEC** (`kt-kernel/include/kt/gec/*.hpp`, ~6,000 lines header-only + design docs + contract tests): Global Expert Cache control plane — LFU demand counting, probation protection, inflight dedup, layer-ahead prefetch ring, per-round transfer budgets, miss→CPU-fallback-never-block semantics. Plus their PERF-REPORT: frequency placement predicted **+80%**, deferred experts measured **+61%**, and the universal disk-bound estimator formula.

## Documents

| # | Doc | Content | Phase |
|---|---|---|---|
| 01 | mesh-blueprint | raqiu's disk-streaming architecture — the reference implementation of tensorhive's exact problem, with Windows port mapping | A — core architecture |
| 02 | gec-cache-design | GEC cache semantics + frequency placement + the estimator formula + honest static-vs-dynamic caching tension | A |
| 03 | cpu-expert-pipeline | chenmz00 per-expert W13→W2 DAG, upstream deferred-experts, kernel efficiency ceiling analysis, next-expert prefetch | B |
| 04 | sync-completion-doorbell | cfao completion-words/cuStreamWaitValue32, upstream cudaLaunchHostFunc mechanics, protected_k landmine | B (with pager) |
| 05 | speculation-traffic-verdict | springrain's measured union-dilution warning vs mlc bandwidth-floor argument — the final synthesis on speculation depth | B (before speculation) |
| 06 | converted-weight-cache | vproxy fingerprinted cache + agenchev pre-dequant pool + residency probes + the zram deadlock warning | C |

## How this study REORDERS the program

For the first time in nine studies, the priority order shifts:

1. **Measure first** — unchanged, but now includes router-frequency collection for offline placement (kt forks unanimously conclude measurement must precede placement).
2. **Offline frequency placement** (NEW, promoted): count router activations once on representative workloads, pin hottest experts into the RAM tier statically. springrain predicts +80% from this alone; thymos2027 warns dynamic caching only hits 6-17% cross-task — static placement captures most of the win BEFORE any dynamic machinery exists. This is cheaper than the full prefetch lookahead and de-risks it.
3. **MESH/GEC hybrid architecture** replaces "port sglang paged_experts" as the core design: raqiu proves the disk-streaming half, springrain proves the cache-semantics half, sglang-01 contributes file layout/waves, modular-01/02 contributes Rust idioms. SSD prefetch lookahead (sglang-02) slots into the MESH scheduler as its lookahead channel.
4. **Speculation re-gated** (doc 05): springrain's measured warning — acceptance ~2.2 vs expert-union inflation 1.8-2.5× — must be resolved by offline replay before any speculation work. The mlc-01 bandwidth-floor argument and this are not in contradiction once fanout is priced, but the bar is higher than we estimated.
5. CPU-expert lane (doc 03) is promoted from "deprioritized" to "selectively useful": chenmz00's DAG and upstream deferred-experts show CPU compute as the miss-tolerance mechanism, not a primary lane.

## Negative results and landmines catalog

- cfao: `protected_k=0` deferred-everything silent corruption — mandatory clamp.
- raqiu: long prefill −16% to −46% with cache — bypass mode for bulk streaming mandatory.
- agenchev: uncapped mlock of huge pools → zram swap deadlock, unkillable — cap locked memory.
- thymos2027: `--kt-cpuinfer=128` (zero reserved cores) → 6-14× spin-preemption cliff — leave OS headroom.
- vproxy: GPU-resident experts help prefill but cost −40% decode if compute path isn't batched (matmul_ogs small-tile horror) — phase switching required.
- springrain: hits/prefetches must never inflate LFU frequency counts — only real router demand.
- All forks: zero Windows support — every mechanism needs a Windows twin (io_uring→IOCP, O_DIRECT→NO_BUFFERING careful re-test, numa→VirtualAllocExNuma, mlock→VirtualLock-capped).
