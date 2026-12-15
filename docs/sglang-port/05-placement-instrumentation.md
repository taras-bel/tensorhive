# 05 — Placement, instrumentation, and the honest floor math

## Why this document exists

htsglang's analysis documents are the most rigorous measurement discipline found in any fork. Their central warning: optimize bandwidth first, instrument before tiering decisions, and distrust headline hit rates. This document is the measure-first protocol that gates all implementation phases.

## The honest floor math (htsglang ANALYSE_389)

```
tok/s_floor = bandwidth / (expert_bytes_per_token × (1 − unique_hit_rate))
```

Their finding: a 4.5× cache investment lifting hit rate 14%→50% still loses to a 7.1× bandwidth deficit — **bandwidth, not cache size, is the binding term**. tensorhive translation with current numbers: ~90-100MB expert bytes per token (2 experts × 45-50MB... verify real bytes), bandwidth ~5-6.5 GB/s parallel reads → floor ~0.05-0.07s per token IF reads were perfect — but actual 1.15-1.4ms×56 layers means we're at ~30-40% of the achievable read efficiency already. Headroom decomposition (MOE_PROF exists — extend it):
- read efficiency loss: fragmentation, small IOs, queue underutilization
- coverage loss: re-reads due to eviction churn
- critical-path loss: reads started too late (the prefetch opportunity, doc 02)

## Two-grain hit rates — the instrumentation rule

htsglang measured over 17.8 TiB of expert traffic: **activation-grain hit 0.82 vs unique-grain hit 0.62**. Activation-grain (per-token) is what papers quote; unique-grain (distinct experts per forward step) is what the fetch machinery actually pays. Fetch traffic is ~40% larger than headline hit rates suggest. tensorhive must log BOTH per layer:
- activation hits: fraction of (token, expert) routing events served resident
- unique hits: fraction of distinct experts per step served resident
- bytes actually read from disk per step per layer (the ground truth)

## Expert distribution measurement (kvcache-ai tooling pattern)

Before ANY placement decision: collect router distributions per layer over real workloads. Their scripts: `collect_expert_distribution.py`, `compute_gpu_hit_ratio.py` — compute what hit ratio a given resident set WOULD have bought. Replay-style analysis: cheap, offline, decisive. tensorhive version: token-trace → per-layer expert frequency/momentum matrix → simulate candidate tier sizes and eviction policies offline. Days of implementation saved by simulating first.

## thireus hot/cold manifest (RTX 5090-measured)

Production pattern from a fork tuned on OUR GPU: checkpoints split per-layer experts into hot (high-precision native) and cold (ggml-packed rows) via a `hotcold.json` manifest; per-layer hot counts can differ; router untouched. Cold experts compute straight from packed rows — never materialize dense copies. Their measured kernel facts on RTX 5090/sm_120:
- vector MoE kernel 1.63→0.48ms by launching 8 rows/CTA instead of 1 (output bit-identical)
- unpack is 62-77% of kernel time — "the kernel waits on memory, products are free" — OUR regime exactly
- staged async-copy into shared memory a tile ahead: 1.96 vs 3.06ms at 16% cold
- **never host-sync inside the expert path**: a host read of the cold count idled the GPU badly (first token 8.70→9.25s regression) — counts stay on device, static shapes
- SM120 MMQ block size 16 beat 32 at every measured shape; one-warp-per-token router regressed — opt-in only
- half-float products mode: error 0.6-1.2% → 0.3-0.4% at 18-24% more time (quality dial)

## Measurement methodology (sparkinfer traps — copy the avoidance)

1. **Decode isolation by subtraction**: fixed ~190ms scheduler/IPC overhead per request poisons wall-clock tok/s — measure `t(K tokens) − t(1 token)`, both server-timed. tensorhive analog: subtract per-step fixed overhead; measure marginal token cost.
2. **One-time JIT/compile in baseline**: first-run costs produce fake outlier speedups/slowdowns — re-run anything suspicious; warm every shape before measuring.
3. **A-vs-A noise floor** (htsglang): two identical boots diverge 12/42 texts at temp 0 on consumer rigs — establish noise floor BEFORE any A/B quality claim.
4. Batch doesn't rescue disk-bound MoE (htsglang): bs=1→8 experts/layer goes 8.0→57.4 distinct — only 1.11× aggregate gain at bs=8. Single-user batching is not the answer; prediction is.

## The measure-first protocol for tensorhive (before implementation phases)

| Step | Cost | Decides |
|---|---|---|
| Extend MOE_PROF: per-layer read bytes, wait times, hit rates (two grains) | hours | where time actually goes |
| Token-trace expert sequences on real workloads | hours | momentum/lookahead hit rates offline |
| Offline tier-size simulation on traces | hours | VRAM slot count, RAM row budget |
| Read-efficiency microbench: our parallel positioned reads vs theoretical NVMe peak | hours | how much headroom IO path has |
| Q2_K CPU GEMV single-expert timing | hours | doc 04 gate |

Only then commit implementation order. Expected outcome: prefetch (doc 02) is the biggest win, placement tuning second, everything else tertiary.
