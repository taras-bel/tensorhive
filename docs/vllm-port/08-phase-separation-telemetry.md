# 08 — Phase separation, expert telemetry, calibration methodology

## Why this document exists

Three smaller but cross-cutting lessons: (1) on bandwidth-bound hardware prefill and decode must not share bandwidth arbitrarily; (2) expert-ID telemetry is the input to every prefetch/predictor design across all studies — and the correct capture pipeline has been designed already; (3) the forks demonstrate a per-(model, machine) calibration discipline we should adopt wholesale.

## EB⁺ phase separation (weifang231, ICML 2026 artifact, measured)

Closed-form crossover chooses per-tick between exclusive batching (prefill and decode never mix) and mixed. Measured: **+41.9% throughput on L40S (0.864 TB/s)**, +11.3% on RTX PRO 6000, +3-4% on H200 — **gains concentrate on bandwidth-constrained GPUs**. tensorhive is the extreme case of bandwidth-constrained.

**tensorhive translation** (single-user): the interleaving question is decode-vs-prefill of the SAME session (continuation after tool output) plus disk-vs-disk contention: prefill reads attention/dense weights while decode streams experts — they compete for the same NVMe. Rules:
1. During chunked prefill ingest, decode-token emission should either pause cleanly or prefill chunks must yield disk bandwidth — measure both; don't let them fight.
2. Long-prefill fair-share adaptive budget (ampere, measured WORKS): prefill in chunks with decode-priority; canary p90 −33% at equal median. If any background prefill happens during decode, cap its bandwidth share (strata-port 02 byte-budget scheduler is the enforcement point).

## Expert-ID telemetry pipeline (mlfoundations capturer + jxmils tracing)

**mlfoundations RoutedExpertsCapturer** (the correct capture pipeline): per-step `(L, N, K)` topk_ids → device buffer → **main-stream snapshot into private staging** (serializes before next step's in-place MoE overwrite) → pinned staging → D2H on dedicated copy stream → deferred scatter into host cache. Key insight: the snapshot must happen on the MAIN stream before the next step overwrites; the D2H copy must NOT be on the main stream.

**jxmils/moe_stats** (the analysis target): per-token per-layer expert sequences grouped by output_token_index; per-expert counts. This is exactly the dataset needed for:
- RouterLookahead validation (strata-port 01): measure actual next-layer predictability on Mixtral specifically — their 59% recall was deepseek.
- Momentum predictor validation (mlxlm SwiftLM ~70% hit): measure repeat rate of expert sets across adjacent tokens.
- Decode-weighted placement histograms (exl3-port 02).

**tensorhive implementation**: TENSORHIVE_TOKEN_TRACE exists — extend to full per-layer expert-ID dumps in binary format (not text), with the correct stream discipline. Cost target: < 1% step time.

## Calibration methodology (adopt wholesale)

The good forks share a discipline: per-(model, GPU, workload) calibration, measured at runtime or first-run, never hardcoded constants. tensorhive calibration suite:

| Constant | Source study | How to calibrate |
|---|---|---|
| verify_cost(K) table, K=1..8 | vllm-03 | profile once at startup, realistic routing |
| acceptance priors by workload | vllm-03 | offline replay of token traces before enabling spec |
| queue depth for overlapped reads | mlxlm SwiftLM (24) | sweep 8/16/24/32, measure miss latency |
| expert slot count per tier | leoustc | auto = free_vram // expert_bytes (their formula), verify stability |
| copy-stream count | leoustc (2) | sweep 1/2/4 H2D overlap efficiency |
| prefetch byte budget | strata-02 | EWMA of measured disk bandwidth minus demand consumption |
| PCIe zero-copy vs bulk | vllm-05 | benches/pcie_paths.rs decision rule |
| pinned memory ceiling | vllm-06 | stability test 16/24/32GB |
| prefill-decode bandwidth split | EB+ | measure decode slowdown vs prefill chunk rate |

Store results in a machine-profile file (toml), reuse across runs, re-calibrate on demand (`--recalibrate`).

## Anti-patterns catalogued across all four studies (final list)

- Draft-model speculation that adds weight reads (thrash) — use weightless drafting
- Naive speculation replay without carry (0.4× — worse than nothing)
- Speculative prefetch that evicts LFU residents (up to 2× worse — Quest)
- Fixed speculation depth (losses on mixed content)
- Wide verify beyond kernel window M≤8 (weight traffic 92→30-58 GB/s)
- expandable_segments / allocator GC knobs for fragmentation (net negative)
- UVA zero-copy for REUSED data (ampere: much slower) — and conversely bulk copy for single-use streaming wastes bandwidth (measure, doc 05)
- NO_BUFFERING/direct-IO while file cache is the honest second tier
- Host-side per-step overhead (python engines lose half their decode speed to this; Rust vigilance)
- Unguarded expert-id dereference in MoE kernels (−1 padding → illegal access)
