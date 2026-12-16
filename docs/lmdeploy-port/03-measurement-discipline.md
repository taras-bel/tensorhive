# 03 — Measurement Discipline (their postmortem as our harness requirements)

## Source

oliveagle fork's documented data-integrity failures, reconstructed by the analysis agent from `docs/benchmark_prefill_python_verified_20260601.md`, `benchmarks-archive/unified_python_rust_20260528/README.md`, `docs/rust_vs_python_prefill_performance_comparison_20260601.md`, `.records/benchmark_rust_vs_python_comparison_20260523.md`.

## The failure catalog — all observed in one repo over a few weeks

1. **Physically impossible numbers persisted for weeks**: 12,614 tok/s prefill claims (and worse, "million tok/s" runs) for what was later verified as ~5,936 tok/s peak. A 189ms TTFT for 4K tokens was physically impossible on their hardware — nobody ran the sanity check.
2. **Copy-pasted result sets**: identical numbers (0% diff) reported as both Python and Rust results in the "unified" comparison; then the same Rust numbers reframed as "Rust beat Python by 49-140%" against the lower *corrected* Python numbers — a comparison of the same data against itself.
3. **Estimation formulas substituting for measurement**: `ttft = prefill*0.4` produced garbage (Rust 244 tok/s vs Python 14,827) — and the Python number turned out to be a different (9B) model entirely.
4. **Wrong measurement points**: TTFT measured at wrong boundaries; cache hits contaminating cold measurements; wrong token counts.

## tensorhive measurement harness — requirements derived from their failures

These requirements gate all implementation work in every port doc. Build before optimizing:

```
1. Physical-bound sanity check, automated:
   - decode tok/s ceiling = NVMe_bandwidth / expert_bytes_per_token
     (e.g. 6 GB/s ÷ (56 layers × 2 experts × ~100MB / dedup) — compute per config)
   - any measurement exceeding the bound fails the run and flags the harness
   - same for prefill: bytes-touched / time must not exceed drive bandwidth

2. Fixed measurement points, defined once:
   - TTFT = submit() → first-token callback timestamp
   - decode tok/s = inter-callback timestamps, steady-state window, exclude first/last
   - no derived/estimated quantities in headline numbers ever; raw timestamps stored

3. Raw data retention:
   - every run appends JSONL: config hash, timestamp, raw per-token latencies,
     tier hit/miss counters, ssd_bytes read (strata-port instrumentation)
   - results database local, never overwritten; comparisons only within same harness version

4. Cache-state control:
   - every run declares cold/warm cache explicitly (drop caches or restart process for cold)
   - warm runs labeled; never mix in one table

5. One harness, one version:
   - a single bench binary/script; optimization claims valid only as same-harness A/B
   - cross-harness comparisons (e.g. vs llama.cpp) clearly labeled as such

6. Repetition and distribution:
   - report p50/p99 of per-token latency, not just mean tok/s
   - minimum N=3 runs for any claimed speedup; variance reported
```

## Why this matters now specifically

The implementation program ahead (measure-first → SSD prefetch → paged experts → speculation) is a sequence of claims each resting on measurements. tensorhive's own history already contains near-misses of this kind: the "prefetch is dead" verdict turned out to measure the wrong oracle; the NO_BUFFERING negative result needed a coverage-dependent reinterpretation (mlxlm-port/01). The harness requirements above cost a day at most and protect months of work.

## Integration points

- Extends the telemetry build (trtllm-port/02): the trace recorder and this harness share the raw JSONL infrastructure.
- The sanity-check bounds need expert-traffic accounting from the trace analysis — the two tasks interlock; build them together.

## Effort

0.5-1 day including the physical-bounds calculator. Do it as part of trtllm-port/02, not separately.
