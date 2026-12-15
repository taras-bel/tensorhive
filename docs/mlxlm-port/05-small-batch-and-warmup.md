# 05 — Small-batch kernel windows, warmup discipline, measurement culture

**Value: MED | Effort: LOW | Phase: cross-cutting**

Assorted measured engineering lessons that don't fit elsewhere but cost little and
prevent real mistakes.

## 1. The M≤8 weight-reuse window (ipsupport qgemm + avlp12 fast_qmm)

Both forks independently hit and fixed the same pathology: quantized matmul at small batch
re-reads weights per row — weight traffic 30-58 GB/s at M=4..8 vs 92 GB/s at M=1.

Design rules extracted:
- Weight-stationary blocking: each weight decoded ONCE, reused across all M rows
- Block 4 output rows per thread; two packed words in flight for ILP
- Crossover measured: stock GEMV wins M<4-6, blocked kernel wins 1.37-1.92× at M=6-8
- Dispatch thresholds must be measured per machine: M_MIN=6, N_MIN=4096 on theirs
- **Benchmark as dependent chains, not throughput loops** — latency decides in decode

tensorhive actions:
- [ ] Verify window (speculation) and any multi-row decode must use weight-stationary
  kernels — audit both CPU (quant.rs) and CUDA (kernels.cu) paths when building verify
- [ ] Measure our own crossover points on 285HX+5090; don't inherit constants

## 2. decode_prime — the post-prefill cliff (adurham, measured)

First decode step after prefill cost **10.5-12.4× steady state** (562-590ms vs 52.6ms) —
lazy-graph flush, one-time per prefill. Fix: run one throwaway 1-row decode step at the
END of prefill, restoring mutable state bit-exactly → first real step 0.99-1.01× steady.

tensorhive actions:
- [ ] Measure our post-prefill first-token latency vs steady state (TTFT decomposition)
- [ ] Warm the decode path inside prefill: CUDA module loads, memory pool allocs,
  expert-tier prefetch pipeline — anything lazy
- This matters more once speculation lands (verify path has its own lazy inits)

## 3. Host-park crossover is machine-specific (joshua PLE, measured)

Embedding table host-park: **zero cost on M1 Max** (16.77 vs 16.74 tok/s) but resident
was **1.37-1.75× faster on M2 Max**. Their rule: park if `weights + table > 0.8 × heap`,
runtime-overridable. tensorhive translation for expert tiering:
- [ ] PCIe zero-copy vs staged-copy vs CPU-compute crossovers are MACHINE constants —
  implement runtime-switchable paths, measure on this machine, don't hardcode
- [ ] Re-measure after any tiering change (the crossover moves as hit rates change)

## 4. Micro-dispatch elimination (avlp12 Motif kernel, measured)

Fusing eager ops into single kernels cut micro-dispatches 4240→106/token, decode
**+40%** (14.4→20.1 tok/s). Consistent with trisert's kernel-boundary measurement
(1.0-1.4µs × boundary count). tensorhive is Rust+direct-CUDA so we start ahead of
Python engines, but:
- [ ] Count kernel launches per decode token in our path; if >100, fusion has headroom
  for the non-expert portion (attention, norms, router)

## 5. Kernel fusion trick for nibble quants (meow mlp_fused)

`load_x4`: scale x by 1, 1/16, 1/256, 1/4096 to turn nibble extraction into float dot
products — clever for any 4-bit path. Note for future MXFP4/mixed-quant work;
not applicable to Q2_K directly.

## 6. Observability: the PERF line (shivam/daizz convention)

One structured line per request/step: `pref_tok block_hit block_write chain_break
acceptance_ema tok/s`. Cheap, and it's what makes all the above measurements possible.
tensorhive has MOE_PROF; extend to a per-request summary line including speculation
acceptance stats when they land.

## 7. entropy-gated early stop (resmp — trivial, free tokens)

Normalized top-64 Shannon entropy: converged if <0.15 for 3 consecutive tokens → stop
reasoning-loop generation early. For disk-bound decode at 1.3s/token, wasted loop tokens
are expensive. Opt-in flag; measure false-stop rate on real workloads first.
