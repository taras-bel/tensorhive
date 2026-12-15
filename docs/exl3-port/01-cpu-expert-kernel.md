# 01 — CPU expert GEMV kernel upgrade

**Value: HIGH | Effort: low-medium | Phase A**

tensorhive computes cache-miss experts on CPU during decode (when they can't be served
from VRAM/RAM tier fast enough, and in the long-run steady state). The upstream exllamav3
`moe_mul1` family plus three forks document a decade of CPU-GEMV refinement we don't have.

## Sources

- upstream `exllamav3_ext/cpu/moe_mul1.cpp` (1415 lines), `moe_mul1_avx2.cpp`, `moe_mul1_vnni.cpp`,
  `moe_mul1_vbmi.cpp`, `moe_mul1_pool.cpp` — clone at `D:/infer_research/repos/exllamav3/`
- danielusg `FORK.md:111-169` — paired-row kernel: job 344→218 µs, decode 70.9→81.9 tok/s (+15%)
- halfbit `doc/half-bit-bench/cpu_experts*.txt` — packed planar 1.8-2.6× over unpacked;
  SW prefetch +3-9%
- trisert `doc/pascal_progress.md` — CPU expert kernel is compute-bound (~2 GB/s trellis/core
  vs 40-44 GB/s RAM); threads = physical cores; SMT siblings measurably hurt
- upstream `moe_mul1.cpp:73-82` — wide-row 15-bit activation split

## Techniques in priority order

### 1. Paired-row integer dot products (danielusg, upstream d4117b7b/abdb6331)

At 1-2 bit weights, **two weight rows share one register and one vpmaddwd/vpdpbusd per
token row** — halves the integer work per output row pair. Measured on AVX2 at 28 GB/s:
per-job 344→218 µs; bit-identical outputs.

tensorhive state: our decode CPU path uses per-row quantized dot products (quant.rs) with
dpbusd where possible. Q2_K is 2.5625 bpw effective — the pairing trick applies to the
integer dot stage after unpacking nibbles/pairs.

Action:
- [ ] Isolate current decode CPU expert GEMV in a bench (`examples/expert_bench.rs` or reuse tileparbench pattern)
- [ ] Implement paired-row processing for q2_K (and q3_K down-proj) in `src/quant.rs`
- [ ] Validate bit-exactness vs current path, measure µs/expert

### 2. Software prefetch ~12 tile-steps ahead (halfbit)

`_mm_prefetch` T0 issued 12 tile-steps ahead over the sequential k-walk: **+3% at low bpw,
+9% at 6bpw** on Zen2; NTA and other distances all worse. Their experts stream from DRAM —
exactly our cache-miss case.

Action:
- [ ] Add `_mm_prefetch` (or Rust `core::arch::x86_64::_mm_prefetch`) in the k-loop of the
  miss-path expert kernels, distance tuned 8/12/16 empirically on the 285HX
- [ ] Measure: isolated bench; expect low single-digit % but nearly free

### 3. Threads = physical cores, no SMT (trisert, upstream pool)

Measured: 8 threads on 8 physical cores best; 15 threads (SMT) worse. Upstream's
`moe_mul1_pool.cpp` implements physical-core-first ordering with pinning as default, host
process confined to reserved cores (a worker sharing a core with host work is "the straggler
at every per-phase barrier").

Complication: the 285HX has P-cores (SMT) + E-cores (no SMT), 24 cores total. Upstream's
simple topology ordering doesn't cover hybrid. Action:
- [ ] Inventory current tensorhive thread placement for CPU expert work
- [ ] Experiment matrix: P-only / P+E / P+SMT — measure expert throughput per config
- [ ] Pin worker threads; keep the async I/O runtime off the expert workers' cores

### 4. Keep weights packed; decode in-kernel (halfbit, confirms tensorhive status quo)

Packed planar beats unpacked materialization 1.8-2.6×. tensorhive already decodes GGUF
in-kernel — validated decision, no action. But: their **swizzled layout repacks tiles so
the kernel reads DRAM strictly sequentially** — measured 3.4× vs per-column traversal on
cold weights (upstream EXL3_MOE_CPU_SWIZZLE). For GGUF we can't change the on-disk format,
but we CAN choose the k-traversal order within a row/block to be sequential. Action:
- [ ] Audit q2_K/q3_K inner loops: is the memory walk sequential or strided per output row?
- [ ] If strided, test a blocked reorder (k-major within L2-resident tiles)

### 5. Wide-row 15-bit activation split (upstream `moe_mul1.cpp:73-82`)

Rows whose activations are dominated by one large component lose all small components under
int8 quantization (>1/16 round to zero). Upstream splits such rows into hi+lo int8 rows
encoding a 15-bit value; GEMV outputs add. MAX_M=4 tokens → up to 8 GEMV slots.

Relevance: applies only if we quantize decode activations to int8 for VNNI. Our current
decode CPU path — check whether activations are quantized or fp. If we int8-quantize:
- [ ] Implement the wide-row test (>1/16 zero) and hi/lo split

### 6. Tier auto-benchmark at startup (upstream EXL3_MOE_CPU_TIER=auto)

Sub-1s mini-benchmark of all supported SIMD tiers at worker startup picks the fastest —
beats static "highest ISA" heuristic because AVX-512 downclocking and memory-bound regimes
invert expectations on some hosts. tensorhive already measured machine calibration for
tiled GEMM; extend the pattern to the decode expert path when (1)-(4) land.

## Dead ends documented (don't retry)

- NTA prefetch hints — worse (halfbit measured)
- Prefetch distances 4/24/32 — worse than 12
- SMT sibling overflow for compute-bound integer kernels — negative
- torch-style pow2-sized staging buffers — ~2× memory waste (kytael)

## Validation plan

1. Isolated bench: random expert triple (gate/up/down), cold memory, µs/expert and GB/s
2. Bit-exactness vs current kernels for identical inputs
3. e2e: `MOE_PROF` decomposition over 100-token decode — compute term should drop
   (currently 10.3s/100tok compute vs 96.6s load; compute reduction only matters if
   overlap improves, but at batching/verify time it is the term that scales with rows)
