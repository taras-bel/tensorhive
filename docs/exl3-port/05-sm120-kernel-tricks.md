# 05 — sm_120 (RTX 5090 Blackwell) CUDA kernel tricks

**Value: MED-HIGH | Effort: LOW-MED | Phase D**

RTX 5090 Laptop = sm_120, 170 SMs (not 148 — echowarp's correction). CUDA 13.x.
Mostly relevant to the GPU-resident compute path: attention, router, dense GEMV/GEMM,
and any future persistent MoE kernel. Decode today is 90% disk, so these are
polish — except where they fix correctness/occupancy bugs.

## Sources

- echowarp `exl3cuda/` — production 5090 stack, `RELEASE.md` measurements
- duyyudus — `EXL3_MOE_COOP_BW_WIDE_SLOTS=12` Blackwell tile fix
- arbidev — shape-dependent thresholds, autotune bucketing, fp16-accumulate cuBLAS
- spark `doc/spark-container.md` — sm_121 native ≈ PTX (−1%, noise): don't over-invest in arch-specific compilation

## 1. fp16 MMA accumulate on sm_120 (echowarp — highest value/effort ratio)

One-line class change: enable fp16 HMMA accumulation (fp32 folded once per k-slice)
for `__CUDA_ARCH__ == 1200`. Measured: linears 16.1→15.1 / 16.5→15.4 / 20.5→17.7 ms,
**+6% throughput, RMS error 0.07-0.17%**. Ada/Blackwell fp16 accumulate is much faster
than fp32 on consumer die.

- [ ] Audit tensorhive CUDA kernels (`src/cuda/kernels.cu`): where fp32 accumulation is
  used in tensor-core paths, test fp16-acc variant behind a flag
- [ ] Validate numerics on attention especially (long softplus chains) — measure KL impact;
  echowarp's RMS numbers suggest it's fine for GEMM epilogues

## 2. Blackwell routed-expert tile fix (duyyudus)

`BW_WIDE_SLOTS=12`: −9-12% routed-expert latency on Blackwell. Applies when/if we write
a fused multi-expert GPU kernel. Relevant only after strata/exl3 tiering lands experts
in VRAM batched — note for that future work.

## 3. Shape-dependent dispatch, no magic constants (arbidev)

Reconstruct-vs-fused crossover is a function of (rows, out_features): measured crossovers
144/280/64 depending on width; per-launch cost ~6-14µs NOT k·n-proportional. Autotune
bucketing by ceil(M/16), not pow2 (pow2 wrongly merges 33 with 64).

- [ ] tensorhive dispatch thresholds (when GEMV vs GEMM, tiled vs not) should be measured
  per shape class on the 5090, not inherited heuristics — build a small sweep harness

## 4. gemv3 transposed block mapping (echowarp)

Tall-skinny shapes (m small, k large — exactly decode/verify shapes): transposing the
block mapping gave 40.5→36.6 µs bitwise-identical on down_proj. Lesson: re-check block
mapping for tall-skinny, don't assume square-optimal mapping.

## 5. cuBLAS alpha/beta pointer type bug (arbidev)

alpha/beta host pointers must match compute type or cuBLAS reads garbage — silent
corruption class. If we ever use cublasGemmEx with fp16 compute: check. (tensorhive uses
custom kernels — audit only if cuBLAS appears.)

## 6. Persistent cooperative MoE kernels (duyyudus variants 3-5, arbidev coop2) — DEFERRED

Atomic work queue, cp.async slice ring, one launch per layer: 1.5-2.2× kernel speedup,
+7-13% e2e prefill measured on 3090/4090 class. **Zero value for tensorhive today**:
decode compute is 10% of wall time; prefill is DRAM-bound not launch-bound at our shapes.
Record the pattern; revisit when I/O is fixed and GPU hit rate is high.

Deadlock guard (yeasah `EXL3_DIAG_GRID`): sense-reversing barriers deadlock if grid >
co-resident occupancy — always check `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
before persistent launches.

## 7. Stream memory operations (upstream `moe_handoff.h`)

`cuStreamWriteValue32`/`cuStreamWaitValue32` on pinned flags: GPU↔CPU handshake with
**zero kernel launch, zero SM occupancy** — front-end executed. 32-bit cyclic compare on
CUDA (never use plain >=, wraps). tensorhive already uses interrupt-based sync in cuda.rs;
for the future ring/handoff protocol (doc 03) memops are the right primitive on the
GPU-stream side.

## 8. Kernel boundary cost calibration (trisert)

Measured cost of a CUDA-graph kernel boundary: **1.0-1.4 µs**; 243 kernels/token ≈ 0.33ms
of bubbles. tensorhive decode: count kernels/token in our path — if we're launch-heavy
at small batch, batching/fusion helps even at modest per-kernel cost. Measure first.
