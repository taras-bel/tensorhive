# MMQ port — design and honest value assessment (session 7 opening)

## Decision framing

This document exists because the MMQ port is multi-day expert work. It should
not start without a written value estimate and a concrete vendoring map.
Everything here is evidence already collected; no new measurements claimed.

## What MMQ would actually buy (honest arithmetic)

- batchv3 dp4a ceiling: ~3.3 TMAC/s flat across widths 4-72 — FINAL, mechanism
  understood (instruction-issue-bound; coalescing fixed without effect)
- llama.cpp MMQ crossover on sm_120 (PR#26079): dp4a wins batch 1-2, MMQ wins
  batch 4-8+. Expected MMQ upside at wide shapes: 2-3x over dp4a (tensor-core
  int8 throughput class), not more — the exact number is machine-specific and
  unknown until measured
- Share of long-prefill time that is GPU wide-expert GEMM (gpuw-wall):
  ~25% measured on 270-token prompts (3241ms of 12.9s in the good-thermal run)
- CPU-resident expert compute (the flat sections) is NOT touched by MMQ —
  those experts never reach the GPU at all
- Best-case end-to-end effect on long prefill: 2-3x kernel improvement on 25%
  of the time = **12-17% long-prefill improvement**. Verify passes: useless —
  per-expert widths 1-2 dominate (measured, session 6), far below the MMQ
  crossover. Decode: useless by the same token, and dp4a is already optimal there.

## The honest question

12-17% on one workload class (long prefill) for multi-day expert work has poor
value density compared to what the same effort could buy elsewhere — IF a
higher-value target exists. The candidate list is short because most directions
are closed with evidence: dp4a kernels (ceiling), verify cost (memory floor),
speculation (near ceiling), CPU kernels (memory floor), sync pipelining
(structurally inherent).

Open higher-value candidates that compete with MMQ for the next multi-day slot:
1. **Byte reduction** — the only lever that lifts everything (decode AND
   speculation AND prefill): requantization research (EXL3 / IQn_KT / trellis)
   or mixed-precision expert storage. Model-side, quality-risky, but attacks
   the memory floor itself rather than the kernel shape
2. **Activation-permutation dp4a** — escape (a) from the q2_K structural
   finding: fold weight-byte-order permutation into the q8 quantization step.
   Breaks the contiguous-xor-contiguous tension with zero redundancy. BUT: the
   ncu verdict says instruction volume, not memory pattern, is the limit —
   expected gain small. Deprioritized by evidence, listed for completeness
3. MMQ (this document) — real but bounded upside

## If MMQ is chosen anyway — vendoring map (derisked by reading)

Reference implementations on disk, both readable:
- `D:/infer_research/repos/llama.cpp/ggml/src/ggml-cuda/mmq.cuh` (1287 lines) —
  dispatch, tile iteration, stream-k-ish scheduling; q2_K MMA path is REAL
  tensor-core (ggml_cuda_mmq_vec_dot_q2_K_q8_1_mma), not a fallback
- `mmq-vec-dot.cuh` — q2_K int8 mma vec-dot: unpack-to-int8 tiles in shared
  memory, ldmatrix + mma.sync, scales applied per-tile in fp32 epilogue
- `mma.cuh` — tile type system and mma atom wrappers (Ampere-era mma.sync —
  correct for sm_120; tcgen05 irrelevant, sm_100-only)
- `mmq-config-blackwell.cuh` — tile size config for this arch class
- `D:/infer_research/strata_forks/repos/zsariboga/src/prefill/moe_mmq.cu`
  (752 lines) — the integration pattern for MoE experts: concat expert weight
  blobs into padded contiguous buffers, one MMQ launch per group,
  quantize_mmq_q8_1 activation preparation fused with swiglu

Port shape for tensorhive:
1. vendor mmq infrastructure files MIT-licensed into src/cuda/mmq/ (compile
   check on sm_120 first — the single biggest derisking step, do FIRST)
2. target exactly one call site: wide expert batches in moe_ffn_batch for
   VRAM-resident experts with per-expert width >= 8 (measured crossover)
3. activation path: the engine already produces q8 activations for batchv3 —
   needs conversion to the modified q8_1 per-halfblock layout (PR#7921 trick)
4. numeric validation mandatory: bench harness pattern from bench-q2k-v10real.cu
   (dp4a reference vs MMQ within fp tolerance), then end-to-end coherence
5. keep batchv3 for widths below crossover — dp4a is correct there, forever

## Status

Design only. No code written. The compile-check of vendored files is the
agreed first implementation step if the user confirms the value tradeoff.

## Compile check — PASSED (the agreed first derisking step)

`mmq-instance-q2_k.cu` compiles for sm_120 with stock nvcc 13.5 + MSVC 2022,
only requiring `-std=c++17` (fold expressions in common-reduce.cuh). Include
surface: ggml-cuda/, template-instances/, ggml/include, ggml/src. The vendoring
path is buildable as-is; integration work can start immediately if chosen.

## Phase 1 progress — vendoring complete and compile-validated in-repo

36 files vendored into src/cuda/mmq/ (closure computed by recursive include
scan; includes ggml core headers ggml.h/gguf.h/ggml-impl.h/ggml-common.h).
Compile validated: mmq-instance-q2_k.cu builds standalone for sm_120.
ATTRIBUTION.md records MIT provenance.

## Remaining phase-1 work — standalone bench harness (design fixed)

Direct kernel launch, bypassing ggml host context (ggml_backend_cuda_context
only feeds device info — replaceable):
1. replicate non-stream-k launch: grid dims from nti/ntj/ntzw, block dims
   (warp_size, nwarps), shared mem limit via CUDA_SET_SHARED_MEMORY_LIMIT
2. fastdiv values via init_fastdiv_values (in common-fastdiv.cuh)
3. activations quantized host-side into block_q8_1_mmq layout (slow but exact;
   layout in quantize-types.cuh) — device-side quantize_mmq_q8_1_cuda needs
   quantize.cu which is outside the current closure, defer to phase 2
4. reference: dp4a batchv3 output on same inputs, fp-tolerance comparison,
   harness pattern from docs/bench-q2k-v10real.cu
5. production shapes: rows 16384 cols 6144, batch widths 8/16/32/72
Template-instantiation compile cycles are minutes each — budget accordingly.

## Harness implementation knowledge (extracted session 7 — no re-reading needed)

**block_q8_1_mmq activation layout** (quantize-types.cuh + quantize.cu:591):
- activations grouped in blocks of 128 values, blocks transposed: memory index
  ib = k_block*ne1 + row — block-major, rows adjacent within block
- per block: int8 qs[128] natural order + metadata union; q2_K MMA path uses
  DS4: half2 ds4[4] — per 32 values one (scale, sum) half2 pair; sum is of the
  QUANTIZED int8 values times scale (d * sum_q), needed by the vec_dot epilogue
- quantization: amax over 32-value groups (shuffle reduction), q = round(x*127/amax)
- host-side replication for the bench is straightforward from quantize.cu:591-680

**kernel launch** (mmq.cuh:588, 1026): mul_mat_q<type=GGML_TYPE_Q2_K, J, false,
prec, false> direct launch viable; grid (ntj, nti, ntzw) or swapped, block
(warp_size, nwarps) — config values from mmq-config-blackwell.cuh per arch;
fastdiv uint3s via init_fastdiv_values; shared mem nbytes_shared from
mmq_get_nbytes_shared; ids_dst nullptr for dense, tile_spec nullptr,
tmp_fixup nullptr for non-stream-k, has_fusion=false path skips glu args.

**integration target recap**: only wide expert batches (per-expert width >= 8)
in moe_ffn_batch for VRAM-resident experts; the bench validates numerics +
throughput vs dp4a batchv3 at widths 8/16/32/72 before any engine surgery.

## Phase 1 COMPLETE — bench verdict (session 8, commit after e4722ce)

docs/bench-mmq-q2k.cu + build-mmq-bench.bat: standalone harness linking the
vendored instance object with minimal host-side ggml symbols (context/pool/info
stubs ~80 lines — documented in-file, reusable for phase 2).

**Numerics VALIDATED**: impulse test 0/131072 exact; dense random 0/1008 bad
within fp16 noise (maxrel 1.65%). Methodology trap documented: comparing kernel
output against UNQUANTIZED fp32 activations is wrong — kernel mathematically
computes against int8-quantized activations, reference must use
quantized-dequantized values or near-zero outputs show phantom 20%+ errors.

**Throughput at production shape (rows 16384, cols 6144), best-J per width:**
| width | best J | TMAC/s | vs dp4a batchv3 (3.3) |
|-------|--------|--------|----------------------|
| 8     | 8      | 11.1   | 3.4x |
| 16    | 16     | 18.4   | 5.6x |
| 32    | 32     | 20.0   | 6.1x |
| 72    | 32     | 21.2   | 6.4x |

J should track width (padding columns waste compute); wide batches prefer
J32 tiles over J64+ (SM occupancy). Numbers are kernel-only; activation
quantization adds small memory-bound cost (activations tiny vs weights).

## Phase 2 derisking — PTX route CONFIRMED viable (session 8)

mmq-instance-q2_k.cu compiles to PTX (-arch=compute_120): all needed kernel
instantiations present as .entry symbols with deterministic mangled names:
`_Z9mul_mat_qIL9ggml_type10ELi{J}ELb0EL9ggml_prec30ELb0ELb0EL14mmq_iter_order0E...`
for J in {8,16,24,32,...,128}, fallback=false — loadable via cuModuleGetFunction
in the existing driver-API infrastructure. Stream-k fixup kernels also present.

Caveat: full instance PTX is 6.7MB / 48 entries. Phase 2 should compile a custom
slim instantiation TU (only J{8,16,32} x fallback=false x no-fusion + fixups,
explicit template instantiation of the kernels directly) and/or prefer CUBIN
for sm_120 over PTX (no startup JIT cost, arch-locked but fallback exists).

## Phase 2 as-built (2026-12-17, validated)

The PTX route worked as designed. Implementation facts beyond the plan:

**Slim instantiation** (`src/cuda/mmq-slim.cu`): explicit template instantiation of
`mul_mat_q<type, J{8,16,32}, fallback=false, PREC_Q8, fusion=false, force_tiling=true, IWZJ>`
for q2_K (ggml_type10) AND q3_K (ggml_type11, down-projection). 381KB→larger PTX,
compiled `nvcc -ptx -arch=compute_80` in build.rs — compute_80 PTX JITs forward to sm_120.

**Activation quantization**: `quantize_mmq_d2s6` (q2_K consumers) and `quantize_mmq_d4`
(q3_K) — exact replicas of upstream quantize.cu logic, both with ids-gather support.
q3_K uses D4 layout (one f32 scale per 32 values, no partial sums — q3_K dequant has
no min term). Layout table upstream: quantize.cu mmq_get_q8_1_ds_layout().

**Driver-API integration** (src/cuda.rs): second module load, mangled-name lookup
(type10=q2_K, type11=q3_K), `cuFuncSetAttribute(f, 8, 64*1024)` mandatory —
sm_120 default 48KB static limit rejects the dynamic shared requirement otherwise
(CUresult=1 at launch). Shared memory: q2_K nbs_x=128·100·4, q3_K nbs_x=128·84·4
(sram stride formulas mmq-config.cuh), plus nbs_ids=J·4 plus padded nbs_y.

**Launch parameters** (31 positional, order in mul_mat_q signature): strides are
in type-size units not bytes; y stride `width·cols_padded·36/(32·4)`; output
token-major `dst[j·stride_col_dst + i]` with stride_col_dst=rows — matches the
batchv3 token-major plane layout exactly, no transpose pass needed.

**Engine integration** (src/engine.rs): BOTH the VRAM-resident hit chain and the
wide-miss offload chain dispatch MMQ at width≥8 behind TENSORHIVE_MMQ=1. The
wide-miss path is where most prefill compute lands — hit-only coverage would cap
the win at the resident minority. One shared grow-to-fit yq scratch per layer,
sized for max(gate.cols, up.cols, down.cols)=expert_ff; reuse across quantize/gemm
stages is safe by in-stream ordering. Down-projection consumes silu output dense
(already compact per-expert — no ids gather), quantize D4 → mmq_q3k.

**Validation**: examples/mmqvalid.rs — q2k 0/888 maxrel 0.0041, q3k 0/888 maxrel ~0
(dense random weights/activations, reference uses quantized-dequantized activations,
width 12 exercises J16 tile padding).

**Measured** (interleaved A/B, 4029-token prefill, compute-bound all-resident config):
q2_K gate/up MMQ alone (down on dp4a): prefill 391s→177s mean — 2.21x.


## Dense-projection extension (2024-12-17, post-81b5fa4)

The dense attention projections in this MoE family never reached any fast path:
`dev_gemv_batch` gates the f16/q8 tensor-core paths behind `!is_moe()`, so
attn_q (q2_K 6144x6144) and attn_output (q5_K 6144x6144) ran the dp4a batchv3
kernels at the ~3.3 TMAC/s ceiling for the whole prefill. MMQ now dispatches
them through `gemv_mmq_batch` (batch >= 8): q2_K reuses the expert-path
kernels + D2S6 activations; q5_K needed a new instantiation (ggml_type13,
SRAM_LAYOUT_Q8_1 stride 76 ints) plus the third activation variant
`quantize_mmq_ds4` — half2(scale, sum) per 32 values, sums required because
q5_K dequant carries min terms.

### Validation-methodology lesson — the phantom-error trap, second instance

q5_K dense validation initially "failed" at maxrel 0.14 with errors growing
linearly in cols. Bisect probes: impulse PASS exact, uniform-block PASS exact,
single-block fp-exact (0.018%), dense random — errors ~0.1 ABSOLUTE on outputs
of magnitude ~200-400, i.e. 0.02-0.05% relative — exactly fp16 activation-scale
noise (2^-11). The naive relative-error metric divides by |output|, which
cancellation drives near zero for random-sign data, amplifying fp noise into
phantom structural "failures". Correct metric: error relative to the
root-sum-square of the products. With it: 0/888 bad, maxrel 0.0008.
Same trap as the q2_K dense-validation episode — now documented twice;
any future MMQ validation must use the RSS metric from the start.
Also: harness fp32->fp16 helper must round-to-nearest-even, not truncate —
truncation injected its own coherent bias and invalidated a control experiment.
