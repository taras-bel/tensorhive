# 07 — GGUF kernel guidance: tensor cores, host overhead, packed-vs-dequant

## Why this document exists

jsboige's GGUF plugin reconnaissance measured where the vLLM ecosystem's GGUF performance actually goes. Several findings recalibrate tensorhive's kernel roadmap — including a warning that parts of the ecosystem still use 2023-era dp4a kernels, and that the biggest gap in python engines is host overhead, not kernels. Being Rust, we already own the host-overhead advantage; the kernel guidance is what remains.

## Measured kernel facts (jsboige, RTX 4090)

- **vllm-gguf-plugin MMQ = llama.cpp b2899 (2023)**: dp4a only, zero `mma.sync`. Current llama.cpp mmq uses int8 tensor cores with per-arch tile tables. llama.cpp tensor-core MMQ PR measurement: prefill **213 → 2,440 tok/s (11.5×)**.
- i-quants (IQ2/IQ3/IQ4_NL) in some implementations **dequantize whole weight → fp16 above ~6-16 tokens** — the "quantized" advantage evaporates in prefill/batch unless the kernel is genuinely packed.
- OLMoE decode: vLLM 202 tok/s vs llama.cpp 412 tok/s — gap is HOST-BOUND: GPU busy only 30%, ~3ms GPU vs ~9.9ms wall per token, **~5-6ms host work per step** (engine loop + 1.27ms per cudaGraphLaunch). `gguf_cast` bf16↔f32 wrappers alone cost 0.6ms+ host per token.
- **MoE correctness bug pattern**: `moe_vec.cuh` dereferences `topk_ids[blockIdx.z]` unchecked; engines write −1 for skipped routes → illegal memory access. SGLang guards `if (expert < 0) return`. Hard 256-expert caps exist in shared kernels. **Audit tensorhive for the same class: any padded/inactive routing slots must be guarded, never dereferenced.**

## appmana consumer-GPU production practice (HIGH relevance)

Runs Q2_K-class GGUF (DeepSeek 671B UD-Q2_K_XL) on RTX 3090/GB10 consumer hardware in production:
- Routed experts packed: IQ2_XXS/IQ3_XXS/IQ2_S/MXFP4 executed packed (`consumer_cuda`), never dequantized wholesale.
- Dense layers Q8_0/Q6_K with **live-row transient BF16 expansion**: expand quantized rows into a shared BF16 workspace ONLY when `m >= 512` tokens (expand_min_tokens), then batched GEMM. Small batches stay on the native packed kernel.
- **This is the correct decode-vs-prefill split for tensorhive**: decode (m=1-8 verify rows) uses packed Q2_K kernels directly on staged expert tiles; prefill batches dequant-to-workspace when the batch justifies it. Our threshold should be measured, not copied — the crossover depends on our kernel speeds.
- Measured context: DSv4.1 Q2_K_XL ~18-19 tok/s single-stream decode on 2×GB10 — consumer viability validated for 671B-class; Mixtral-8x22B is far smaller.

## tensorhive kernel audit items

1. **Verify-batch kernel selection**: verify rows K=1-8 are GEMV-ish, not GEMM — the weight-reuse window (mlxlm: M≤8) means packed low-bit kernels still win. Do NOT switch to dequant+GEMM below the measured crossover.
2. **Q2_K kernel efficiency**: our current decode path achieves ~10% of runtime in compute (96s load vs 10s compute per MOE_PROF) — kernel optimization is NOT the bottleneck until disk is fixed. Priority order stands: streaming first, kernels second. BUT for verify batches the compute share rises (same bytes, more rows) — re-profile after speculation lands.
3. **sm_120 specifics** (exl3/echowarp, still valid): fp16 MMA accumulate +6-14% nearly free; 170 SMs not 148.
4. **Expert-id guard audit**: grep for any indexing by raw expert id without validation; verify-padding paths must zero-fill, never dereference.

## Host-overhead discipline (already ours, keep it)

The 5-6ms/step python host overhead that halves vLLM's GGUF decode doesn't exist in tensorhive — but the same trap has Rust analogues: per-step allocations, synchronous CUDA calls in the decode loop, mutex contention across expert threads. Audit checklist:
- [ ] No allocation in decode hot path (arena discipline, doc 06)
- [ ] No cudaDeviceSynchronize inside a step except the single required join
- [ ] Router/expert/attention phases overlapped across streams where dependencies allow
- [ ] Step time breakdown logged periodically (MOE_PROF exists — extend to host-side phase timing)
