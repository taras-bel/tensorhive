# 04 — The CPU expert lane: production implementations

Three production CPU-expert implementations exist in this ecosystem: capy-flash (`HostMoeExecutor`), star1872/ninfer-offload (`hybrid` host runtime), upstream ninfer (`moe/kernels/cpu/`). ktransformers upstream makes four (llamafile). They converge on the same architecture — and critically for tensorhive, **they execute GGUF K-quants bit-exactly on CPU**.

## 1. The executor architecture (capy-flash, the most documented)

`src/ops/host_moe/`, `docs/maintainer/qwen4-exp-model.md` §Execution:

**Weight-major two-phase execution.** Phase 1: for each missing expert, compute its gate+up rows for all its tokens (SwiGLU in FP32, h requantized to int8 per 16-block). Phase 2: down rows for every host expert, weighted-summing in **ascending expert order** — output deterministic, independent of thread count. "Weight-major" = read each expert's bytes from DRAM exactly once per call, no re-reads. This is the DRAM-roofline-optimal schedule and matches thymos2027's finding (91–96% of STREAM) from the kt study.

**Formats**: NVFP4 W4A8 (`vpdpbusd` integer dots) and **GGUF ggml blocks: IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_0 with Q8_0-packed activations**. ISAs: AVX-512 F/BW/VL/VNNI or AVX2+FMA+F16C, chosen at runtime, **bit-identical across ISAs**. With `a4` the CPU quantizes activations with the GPU's own codec so an expert's result differs by where it runs *only in summation order*. ninfer-3090 independently: exact Q4_K/Q5_K arithmetic `partial = fma(−(o·d_s), float(S_s), partial)` identical on GPU kernel, scalar CPU decoder, and AVX2 — "CPU-served experts equal GPU bit-for-bit".

**No skipped experts** — every routed expert is computed, explicitly contrasted with Strata's tail-skip. Output exactness is a feature they refuse to trade.

## 2. The GPU↔CPU handshake — CUDA-graph capturable

Right after the router: a publish kernel + two stream memory writes hand x[T,H], routing weights and miss ids to the CPU **through mapped page-locked memory** (the mailbox). GPU proceeds with resident+shared experts meanwhile. CPU service thread computes, writes FP32 partial. A **`cuStreamWaitValue32` stream-memory wait (holds no SM)** + accumulate kernel adds it back; combine rounds to BF16 once. All flag values are constants, the slot map is read at run time — the whole sequence is captured in the CUDA graph and stays valid while cache slots change.

This is the cfao doorbell pattern (kt-04) in production in a second independent codebase — device-side sync is the established answer, host-side sync points are the enemy.

## 3. The miss-split cost model — GPU-over-PCIe vs CPU-from-RAM arbitration

`--miss-split auto|calibrate` (capy-flash `host_moe_mailbox.h:60–82`): for missing experts, the GPU itself PCIe-copies a prefix (most-columned first) into scratch slots on a second stream *while the CPU does the rest*. Share chosen by on-device cost model: `min over g of max(host(n−g), device(g))` with defaults host **13 µs fixed + 58 µs/expert + 1.9 µs/column**, device 10 µs + 140 µs/expert. `calibrate` fits the host cost line live by least squares on the first 4,096 calls.

**This is the arbitration primitive tensorhive needs three ways**: (a) GPU-pull over PCIe zero-copy — we measured 48 GB/s on the 5090 Laptop, so a 100 MB expert triple costs ~2 ms over the link; (b) CPU-compute in place — a Q2_K expert triple is ~100 MB of DRAM traffic, at 40+ GB/s effective ~2.5 ms plus compute; (c) SSD-demand — 0.5 ms read + CPU compute. The cost model must be measured per-machine exactly as they do.

## 4. Measured throughput and the memory-bandwidth wall

- capy-flash decode is "bound by host-RAM bandwidth for the experts computed on the CPU — about **270–300 per MTP window**" (README:638): ~300 experts × 2.76 MB ≈ 830 MB per window at ~40–50 GB/s effective. Flash-Next NVFP4 2×5070Ti: 113.2 no-draft → 158.8 tok/s MTP3; GGUF edition 136.2 → 197.5.
- ninfer-offload Xeon E5 (21 GB/s measured memory read!): 19–25 tok/s — slow because the host is slow, scaling consistent with bandwidth arithmetic.
- infernix: CPU reads of records at **73–77 GB/s on six threads** (DDR5-class host).
- kv-gather kernels beat copies: zero-copy gather of scattered 512B–4 KiB chunks reaches **~27 GB/s vs cudaMemcpyAsync per chunk 0.2–2.8 GB/s** (10–100×!) — use kernels, never per-chunk copies, for any scattered host→GPU movement.

**For tensorhive (Q2_K, ~100 MB/expert triple, top-2-of-8, 56 layers)**: per token = 112 expert-visits. If all CPU-computed: 112 × 100 MB = 11.2 GB DRAM traffic/token → at 40 GB/s ≈ 280 ms/token ≈ 3.5 tok/s *even with perfect overlap*. The CPU lane **cannot be the primary path for us** — it is the *miss-tolerance* path, exactly as the kt study concluded. Our primary path must be cache hits + lookahead prefetch. This arithmetic is why hit rate is life: every hit either avoids 100 MB of DRAM traffic (CPU) or 100 MB of NVMe traffic (SSD).

## 5. Threading discipline — measured pitfalls

- **Leave one core for the spinning main thread**: 16 worker threads on a 16-core EPYC dropped decode to 80–90 vs ~144 tok/s at 15 threads (capy-flash measured; matches thymos2027's spin-preemption cliff 6–14× with zero reserved cores).
- Pin one thread per physical core, spread round-robin across CCDs/L3 domains; spin 20 ms then futex-sleep.
- Work distribution: static for T≤8 decode windows (private cache-line counters, claims in runs of 4, prefetch own down-range at the barrier), dynamic for prefill.
- Memory preflight sizing: GGUF banks → 1 thread/physical core; NVFP4 → max(6, cores/2, 2 per L3 domain).

## 6. What we port

1. **Weight-major two-phase executor** for Q2_K (gate+up phase with SiLU-mul inline + requant; down phase with routing weights — the kt upstream structure, confirmed here).
2. **Bit-exactness as a hard requirement**: CPU and GPU experts must agree exactly modulo summation order; verified by differential test per quant format. ninfer-3090's exact-arithmetic formulation for K-quants is the reference.
3. **Mailbox + stream-memory-value handshake** inside the decode graph (composes with trtllm-03/cfao doorbells).
4. **Miss-split arbitration** as a measured, calibrated cost model — including the SSD-demand lane as a third option, which none of them have (infernix demand-on-CPU is the closest: read+CPU).
5. Activations quantized once per token to the weight's vec-dot type (Q8_0 for K-quants) — shared across all experts in the layer.
