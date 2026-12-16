# hako study — compact report (scope-mismatched, nothing transferred)

Source: `mithraeums/hako` (6★, GPL-3.0, v0.0.13), clone at `/tmp/hako`. Point scan, ~30 minutes.

## What it is

A from-scratch C11 inference engine for the author's own small dense model family (hako-sho 3B, hako-koi 7B) on CPU: own loader (safetensors/GGUF → own MLF2 format), own Q4_K/Q6_K/Q8_0 kernels (AVX2/NEON/scalar), own byte-level BPE, own forward pass, own trainer. libc+libm+pthread only. A craft project — coherent, honest changelog, but small in every dimension: models, team, scope, measurements.

## Why nothing transfers

1. **Problem class mismatch, total**: dense 3B/7B CPU-resident models. No MoE, no tiering, no disk streaming, no GPU interplay, no memory-pressure engineering — every hard problem tensorhive exists for is absent by design.
2. **Kernel references are inferior to what we already have**: scalar-first correctness-oriented Q4_K/Q6_K dequant; llama.cpp is the canonical bit-exact reference anyway, and capy-flash/ninfer-offload/kt give us *roofline-measured* MoE expert kernels with AVX2/AVX-512 — strictly better sources for the same need.
3. **The performance claims don't survive inspection**: "faster than llama.cpp" is prefill-parallelization on tiny models (236 vs 213 tok/s on a 0.6B — noise-level); decode is parity (36 vs 36, 58 vs 56). Their own changelog records the x86-64-v2-vs-v3 build-flag confusion worth 3× — a measurement-hygiene lesson we already have in stronger form (ninfer-06).
4. **GPL-3.0** — license incompatible with copying even if there were something to copy.
5. One mildly interesting artifact: `iloss.c` — integer-exact loss computation with provable non-overflow ranges (`__int128` wide sums) so absurd weights "score badly rather than differently". Cute trainer-side numerics idea; irrelevant to inference.

## Banked value

Zero additions to the implementation program. The scan cost ~30 minutes; documenting proportionally (one short file) rather than inflating a series is itself the measurement-culture discipline of ninfer-06 applied to research.
