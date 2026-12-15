# 04 — CPU expert compute lane: the verdict document

## Why this document exists

"Compute cold experts on CPU instead of fetching them" is the most intuitive optimization for disk-bound MoE — and the most dangerous. htsglang measured the dead ends with unusual rigor; kvcache-ai demonstrated the only surviving variant. This document is the decision gate: whether, when, and how tensorhive should compute experts on CPU.

## htsglang's measured dead ends (verbatim arithmetic)

1. **Dequant-per-event is dead**: Int4→fp32 dequant measured **6.177ms/expert = 17× over the 0.36ms headroom** and ~10× the H2D fetch it replaces. Robust to implementation quality: even a 5× faster kernel stays 3.4× over budget.
2. **bf16/fp16 CPU GEMM is a 400× cliff**: ~1 GFLOP/s vs 23-432 fp32 — x86 half-precision compute is not slow, it's impossible. Any CPU lane must be fp32-accumulated integer arithmetic or fp32 throughout.
3. Striped multi-link fetch under contention-assumptions: 2.34× latency for 1.28× aggregate — parallel lanes must prove disjointness, not assume it.

## The only surviving variants

**Variant A — native-quant CPU kernels (kvcache-ai/kt_ep_wrapper)**: GPU computes hot experts, CPU computes cold experts **directly on their quantized bytes** via KTransformers-style integer kernels (AMX int4/int8, llama.cpp-style) on a separate CPU stream; outputs merged per layer. Traffic inversion: activations cross PCIe (~KB), not weights (~100MB). No dequant step ever. Diagnostic envs suggest production use, but no committed benchmark numbers.

**Variant B — pre-dequantized fp32 hot tier in spare RAM**: experts that are dequantized ONCE at load (or first touch) and kept fp32 in RAM for CPU compute. Memory cost 4-8× vs Q2_K — only feasible for a small hot subset; competes with pinned-row RAM budget.

## tensorhive's arithmetic (Q2_K Mixtral, Core Ultra 9 285HX)

Expert triple ~100MB at Q2_K. Per-token FLOPs per expert ≈ 2 × 3 × hidden × intermediate ≈ 2×3×4096×14336×2(gate+up) + down ≈ ~700 MFLOP... more precisely: w1/w3: 4096→14336 each, w2: 14336→4096. Per token: 3 matmuls ≈ 3×2×4096×14336×2/1e9... rough total ~0.35 GFLOP per expert per token.

CPU capability estimate: 285HX has AVX2/VNNI-class integer throughput; our existing tiled GEMM engine achieves prefill 8.2 tok/s over the FULL model — but that includes disk. CPU-compute-only rate for a cached expert can be measured directly.

Break-even test: CPU expert compute wins if `cpu_time(expert) < disk_read_time(expert) + h2d_time`. At ~15-20ms disk read per expert vs CPU compute time TBD. llama.cpp-class Q2_K GEMV on modern P-cores: roughly 100-200 GB/s effective weight streaming per core cluster... at ~100MB per expert triple and ~50 GB/s CPU memory bandwidth (single socket, all cores), a GEMV passes the expert bytes once — theoretical floor ~2ms just streaming weights through CPU memory. Realistic 3-6ms per expert. **Versus disk at 15-20ms: the CPU lane is 3-5× FASTER than disk for cold experts.** This is a real win — IF CPU memory bandwidth isn't already saturated by other work and IF the integers are done right.

BUT: it competes with a cheaper alternative — prefetching (doc 02). A correct prediction makes the disk read free WITHOUT any CPU compute. The CPU lane only wins for unpredicted cold experts, and its output still must cross PCIe (~KB — negligible). The honest comparison: CPU lane reduces the penalty of prediction misses from ~15-20ms to ~3-6ms.

## Decision gate

Build the CPU lane ONLY after:
1. doc 02 prefetch is deployed and hit rates measured — the miss rate defines the CPU lane's value
2. Q2_K native CPU GEMV microbenchmark confirms ≤ 5ms per expert triple on the 285HX (measure with real data, single expert, cold cache)
3. Systematic comparison: for a missed expert, is CPU compute faster than just waiting for disk? (yes per arithmetic above, but verify)
4. Affinity/parking discipline resolved (exl3 learnings: physical cores only, no SMT siblings; park/wake protocol so idle expert threads don't starve other work)

If built: integrate as a THIRD fulfillment path in the expert pipeline: hit-VRAM → hit-RAM-row → CPU-compute (fast, no disk) → disk-read (slowest). The CPU path needs the expert bytes — which are on disk or in RAM rows... wait: CPU compute ALSO needs the weight bytes in RAM! If the expert is not in a RAM row, the CPU must read it from disk too — same disk bottleneck! **Critical realization: the CPU lane does not avoid the disk read. It avoids the H2D copy and PCIe transfer, but the disk read happens regardless (into CPU memory instead of pinned row).** The real saving vs disk path: skipping H2D (~3ms at Gen5 for 100MB) and the GEMV-on-GPU wait — modest. The CPU lane only truly wins for experts already in RAM rows when VRAM slots are full — a narrow case.

**Revised verdict: the CPU lane is mostly a mirage for our architecture.** The traffic inversion argument (activations vs weights crossing PCIe) saves only the H2D copy — small. The disk read is unavoidable either way. The real winning move remains prediction + RAM row coverage. Deprioritize the CPU lane to phase D; revisit only if measurement shows H2D+GEMV wait is a significant fraction of miss cost. What IS worth taking from kvcache-ai: their diagnostic/benchmark harness design for measuring exactly this question cheaply.

## What survives from this investigation (high value regardless)

- NEVER dequant-per-event anywhere in any hot path (17× overhead measured)
- NEVER bf16/fp16 arithmetic on CPU (400× cliff) — integer with fp32 accumulate only
- Parallel lane disjointness must be proven, not assumed (2.34×/1.28× striping lesson)
- The traffic-inversion framing for future multi-device or NPU-ish accelerators
