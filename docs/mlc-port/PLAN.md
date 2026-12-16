# mlc-llm Fork Study — Implementation Plan for tensorhive

Source data: `D:/infer_research/mlc_forks/` (forks_db: 2,200 records; compare scan: 140 resolved, 22 ahead; 17 diffs; cortexist deep-dive agent).

## Ecosystem verdict

**Mobile/edge ecosystem — one exceptional production fork.** Most forks are Android build documentation (TroyTzou), model ports (Achazwl 632★ MiniCPM-Android, old-era codebase), CI tweaks, or experiments unrelated to performance (a9lim's 4,527-line interpretability probing). Upstream MLC-LLM is a compile-and-fit-in-VRAM engine: zero weight offload, zero disk streaming, zero prefetch anywhere — by design, since TVM compilation targets weights-that-fit.

The exception: **cortexist/mlc-llm "Xavier"** (+57, active, close to upstream) — a production multi-model HTTPS service on Jetson AGX Xavier 32GB serving 5 resident dense models with aggressive speculative decoding, custom sm_72 CUDA kernels, and the most disciplined memory-pressure engineering found in any study. All measured, all documented.

## Documents

| # | Doc | Content | Phase |
|---|---|---|---|
| 01 | bandwidth-verify-economics | "Verify rows are free when bandwidth-bound" — measured inversion of speculation depth calculus, its MoE fanout caveat, and the fixed-vs-adaptive depth tension | B (with speculation implementation) |
| 02 | memory-pressure-residency | Xavier's production memory discipline: biggest-first loading, worst-case pre-allocation, ordered-map LRU, scratch-slot isolation, pinned-prefix-as-sequence | A (cheap correctness/robustness) |
| 03 | mtp-verify-commit-pattern | verify_hold/commit_rows deferred-commit primitive; MTP-head-in-paged-cache architecture — reference for if a dolphin/Mixtral MTP head ever appears, and the commit primitive for non-rollbackable state | reference |

## How this study changes the program

1. **Doc 01 settles the speculation-depth question with measurements**: on a bandwidth-bound dense model, 4-row verify costs what 1-row costs (87 vs 83ms) because weights are read regardless — "one-row step reads the Q4 weights at memory bandwidth (~40ms), so decode was already near its floor." For disk-bound MoE the same logic applies to the disk tier with a fanout correction. Also: their measured finding that per-round acceptance does NOT predict next-round acceptance (fixed depth beats adaptive) is in honest tension with four other studies' adaptive controllers — the resolution is documented in doc 01.
2. **Memory-pressure discipline (doc 02) is immediately applicable** and costs almost nothing: load-order rules, pre-allocation, LRU implementation bug they hit (`unordered_map.begin()` is not the minimum!) are exactly the mistakes we would otherwise make in the tier system.
3. Nothing else reorders. The speculation economics refinement strengthens program item 4 (weightless speculation); memory discipline lands inside program items 2-3.

## Negative results catalog (do not revisit)

- Android/iOS deployment machinery — irrelevant.
- TVM compilation approach itself — tensorhive is GGUF-native; nothing transfers.
- Unified-memory zero-copy (NvMap) — discrete GPU + NVMe is a different regime.
- Model-based drafting yet again requires a trained head — sixth independent confirmation, though Xavier shows the ceiling of what's possible WHEN a head exists (37.28 tok/s vs 24.5 baseline on a memory-bandwidth-bound edge device).
