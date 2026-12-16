# NInfer Ecosystem Study — Implementation Plan for tensorhive

Source data: `/tmp/ninfer` (ashalliants/ninfer-3090), `/tmp/ninfer_upstream` (Neroued/ninfer, 3,636★), `/tmp/ninfer_5090w` (headpiece747/ninfer-5090-windows, 96★), `/tmp/infernix` (wallawalla47/infernix, 371★), `/tmp/igorls` (NInfer Workstation), `D:/infer_research/ninfer_forks/` (391 public forks harvested; 28 compare-scanned; capy-flash + ninfer-offload + rtx5090-mobile cloned). Four parallel deep-dive agents, all key citations hand-verified in the clones.

## Why this study dwarfs everything before it

The user's pointer to `ashalliants/ninfer-3090` uncovered an **entire independent lineage** of consumer-GPU inference engines that none of the ten previous ecosystem studies touched. This is not a fork galaxy of vllm/sglang/llama.cpp — it is a separate engineering tradition (Neroued/ninfer → infernix, ninfer-3090, capy-flash, ninfer-offload, …) that is:

1. **Native Windows-first** — the only ecosystem in the world with production WDDM engineering (pin-room limits, commit charge, TDR-aware kernel waits, DXGI budget queries, sysmem-fallback watches).
2. **Measured on our exact GPU class** — upstream corpus is RTX 5090 `sm_120a`; PCIe 5.0 x8/x16 link measurements published.
3. **The only ecosystem with a production, measured SSD expert tier** — infernix's Flash-Next design streams experts *in place* from the artifact file through a priority-classed Windows IOCP read queue, with decode measured at **177–192 tok/s across every residency configuration** on a 122B-class MoE. This is the existence proof for tensorhive's entire architecture — at 100× our current speed, on our GPU.
4. **The only ecosystem with production CPU-expert execution of GGUF K-quants** — capy-flash/ninfer-offload compute IQ2_S/IQ3_S/IQ4_XS/Q2_0 experts on AVX2/AVX-512 bit-exactly against the GPU, at DRAM-roofline rates.
5. **The deepest measurement culture found anywhere** — infernix `RESEARCH_NOTES.md` (786 lines of built-measured-rejected candidates), ninfer-3090's honest failure log of adaptive speculation, pre-registered KL acceptance criteria, ABBA ordering as law.

## Ecosystem map (verified)

- **Neroued/ninfer** (3,636★, 836 forks) — upstream, RTX 5090 sm_120a, Linux-first. Full expert-cache architecture (fixed region + ping-pong streaming windows, host-RAM sourced), speculation cost model with MoE-unique-expert saturation.
- **wallawalla47/infernix** (371★) — "grew from NInfer", the engineering-depth leader: **the SSD expert tier**, RESEARCH_NOTES.md, hybrid prefix cache with SSD tier, idle-time prefill. Apache-2.0 — code adaptable with attribution.
- **Don-Chad/ninfer-3090 ≡ ashalliants/ninfer-3090** (548★/140★, same project — PRs flow ashalliants→Don-Chad) — the Windows+RTX 3090 production fork; measurement culture capital.
- **ValerioDolci/capy-flash** (202★) — ex-ninfer-tp2: CPU-expert offload production leader, 2×16GB tensor parallelism without P2P, KV-in-RAM/disk tiers, `--spec auto`.
- **star1872/ninfer-offload** — smaller but decisive: the dynamic expert cache experiment (doc 03).
- **headpiece747/ninfer-5090-windows** (96★), **igorls/ninfer** (NInfer Workstation) — Windows ports for our exact GPU; IOCP read queue, WDDM commit analysis, QUASAR QAT weights.
- Scanned and set aside: geoffwatts/drcain1/dollarwong V100 forks (sm_70-specific), toddballinger-5080/ruwwww-5060ti/lkarlslund (device ports), MirkoCovizzi-rtx5090-mobile (nvfp4 kernel details despite the name — desktop), wamansou/lynx-gt tp2 (tensor-parallel variants subsumed by capy-flash), dylanbrodiefafard (test infrastructure near upstream), cometkim/knoopx/co-l (minor). ninfer-fusion-kvmem (622★) and melis2023/ninfer-kvmem-actkv (119★) — KV-memory experiments, worth a targeted look only if KV tiering becomes the bottleneck.

## Documents

| # | Doc | Content | Priority |
|---|---|---|---|
| 01 | windows-io-verbatim | The steal-verbatim Windows I/O layer: overlapped polling ring, IOCP DirectReadQueue with priority classes, scratch files, the mmap+NO_BUFFERING coherency tax, quota-error retry protocol | A — foundation |
| 02 | ssd-expert-tier | infernix's Flash-Next SSD expert tier: the complete measured architecture for experts-on-disk, incl. RAM ledger, pinned/unpinned economics, refill-from-artifact, demand-on-CPU | A — core architecture |
| 03 | expert-cache-policy | Cross-ecosystem synthesis of expert cache policy: decayed frequency + admission economics (measured +34–57%), LFRU+aging, shadows-first eviction, conversation-following, expert-state persistence | A |
| 04 | cpu-expert-lane | Production CPU expert execution: weight-major executor, exact GGUF kernels, miss-split cost model, memory-bandwidth arithmetic, threading pitfalls | A (miss tolerance) |
| 05 | speculation-reckoning | The adaptive-depth controversy finally resolved; corpus-acceptance trap (326→156); n-gram copy drafting +42–76%; lattice trees; MoE-aware cost features | B |
| 06 | measurement-and-negative-results | infernix RESEARCH_NOTES dead-end catalog, WDDM trap catalog, the measurement-honesty constitution | A — before any implementation |

## How this study reorders the program — again, and finally

The ktransformers study promoted frequency placement and the MESH/GEC hybrid. The NInfer ecosystem **validates that ordering with production measurements** and adds three corrections:

1. **Measure first — now non-negotiable and better specified.** Every engine here that skipped measurement regretted it in writing. Our harness gains concrete requirements: per-round cost tables, routing-trace recording in their formats, physical-bound sanity checks, ABBA discipline (doc 06).
2. **The Windows I/O layer is now a solved problem — copy, don't design** (doc 01). The two competing completion disciplines (poll ring vs IOCP) are both production-proven; the choice is mapped. The mmap+direct coherency tax explains our own NO_BUFFERING negative result.
3. **The SSD expert tier design question is answered** (doc 02): no spill file, read in place, eviction = discard, demand-on-CPU, refill-from-artifact, priority-classed queue. What remains for tensorhive is *porting* this architecture to Rust + GGUF Q2_K layout, not inventing one.
4. **Frequency/decay placement is confirmed by independent measurement** (doc 03): star1872's decayed-frequency dynamic slots +34–57% over static *with bounded copy traffic* — and LRU's higher hit rate **lost** because copies cost more than they save. Hit rate is not the objective; bytes×hit-value − copy-cost is.
5. **CPU expert lane is promoted from miss-tolerance to first-class citizen** (doc 04): in infernix the CPU lane is *the* demand path for SSD-resident experts specifically so the read overlaps all GPU work. capy-flash proves GGUF K-quants compute bit-exact on CPU at DRAM roofline.
6. **Speculation: final answer** (doc 05): fixed-depth per workload class + measured-cost drafter choice + n-gram copy drafting. Adaptive *depth* is dead (three independent negative measurements); adaptive *drafter on/off + choice* is alive (two independent positive measurements). MoE-aware union-expert cost features exist upstream and validate our `cost(k)` formula.
