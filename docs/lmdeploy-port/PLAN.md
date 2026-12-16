# lmdeploy Fork Study — Implementation Plan for tensorhive

Source data: `D:/infer_research/lmdeploy_forks/` (forks_db: 850 records; compare scan: 98 resolved, 13 ahead; 12 diffs; oliveagle deep-dive agent). Upstream clone recon for block-trie routed-experts and weight loader.

## Ecosystem verdict

**Small ecosystem, one significant fork.** 850 forks, only 13 ahead, and most of those are docker/build infra or ancient noise (AbbasNS +117 is a years-old tree; littlegy is CI workflows). lvhan028/irexyc/AllentDan are upstream maintainers — their branches land upstream anyway. The single significant independent development is **oliveagle/lmdeploy (+2140 commits)**: a hard fork with a Rust inference server wrapping TurboMind via a hand-written C API, extensive DFlash speculative-decoding work (ultimately reverted), TurboQuant KV experiments, and unusually honest performance-analysis documentation.

Upstream lmdeploy itself is a competent datacenter engine (PyTorch backend + TurboMind C++), with upstream Windows build support (`builder/windows/`) — but **no disk streaming, no weight offload, no weightless speculation anywhere**. All proposers are model-based (eagle/eagle3/MTP/dflash/dspark). Confirms again: tensorhive's disk-bound consumer niche is untouched.

## Documents

| # | Doc | Content | Phase |
|---|---|---|---|
| 01 | rust-ffi-server-lessons | oliveagle's Rust-server engineering: C API design, request pools, non-blocking callbacks, event-sync deferral, zero-copy tokenizer — directly applicable since tensorhive is Rust | A (cheap, immediate) |
| 02 | dflash-rollback-verdict | Multi-week model-based speculation integration shipped zero measured speedup and was fully reverted — the strongest negative result for model-based drafting on our class of problem | reference |
| 03 | measurement-discipline | Their contradictory-benchmarks postmortem as our measurement-harness requirements | A (before any optimization claims) |
| 04 | routed-experts-replay | Upstream lmdeploy's prefix-trie routed-expert caching — routing decisions as first-class cached artifacts, replayed on prefix hits | C (with prompt-cache tier) |

## How this study changes the program

1. **Reinforces weightless drafting for the fifth independent time** — and adds the strongest evidence: a serious multi-week attempt at model-based drafting (DFlash, C++ integration, trained draft head available!) ended in full rollback with zero measured speedup. Their failure modes (verify ran but accepted tokens never wired into output; phase-discriminator confusion) are exactly what the verify-parity harness (exl3-port/04) is designed to catch first.
2. **Adds Rust-specific implementation lessons** no other study could provide (all other engines are Python/C++): FFI boundary design, where syncs hide, non-blocking completion plumbing, preallocation discipline. tensorhive is pure Rust — these transfer at zero translation cost.
3. **Measurement discipline warnings arrive at exactly the right time**: we are about to start the implementation program where every optimization claim needs defensible numbers. Their weeks of contradictory benchmarks (12,614 tok/s "verified" as actually 5,936; identical numbers copy-pasted between Rust and Python result sets) are the cautionary template.
4. Upstream routed-expert replay validates a future tensorhive feature: when we build the SSD prompt-cache tier (mlxlm-port/03), attach per-block routing decisions — a repeated agentic prefix then yields a **zero-cost perfect expert prefetch list**.

## Position in the six-study program

No reordering. Measure-first (trtllm-port/02) still gates everything; SSD prefetch lookahead (sglang-port/02) remains the biggest win; paged-experts (sglang-port/01) the architecture; weightless speculation (trtllm-port/01 + vllm-port/01) the second lever. lmdeploy contributes implementation craft for the Rust pieces and the measurement harness that must exist before any of it.
