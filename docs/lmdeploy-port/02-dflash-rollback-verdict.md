# 02 — DFlash Rollback: the strongest negative result for model-based drafting

## Source

oliveagle fork's DFlash arc, reconstructed from `DFLASH_PERFORMANCE_ISSUE.md`, `DFLASH_PERFORMANCE_NOTES.md`, `DFLASH_DEBUG_SUMMARY.md`, `docs/dflash_cleanup_summary_20260601.md`, `TURBOMIND_DFLASH_STATUS.md`, and benchmark scripts.

## What DFlash is

Block-diffusion drafting: a small non-causal draft model (5 layers) conditioned on intermediate hidden states of the target (`target_layer_ids=[1,10,19,28,37]`), sharing the target's embedding and lm_head. Q comes from noise, K/V from concat[target_features, noise]; generates a block of draft tokens in one shot, tree-verified. Reference implementation (lucebox/ggml, Qwen3.5-27B Q4_K_M on RTX 3090) reportedly reaches 129 tok/s with DDTree verify budget 22. Claims of "60-80% accept rate, 1.7-2×" circulated as *targets*.

## The measured arc — a multi-week integration that shipped zero speedup

1. Initial C++ TurboMind integration: **39.24 tok/s with DFlash vs 45 tok/s baseline — speculation made it SLOWER** (`DFLASH_PERFORMANCE_ISSUE.md:5`).
2. Root cause hunt: `phase==0` guard meant drafting only ran during prefill, never decode; `phase` is an async-pipeline stage, not a prefill/decode discriminator (the correct one was `global_token_num`). Fixed via stored-draft design; expected 1.3-1.7× — **never verified**.
3. PyTorch-backend integration: benchmark scripts collected acceptance as `N/A` stubs; end-to-end never benchmarked.
4. Additional blockers: Qwen3.5 linear attention blocks spec decoding entirely; V100 lacked bf16/TileLang.
5. Final act (`dflash_cleanup_summary_20260601.md`): the C++ merge "left the codebase inconsistent" and was **fully reverted — all DFlash C++ files deleted**. Net result of the multi-week effort: zero measured speedup in production code.

## Why this is the decisive evidence for tensorhive

Across six ecosystem studies, the case against model-based drafting on our problem class has been accumulating:

- vllm/jsboige: draft-model weight reads thrash the cache — economics only work weightless
- sglang/SSSD: EAGLE-3 was 0.80× (slower than baseline) on repetitive workloads where retrieval wins
- exl3/ornith: loud claims retracted; honest end state 1.25× with verify-parity hazards
- mlxlm: independent confirm that wide verify windows regress on sparse MoE (block6 = 17 tok/s vs block2 = 32)
- **lmdeploy/oliveagle: even with a trained draft head available and weeks of C++ integration work by a competent engineer, the result was a full rollback**

And for tensorhive specifically, a draft model is impossible in principle: no DFlash/EAGLE/MTP head exists for Mixtral/dolphin GGUF, training one is out of scope, and any draft model's weight reads would compete with expert streaming for the same NVMe bandwidth that is our bottleneck. The only viable proposer is weightless retrieval (ngram/suffix automaton) — CPU-only, zero weight traffic. This is now confirmed by five independent lines of evidence; treat it as settled.

## Their failure modes — checklist for our speculation implementation

These are the exact bugs/design-errors that killed their integration; our verify-parity harness (exl3-port/04) must test for each:

1. **Verify ran but accepted tokens were never wired into the output stream** — end-to-end acceptance telemetry from day one (trtllm-port/01 accept_stats), not stubbed `N/A`.
2. **Wrong phase discriminator** — draft/verify decision keyed on an async-pipeline stage rather than the actual decode state. Ours: the speculation controller must key on measured expert-traffic economics, not on structural assumptions about the loop.
3. **Acceptance never instrumented before integration** — they built the machinery first and the measurement never caught up. Ours: offline replay measurement (trtllm-port/01 validation step 1) precedes any integration.
4. **Integration consistency** — a half-merged C++ implementation degraded the whole codebase until reverted. Ours: speculation lives behind a runtime flag with a forced-off A/B path permanently available.

## Effort

Zero — this is a reference document. Its action items are already embedded in trtllm-port/01 and exl3-port/04.
