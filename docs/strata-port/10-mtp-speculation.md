# 10 — MTP speculative decoding (large, separate project)

## Source

- mtp fork (phosphorhouse): `terminal/tools/qwen4_mtp_rt.py` — complete
  recipe for grafting an arbitrary nextn/MTP head onto a runtime: tensor
  mapping documented (eh_proj column-split, hc_head mixers, expert
  interleaving, requant paths)
- upstream `engine/src/core/mtp.cpp` + `src/spec/controller.cpp` — measured
  2.4-3.2 tokens/verify-pass average; controller ~75 lines of portable cost
  model: `step_ms(k)` = dense + expert-miss-cost(U(n), hit_rate) + sync +
  draft cost; expected tokens E(n) = Σ cumulative per-position acceptance,
  EMA-learned per session; min_gain gate
- tree-8 verification with confidence-bucketed calibration + back-off
  controller (fall back P steps, doubling to 256, re-probe)
- draft-vocab subset: acceptance 0.63 → 0.82, frees ~160 MiB VRAM
- measured dead ends: forced wide windows T=8 lose (32.7 vs 45-47 tok/s);
  adaptive window is mandatory
- sm_120 measurement: --spec 4 decode +14-16% on RTX PRO 5000

## Strategic position for tensorhive

This is the ONLY remaining lever with 2-3× decode potential, because it
reduces the number of sequential expert-loading passes per output token.
Even with disk-bound experts: if a verify window of K tokens loads each
expert ONCE for K tokens instead of K times, disk bytes per token drop ~K×.
**Speculation is not just compute amortization for us — it is disk-traffic
amortization.** This changes the priority: for disk-bound MoE, speculative
verify is worth MORE than for compute-bound setups.

BUT: Mixtral has no MTP head. Options:
1. Flash-Next (177B, weights already downloaded 66 GB) — has native MTP.
   Separate model project; validates the machinery on a much bigger model.
2. Train/graft an MTP head for Mixtral — research project, weeks.
3. Prompt-lookup/suffix drafting — dead per industry consensus for general
   text, but measured +11-18% on file rewrites/agent edits (repetitive).
   Cheap to keep for those workloads.

## If undertaken — implementation shape

1. Verify-window machinery: engine already has batch prefill; a verify pass
   is a small batch with causal mask over draft positions. The tiled GEMM
   already handles batches — reuse.
2. Draft model integration: MTP head runs its own miniature forward per
   draft step (they use CUDA-graph captured steps, ~432-816 MiB VRAM).
3. Controller port: spec/controller.cpp cost model — ~75 lines, portable
   almost verbatim; EMA acceptance learning per position.
4. KV rollback: positional rollback on rejection — conversation checkpoint
   machinery (lamina: fixed-size state snapshots make rollback cheap).
5. Expert caching interaction: verify windows change expert reuse economics
   completely — one expert load serves K tokens. Lookahead (doc 01) becomes
   even more valuable because its predictions cover whole windows.

## Decision gate

Do not start before phases 1-3 of PLAN.md land and are measured. The
interaction (windows × disk amortization) means the measurements from other
engines (compute-bound) do NOT predict our benefit — we should re-derive
expectations after the I/O pipeline is fixed. Re-evaluate then.

## Effort

Large: days-weeks. Treat as separate project with Flash-Next validation.
