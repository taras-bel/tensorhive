# squish study — compact report (single-file: thin transfer value)

Source: `konjoai/squish` (20★, BUSL-1.1 license — ideas/measurements only, no code copying), clone at `/tmp/squish`. Point study, not a fork-ecosystem scan.

## Scope verdict

squish is a well-executed **small-model** (1.5B–8B) product for Apple Silicon: its headline wins are (a) convert-once weight caches that mmap directly into MLX's runtime layout (cold load 54× faster), and (b) prompt/KV caching making repeated-prompt responses 9.8× faster. On unique cold prompts its TTFT is parity with Ollama (800 vs 812 ms) — **the speed is caching, not inference**. Nothing here addresses giant-MoE disk streaming: their models fit in unified memory by design. Python+MLX, Apple-only, BUSL-licensed. Transfer value is thin but nonzero.

## The one experiment that mattered: entropy-coding the weight tier is DEAD for Q2_K

squish's load-time compression rests on a measured insight: *INT8 quantized weights carry ~4.5 bits/value of Shannon entropy in 8-bit storage* — zstd-3 recovers 30–40% of the bytes at >2 GB/s decode. If that transferred to us, disk traffic per expert could drop by a third — a direct hit on our bottleneck.

Measured on our actual model file (`dolphin-2.9.2-mixtral-8x22b-Q2_K`, 3×16 MB windows at spread offsets in both shards):

```
shard 1 (42.7 GB): zstd-3 ratio 0.976
shard 2 (9.4 GB):  zstd-3 ratio 0.978
```

**Q2_K is already at its entropy floor — 2.2% compressible, noise-level.** Theory agrees: 2–3 bit codes store close to their information content; squish's slack exists only because INT8 spends 8 bits on 4.5 bits of entropy. Permanent negative result, measured in one minute on the real artifact: **no entropy-coding layer for expert weights, ever** — disk bytes cannot be compressed away. (The same logic kills any "compress the spill tier" idea for Q2_K; KV and recurrent *state* are different — infernix's fp32_row_codec gets 11.9% there because FP32 state is mantissa-heavy.)

## What transfers

1. **Convert-once cache architecture — 4th independent validation** (vproxy hugepage cache, modular repacked slots, ninfer `.ninfer` artifacts, now squish tiers): the storage format should *be* the runtime format; conversion cost paid once, never per-load. For tensorhive this reinforces the converted-weight-cache plan (kt-06) — with the infernix amendment: conversion is only worth it if the converted layout *improves access* (extent packing, alignment, index); the bytes themselves don't shrink.
2. **KV delta compression** (`squish/kv/delta.py`, the one genuinely fresh idea): in agentic loops the KV state mutates only in a small suffix between snapshots — persist `base_len + appended keys/values` deltas instead of full snapshots. Applies to our future SSD prompt-cache tier (lmdeploy-04/mlxlm-03 lineage): chained deltas cut write volume roughly proportionally to the unchanged prefix fraction. Fits naturally with content-addressed blocks (capy-flash) — unchanged blocks need no writes at all, which is the stronger design; deltas matter only for the mutable tail.
3. **K8V4 validation methodology note**: keys INT8 / values INT4 asymmetric KV quantization justified by *measured* sensitivity difference (values tolerate 4 bits, keys don't) — validated by quantize→restore→greedy-decode match length. Same K8V4 name appears in the ninfer ecosystem — convergent practice. When tensorhive picks a KV format: asymmetric allocation, validated by infernix's pre-registered KL gates (stronger methodology — use theirs).
4. **The double-buffer citation chain**: their `weight_decompress_stream` implements LLM-in-a-flash overlap — decompress on background threads while compute consumes. Already in our design from the Apple paper directly; no new mechanics.

## What we deliberately do not take

- **The tiered weight-cache chain** (Tier0b INT4 shards → Tier1 MLX-layout safetensors → Tier2 npy mmap): solves "parse-and-materialize is slow" — a problem tensorhive doesn't have (we read exact bytes in place; our load path is already zero-parse).
- **mmap-everything**: correct on macOS/unified memory, contradicts the Windows coherency-tax evidence (ninfer-01): no `MapViewOfFile` on files we also read unbuffered.
- **Python daemon architecture** — irrelevant to our Rust implementation.
- **INT3/INT2 weight quantization experiments**: their accuracy gates are for 7B dense models on Metal; our quantization is fixed by the GGUF artifact (Q2_K) — not our decision to make.

## Program impact

None on ordering. One permanent negative result banked (entropy coding dead for Q2_K, measured). One idea queued for the prompt-cache tier design (delta persistence). Total implementation surface added: zero — the correct outcome for a scope-mismatched study, and cheaper to learn now than after building anything.
