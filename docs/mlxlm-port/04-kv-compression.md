# 04 — KV compression measured tables (DEFERRED — reference only)

**Value: LOW now (KV ≈ 224MB at 8k), HIGH at long context | Deferred like exl3-port 08**

Two independent measured implementations in this corpus, converging with echowarp's int4
attention (exl3-port 08) and the TurboQuant lineage from the first research round.

## guillaume — TurboQuant/PolarQuant (`models/turboquant.py`, 2314 lines)

Data-oblivious random rotation (dense QR-of-Gaussian / 3×3 rotor blocks / quaternion)
then Lloyd-Max scalar quantization per coordinate at 2-4 bits, optional QJL residual.

Measured on M3 Max (`Turboquant.md` — honest table):

| Config | Result |
|---|---|
| K=3/V=4, QJL off (sweet spot) | KV 432→108MB (14B/2048ctx), 356→232MB (35B/16k); **exact greedy match 16/16 and 50/50 tokens**; speed parity or better |
| 32k context | 9.12 vs 8.76 tok/s native — slightly faster |
| SmolLM3 caveat | 74.6 vs 89.9 — rotation overhead can EAT the win on small models |

Rules: calibration-free; keep edge layers (first/last few) FP16; rotation cost must be
fused into the attention path or it eats the win.

## shivam — asymmetric K8/V4

K at 8-bit (precision-sensitive dot product), V at 4-bit (tolerant softmax-weighted sum),
group sizes (64,32), boundary layers K8V8: ~30% KV savings. Simpler than rotation —
no quality harness published but KIVI-cited.

## benjamin — SnapKV eviction (orthogonal: fewer tokens, not fewer bits)

Score each K position by attention from the last obs_window queries post-RoPE; keep
top_k + sinks + recent window; physically drop the rest. Measured: **Qwen3-Next 95k ctx →
1.31× end-to-end, 3/3 retrieval pass** at top_k=4096, n_sink=128, n_window=512.

## nitky — NSA-style compressed KV indexer (furthest out)

Windowed pooling cache + learned compressor + top-k block selection — requires trained
compressor weights, not retrofittable to Mixtral. The mask primitive
`pool_idx < query_pos // ratio` and the pooled-remainder buffer machinery are documented
for any future sparse-KV design.

## tensorhive decision framework

Trigger: context target > 32k or multi-session KV residency. Then:
1. First: asymmetric K8/V4 (simple, no rotation cost) — measure greedy equivalence
2. Then: rotation+Lloyd-Max at K3/V4 if more needed — fuse rotation into attention kernel
3. Long-retrieval workloads: SnapKV-style eviction ON TOP — compresses attention compute
   too, not just memory
4. echowarp's int4-per-token-head format (exl3 08) if serving many concurrent sessions —
   the most measured but highest effort

Do not implement any of this at current context lengths — KV is 3% of memory pressure;
the expert working set is 97%.
