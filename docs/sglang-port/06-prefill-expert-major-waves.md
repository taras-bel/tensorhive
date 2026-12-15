# 06 — Expert-major prefill waves

Source: htsglang `SGLANG_MOE_OFFLOAD_WAVE_ORDER=expert` (measured). Converges with upstream paged_experts wave design and EB+ phase separation (vllm study).

## The problem

Chunked prefill processes many tokens per step. Naive token-major execution: each wave of tokens routes to its own expert subset — the same cold expert can be fetched multiple times per chunk, or worse, evicted and re-fetched within one chunk. htsglang measured the pathology: a 6601-token prefill chunk had to be aborted after 55 minutes (H2D traffic 3.09 GiB/layer/chunk at f=0.25 residency).

## The mechanism

Reorder prefill execution expert-major instead of token-major:
- Group the chunk's tokens by routed expert: `(token, k-slot)` pairs become pseudo-tokens with top_k=1
- Each distinct expert is fetched ONCE per chunk (or zero times if resident)
- All tokens routed to that expert compute against the single fetch into a `[T, top_k, H]` buffer
- Single reduction at the end merges per-token top-k outputs

## Measured (35B-A3B-AWQ, resident fraction 0.25, eager)

| Workload | Before | After |
|---|---|---|
| 331-token chunk | 9.37s | **1.27s** |
| H2D per layer per chunk | 3.09 GiB | **0.19 GiB** |
| 6601-token chunk | 55-min abort | **3.38s** |

## tensorhive application

Current state: batch prefill is on-by-default (TENSORHIVE escape flags exist) — but the expert fetch path is presumably still demand-driven per wave of tokens. For Mixtral top-2 of 8 experts, a chunk of 256+ tokens will touch essentially ALL 8 experts per layer — so prefill inherently reads the full expert stack once per layer per chunk regardless of ordering. The optimization then is:
1. **Read each expert exactly once per layer per chunk** — dedupe fetches across the whole chunk (larger scope than decode-time dedup)
2. **Sequential layer-streaming**: prefill reads are predictable with certainty (not prediction — all experts WILL be needed), so prefetch can be perfect: start layer i+1's expert reads while layer i computes. This is free lookahead with 100% hit rate — no oracle needed!
3. Phase separation (EB+/vllm): prefill chunks and decode steps compete for the same disk — batch prefill work into contiguous phases rather than interleaving

Note the synergy with doc 02: prefill-time prefetch is exact (certainty), decode-time prefetch is probabilistic (router lookahead). Implement the prefill case first — it's strictly easier and validates the machinery.

## Validation

- Measure current prefill expert re-read count per chunk (extend MOE_PROF); expect significant redundancy in the current implementation
- Target: prefill expert bytes per chunk ≈ full expert working set × layers touched, read exactly once — at 5-6.5 GB/s that's the floor; measure how close we get
- Decode regression guard: prefill reorganization must not slow the decode path (separate code paths is fine)
