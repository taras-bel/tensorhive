# 01 — Suffix/ngram/context-lookup drafter: speculation without a draft model

## Why this document exists

Three independent fork studies converge: speculative decoding is the largest remaining throughput lever for tensorhive (potentially 2-4× decode), and the choice of drafter is dominated by one constraint unique to disk-bound MoE: **a draft model has its own weight reads, which would thrash the same expert cache/disk bandwidth the verify pass depends on**. The winning class is weightless drafting: ngram / suffix-automaton / context-lookup proposers whose cost is pure CPU on tiny token arrays.

## Evidence

**jsboige/myia_vllm DFlash2+lookup (measured, RTX 4090-class 24GB, Qwen3.8-27B)**:
- `VLLM_DFLASH2_LOOKUP=1`: 7 drafted + 8 context-retrieved tokens per step (k=15), one verify pass
- Quote/copy (verbatim reproduction) workload: **374 tok/s vs 50.3 baseline = 7.4×**, byte-exact output; position-0 acceptance ≈ 80%
- Concurrency ladder vs stock: **+59% @N=2, +41% @N=4, +24% @N=8, parity @N=1** (dense model, compute-bound at N=1 — for us the verify cost is dominated by disk reads which dedupe across rows, so N=1 should see the win too), collapse −46% @N=16
- int8 KV verify attention (`spec-decode-int8-kv.patch`) helps long context; KV quality "decays hard past 25k (-34%)"

**5060ti cluster (measured)**: acceptance length 3.4–6.9 tokens depending on content (3.5-4.4 mixed, 6.2-6.9 repetitive). Depth is workload-dependent — adaptive mandatory (see 03).

**mlxlm study convergence**: prompt-lookup is the free first step; meow/avlp12 controllers optimize E[tokens]/cost.

**exl3/ornith convergence**: wide verify windows lose when they page disjoint experts — but with weightless drafting and row-dedup expert reads, the calculus favors moderate depths (4-8).

## Upstream vLLM SuffixSpeculator anatomy (`v1/worker/gpu/spec_decode/suffix/speculator.py`)

Complete design, all CPU-implementable in Rust (token arrays are tiny — no GPU needed):

1. **Self-history scan**: walk each earlier position backward comparing to the request's token tail, up to `max_tree_depth`; score = `match_len * (L+1) + pos` — longest match wins, rightmost/newest on ties.
2. **Cross-request corpus**: finished responses appended to a ring buffer, separated by −1 sentinel.
3. **Hash index**: golden-ratio multiplicative hash of the last 4 and last 2 tokens → buckets with 8 slots each, entries `(doc_seq<<32)|corpus_pos` via atomic_max (newest wins).
4. **Corpus drafting**: verify each candidate slot against tail (collision-tolerant), extend to longest match; then **frequency voting** — at each position all still-alive candidates vote for the next token (ties → newest); chain scored by telescoping vote counts as exact integer fractions.
5. **Acceptance statistics without logits**: bucketed by (source: self/corpus) × (9 match-length buckets) × (K positions); Laplace-smoothed `(accepted+1)/(observed+2)`; counts halved every 1024 steps for drift adaptation. These feed the adaptive-depth controller (doc 03) for free.

**Upstream NgramGPUSpeculator** (simpler fallback): for each n in [MIN_N, MAX_N] find positions where tokens[pos..pos+n) == tail's last n; longest-then-rightmost wins; draft = the K tokens following the match. In Rust at batch=1: a hash-map keyed on n-grams of context — simpler and faster than the GPU kernel.

## Design for tensorhive

```
Context tokens (Vec<u32>)
   ├── self-suffix scan: longest match of tail in own history
   ├── corpus ring: cross-session/cross-request matches (optional phase 2)
   └── proposer output: up to K draft tokens + per-position confidence class
         (match-length bucket, source)
Verify: standard batch forward of K rows
   └── expert reads DEDUPED across rows (exl3/danielusg: same-expert rows cost ~181µs vs 524µs disjoint)
```

Key tensorhive-specific rules:
1. **No draft model, ever**, unless it's a tiny dense model fully resident in RAM/VRAM whose cost is provably < saved disk traffic. Ngram/suffix drafting is free.
2. **Verify-batch expert dedup is the whole game**: the verify forward of K rows must load each touched expert once and reuse across rows. This is a batching requirement on the expert pager (doc 02), not just the GEMM.
3. **Rollback-by-carry** (mlxlm/avlp12): rejected draft tokens' KV is carried into the next verify rather than naive replay — naive replay measured 0.4× of plain decode (WORSE than nothing).
4. **Verify-parity harness first** (exl3-port 04): batched verify is numerically different from autoregressive decode (kernel selection by row count, reduction order, router near-ties). Build forced-proposal oracle comparison before enabling anything.
5. Content matters: repetitive/agentic workloads (code, JSON, tool output copying — exactly what agentic coding sessions produce!) have the highest acceptance. This workload match makes prompt-lookup especially valuable for tensorhive's use case.

## Failure modes recorded in forks

- MTP on third-party quantized checkpoints fails on quantized draft-linears (vllm#58807-class) — irrelevant since we don't use MTP.
- int8/fp8 KV decay past 25k context hurts verify quality — prefer higher-precision KV for verify paths.
- Over-deep fixed windows lose on mixed content (5060ti: depth 7 loses −3.8% on mixed) — must be adaptive (doc 03).

## Implementation outline (Rust)

1. `src/spec/ngram_index.rs`: hash-map n-gram index over context (n=2..6), incremental update per emitted token. ~150 lines.
2. `src/spec/propose.rs`: longest-match scan + draft extraction + confidence class. ~100 lines.
3. `src/spec/corpus.rs` (phase 2): ring buffer + 2/4-token golden-ratio hash + frequency voting. ~200 lines.
4. `src/spec/stats.rs`: acceptance buckets (source × matchlen-bucket × position), Laplace smoothing, halving. ~80 lines.
5. Integration: decode loop proposes K, verify batch of K+1 rows through the standard forward path with expert-dedup; acceptance by greedy/exact comparison (sampling-aware later).

## Validation

- Verify-parity harness: forced-proposal oracle, per-position KL/argmax agreement vs autoregressive baseline (exl3-port 04 methodology). Noise floor KL ~1e-7 for 2-row; expect ~1e-3 for 16-row — decide acceptance budget.
- Acceptance length by workload class: measure on real agentic sessions (expect 3-6 on code/JSON, 1.5-2.5 on prose).
- End-to-end: tok/s at batch=1 vs baseline 0.75-0.85. Target: 1.5-2.5× on repetitive-heavy workloads, no regression on prose.
