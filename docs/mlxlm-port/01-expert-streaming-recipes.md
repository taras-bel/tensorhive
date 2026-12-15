# 01 — Expert streaming: the measured integrated playbook

**Value: HIGH — validates and calibrates strata-port 01/02/03 | Phase: cross-cutting**

The Mac ecosystem solved "MoE doesn't fit memory" three independent times with measured
results. This doc consolidates their recipes and the ipsupport reference implementation,
then maps them onto tensorhive's architecture.

## The three prior arts (phrz `docs/EXPERT-STREAMING.md` — measured survey)

### SwiftLM `--stream-experts` — the headline recipe

- Cross-projection batching: collapse ~1400 per-expert calls → ~48/token
- **Concurrent NVMe prefetch at queue depth 24**
- **Speculative prefetch of next token's experts during current-token compute: ~70% hit rate**
- Persistent GPU buffers
- Result: **0.58 → 5.9 tok/s on Qwen3.5-122B/64GB** — a machine of exactly our class

tensorhive translation: their "speculative next-token prefetch" at 70% hit is much better
than our measured statistical predictability (38.7%) — because it exploits momentum within
a generation (expert sequences repeat across adjacent tokens), not global frequency. This
is a cheaper oracle than RouterLookahead (strata 01) and they compose: use recency-momentum
first, lookahead router second.

### FlashMoE (arXiv:2601.17063)

- **Cache REPLACEMENT is where the wins are**: adaptive policy blending recency + frequency
  beats LRU/LFU by up to **51% hit rate, 2.6× end-to-end**
- "A couple of counters per expert, cheap"

tensorhive translation: upgrade `tier.rs` heat tracking to `score = α·recency + β·frequency`
with decay — merges cleanly with exl3-port 02 (decode-phase-weighted histograms). The two
are complementary dimensions: phase-weighting decides what to count; recency-frequency
decides how to evict.

### mlx-moe

- Lazy materialization of router-selected experts; capacity auto-sized from free RAM
- **Precomputed expert profiles pin "universal" experts permanently** — without pinning,
  quality degrades after ~300 tokens as hot experts churn
- 46GB model on 32GB Macs at 6-23 tok/s

tensorhive translation: for Mixtral 8-expert layers, some experts are near-universal
(measure: expert frequency per layer). Pinning the top-1 universal expert per layer costs
56 slots total (8.4GB at 150MB triple) and removes the churn tail.

## The ipsupport reference implementation (`mlx_lm/expert_offload.py`, 284 lines)

The cleanest minimal design — read it fully in `D:/infer_research/mlxlm_forks/repos/ipsupport/`.
What to adopt vs exceed:

| Decision | Theirs | tensorhive verdict |
|---|---|---|
| Reader pool | 8 threads, fd-per-file pread | adopt count; we already have positioned reads |
| Page cache | `F_NOCACHE` deliberate bypass — "routed-expert reads are effectively random and would thrash the cache" | **conflicts with our measured negative** — see below |
| Eviction | per-layer LRU, `share` fraction | too simple — use global byte budget + pinning + recency-frequency |
| Scan resistance | bulk prompt insert only `if len(used) <= capacity` | **adopt verbatim — one line** |
| Decode/prompt split | ≤4 tokens per-expert GEMV; larger gather-GEMM on stacked used experts | adopt — matches our tiled-vs-GEMV split |
| Prefetch | **NONE — synchronous blocking reads inside forward** | this is their gap and our edge: parallel reads (+35% already) + lookahead |
| Dedup | `(token,expert)` pairs deduped in decode loop | adopt — trivial |

### The F_NOCACHE reconciliation (final word on the cache-bypass question)

Three data points: tensorhive NO_BUFFERING measured **worse**; danielusg DONTNEED measured
**better**; ipsupport F_NOCACHE chosen deliberately. Resolution: ipsupport's `share` keeps
a *large fixed fraction* resident and their LRU is the only cache — the OS cache can only
duplicate. tensorhive's RAM tier is small (~10GB of 45GB working set) so the OS cache was
serving as a genuine second tier. **The bypass decision is a function of managed-tier
coverage**: coverage ≥70% → bypass; coverage low → keep cache. As our tiering improves
(strata 05), re-evaluate. Add telemetry: cache-hit inference by read completion latency
(exl3-port 07) so the decision is measured, not philosophical.

## Negative-result calibration (adurham)

- **Slot-bound vs byte-bound**: on Metal, expert dedup was 1.6-2.1× SLOWER because the
  kernel was slot-count-bound not bandwidth-bound. tensorhive is the opposite (bytes
  dominate) — dedup IS right for us. Lesson: measure which regime before optimizing.
- Honest expectation (phrz survey): single-request decode on >200GB models lands
  "low-to-mid single digits tok/s — SSD latency is the floor". Our 52GB model has more
  headroom than that, but the floor is real: **the ceiling math must include queue depth
  × latency, not just bandwidth**.

## Action items

- [ ] Recency-frequency eviction score in tier.rs (merge with exl3 02 phase histograms)
- [ ] Scan-resistant insertion rule for prefill bulk reads (one line)
- [ ] Universal-expert pinning: measure per-layer frequency concentration first
- [ ] Next-token momentum prefetch (cheap oracle): expert set of token T strongly predicts
  token T+1 — validate on trace data; compare 70% claim vs our 38.7% static measurement
- [ ] Queue depth calibration: our parallel reads currently ~4-8 deep; SwiftLM uses 24 —
  measure NVMe bandwidth vs depth curve on this machine
