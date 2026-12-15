# 02 — Decode-phase-weighted expert placement

**Value: HIGH | Effort: LOW | Phase B**

The single cheapest high-value finding of the exl3 research: **which experts you keep
resident should be decided by decode-phase access patterns, not aggregate frequency** —
and the decision should use decay-weighted hit counts, per-layer quotas, and persist
across runs.

## Sources

- danielusg `FORK.md:1330-1469` — dual histograms, `EXL3_MOE_HIST_PREFILL_WEIGHT`:
  VRAM-hit for generation 0.843→**0.945**, decode 60.6→**69.7 tok/s (+15%)**
- upstream `modules/block_sparse_mlp_cpu.py:185-360` — promote-on-miss:
  `_PROMOTE_RATIO=1.5`, `_PROMOTE_DECAY=0.98`, `_PROMOTE_BUDGET` 3/pass on WDDM (6 Linux),
  spare slots `EXL3_MOE_CPU_PROMOTE=4`/layer
- halfbit — `EXL3_MOE_CPU_SPLIT_MAP` per-layer split quotas from JSON;
  hot/cold permutation also permutes router columns so indices match physical layout
- trisert — persistent expert-stats profile `~/.cache/exllamav3/expert_stats/`: warm start
  +16-22% decode vs cold placement
- glm4x `util/xtier.py` — CLOCK second-chance eviction over zero-copy pinned arena;
  `EXL3_XTIER_HOT_FRAC` static placement by usage stats file

## The core insight (danielusg)

> A VRAM/RAM miss costs fundamentally differently in decode vs prefill: decode waits
> serially per layer; prefill streams hot experts in bulk.

Two histograms: `_split_hist` (decode-sized batches), `_split_hist_pf` (prefill-sized).
Folded as `hist + W·hist_pf` with W≈0-0.004 before each placement sweep. At W=0 placement
is purely decode-optimal; small W keeps prompt ingestion fast without sacrificing much decode.

**tensorhive translation**: our decode is 90% disk-bound and serial per-layer; prefill
reads experts in bulk at high bandwidth. The cost asymmetry is even stronger for us than
for danielusg. Any placement/admission logic must be driven by decode-phase counts alone
(or nearly alone).

## Pieces to implement

### 1. Dual phase histograms in `src/tier.rs`

```
hist_decode[layer][expert]  — incremented only for decode-sized passes (rows < 32)
hist_prefill[layer][expert] — incremented for bulk passes
effective(layer, expert) = hist_decode + W·hist_prefill,  W ≈ 0.002 tunable, env-overridable
```

Integration point: `ExpertTier::observe` already sees routing decisions — split the counter
by phase (decode vs prefill is already distinguishable in engine.rs by batch size).

### 2. Decay + promote-on-miss dynamics (upstream)

Per-pass decay `0.98` on counts; a miss is promoted into a spare VRAM/RAM slot when its
decayed count ≥ 1.5× the least-used unrouted resident; budget ≤3 swaps/pass (WDDM
conservatism applies to us — we're on Windows). The **always-valid invariant**: the expert
stays live in its old location until the copy completes; the map flips atomically after.

tensorhive state: `tier.rs` already has heat-aware admission + hysteresis. The upgrade is
(a) phase-weighting, (b) decay instead of absolute counts, (c) the ratio rule instead of
raw thresholds. Small diff, measured big win upstream.

### 3. Per-layer quotas (halfbit SPLIT_MAP)

Not all layers are equal: layers whose cold tail still carries traffic keep more experts
resident. Implement per-layer residency quotas JSON-loadable; default uniform. For
Mixtral-8x22B (8 experts/layer, 56 layers): with uniform routing the per-layer variance
may be small — measure first, implement quotas only if variance justifies.

### 4. Persistence across runs (trisert)

Serialize the histograms to a small file beside the model (or in a cache dir keyed by
model hash). Warm start measured +16-22% decode. For tensorhive: trivial serde write,
load at startup. Invalidation: model path + quantization identity — a stale profile
"costs what the default identity placement costs anyway" (upstream comment).

### 5. Router-column permutation coherence (halfbit)

If we ever physically reorder experts by hotness, the router weight columns must be
permuted identically. GGUF experts are indexed; our tier map already indirects — verify
the indirection is complete (it is: tier.rs keys are (layer, expert) pairs).

## Interaction with strata-port docs

- Strata 05 (RAM tier policies) governs the RAM/disk boundary; this doc governs the
  **statistical basis** both tiers should use. Implement this FIRST — it's hours of work
  and makes strata 05's LRU/leases smarter.
- Strata 06 (route-resident bias) shapes demand; this shapes supply. Complementary.

## Honest ceiling reminder

Mixtral routing is near-uniform on our measured workloads (445/448 distinct keys, top-100
keys = 36% of mass). Placement intelligence has less headroom here than on DeepSeek-style
skewed routing. Expect the +15% class win only if decode phase actually skews — measure
the decode-only histogram entropy before/while implementing (cheap: log effective-key
distribution in observe()).

## Validation

1. Instrument: log decode-phase hit rate per tier for 200 tokens (baseline)
2. Implement dual histograms + decay + ratio rule
3. Re-measure hit rate and ms/token; also measure first-100-tokens-after-restart
   (persistence warm-start effect)
