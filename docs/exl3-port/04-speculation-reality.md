# 04 — Speculative decoding: measured reality, verify parity, cost-aware windows

**Value: HIGH — the largest decode lever | Effort: MEDIUM-HIGH | Phase C**

For a disk/residency-bound engine, speculation is not a compute optimization — it is
**I/O amortization**: one expert fetch serves K accepted tokens. Every measurement-driven
fork converges on this. But ornith's honest retraction (claimed 91-97 t/s, real 17-21,
speedup only **1.25×** over AR) proves the gap between speculation hype and reality.
This doc exists so tensorhive implements speculation *correctly the first time*.

## Measured acceptance/cost data across forks

| Source | Setup | Result |
|---|---|---|
| ornith README:103-134 | Ornith-122B, DFlash2, Strix Halo | ndt15: 6.3 tok/round 17.2 t/s; **ndt8: 20.6 t/s best**; ndt2: 20.6; AR: 16.5 |
| ornith post-fix | after parity fixes | 33-37 t/s on 8K generations |
| trisert `pascal_progress.md` | MTP ndt3 + sparse draft head 16k | **31.5→43.4 tok/s (+38%)**; 88-97% conditional acceptance pos 1-3; ndt4 diminishing |
| halfbit | 7 drafts + 4k sparse head | +5.3% over tuned baseline; 1k head **-19% cliff** |
| glm4x | MTP ndt=1 | accepts ~1.7 tok/round; "without MTP the fork does not speed up decode at all" |
| echowarp | DRAFT-DYN+GRAPH, 27B dense | tok/step: chat 3.36, code 6.93, math 4.83, JSON 6.42; +14% step rate from CUDA-graphing the draft loop |

**Universal lessons**: shallow drafts (2-8) beat deep ones; per-position acceptance decays;
the right window is cost-dependent, not constant.

## The MoE verify-cost math (ornith, adapted to Mixtral)

Distinct experts touched by a k-row verify window per layer:
`E·(1−(1−topk/E)^k)`. Mixtral: 8 experts, top-2 → at k=4: 5.5 experts; k=8: 7.4; k=16: 7.9.

For a disk-bound engine the round cost ≈ (distinct experts missed) × fetch cost +
row-scaling compute. Since every extra expert is a disk/RAM fetch, **the optimal window
maximizes expected-accepted-tokens / expected-experts-fetched** — NOT tokens alone.
At top-2/8-experts the saturation is fast; expect optimum at k=3-6.

### Cost-aware dynamic window (ornith `EXL3_DRAFT_COST`)

Measure whole-round ms per row count on THIS machine: e.g. `1:1100,2:1150,4:1250,8:1500`
(our numbers will be disk-dominated). Each round pick k maximizing
`Σᵢ acceptance_prob(i) / round_ms(k)` using the drafter's per-position confidence.
Implement as a static cost table + per-position acceptance calibration, updated online.

## CRITICAL: verify-parity kernel-family problem (ornith handoff docs)

**Verify batches are NOT numerically equal to AR decode** — row count selects different
kernels with different summation orders:
- 1-8 rows: GEMV per-row FMA chains; 9-16 rows: cooperative WMMA tiles
- router: int8 deterministic projection diverges from fp path at near-ties
- fused MoE: different tiers for run_bsz ≤8 vs prefill path

Measured consequence: 16-row verify mean KL 1.9e-3, greedy flip at margin 0.117;
2-row verify KL 1.6e-7. **The amplifier is the router**: rounding-level hidden-state
differences flip near-tie expert picks, and a flipped expert changes the residual far
more than rounding ("deltas are large and sparse").

ornith's fixes that achieved bitwise parity over 16,452 tokens:
1. Same kernel family per row count (split wide GEMV into independent ≤8-row groups)
2. fp32/exact router computation for verify (EXL3_ROUTER_DET=0 analog)
3. Attention row-block splitting per query row
4. Scratch sizing for worst-case topk routing

### tensorhive rules (write them into the design before any draft head exists)

- [ ] Verify path must execute the **same kernel sequence** per row as decode m=1 —
  in practice: batch rows through the same GEMV kernels, never switch to tiled GEMM
  for verify windows. (We control both paths in Rust — enforce by construction.)
- [ ] Router logits computed in fp32 with fixed reduction order for ALL row counts.
- [ ] Acceptance rule: exact argmax match OR margin-aware acceptance — distrust flips
  at logit margins < ~0.15.
- [ ] Build the **forced-proposal oracle harness FIRST** (before any drafter): feed
  known AR tokens as forced proposals through the verify path; compare per-position
  KL + argmax + top-2 margin. Zero draft-model dependency, catches parity bugs
  deterministically. ornith's methodology, verbatim.

## Draft mechanism options for tensorhive (ranked by feasibility)

### 1. Ngram-SAM (upstream exllamav3 `generator/ngram.py`) — NO TRAINING NEEDED

Frozen suffix-automaton banks over a corpus, zstd-compressed CSR, read-only shared across
jobs. Match the current context suffix → propose continuations. This is prompt-lookup
done right (corpus-scale, not just current-context). For user-specific repetitive text
(code, structured output) acceptance can be high. Cost: memory + match time, zero training.
**This is the only mechanism available for Mixtral-8x22B GGUF — no MTP head exists.**

### 2. Flash-Next MTP (66GB weights already downloaded)

Real trained MTP heads. Highest acceptance (trisert 88-97% at pos 1-3). But: different
model (177B), conversion to GGUF/tensorhive formats unwritten, big project. Defer decision
until harness + window logic exist (they transfer 1:1).

### 3. DRAFT-DYN sparse vocab tricks (echowarp) — for later

Pruned-vocab blocks ranked by traffic + per-request prompt-frequency rows gathered from a
pinned host lm_head. When/if a drafter exists, prompt-frequency rows are cheap and
measurably help. CUDA-graph the draft loop: +14% step rate measured.

## Interaction with disk-bound economics (the tensorhive-specific calculus)

Decode today: ~1300ms/token, of which ~1150ms is expert loading. A verify round of k rows:
- compute scales mildly (rows × per-row work, but experts dedup across rows — danielusg
  measured 8 rows on same experts 181µs vs 524µs disjoint)
- **expert loading barely scales** — the same experts serve all rows in the window
- therefore round cost ≈ single-token cost + ε, and acceptance is nearly pure profit

This is the strongest argument in the whole research corpus for tensorhive speculation:
our economics are MORE favorable than any measured fork because compute is only 10% of
our per-token cost. Even 1.5 tok/round at ndt2 would be ~+40-50% decode. **But only if
verify parity holds** — a flipped expert in verify costs a full extra fetch.

## Implementation order

1. [ ] Round-cost measurement table (no draft needed): time m=1,2,4,8 forward passes
2. [ ] Multi-row verify path in engine.rs reusing single-row kernels (parity by construction)
3. [ ] Forced-proposal oracle harness + margin statistics
4. [ ] Ngram-SAM proposer (port or reimplement; the CSR+zstd format is documented)
5. [ ] Cost-aware window selection
6. [ ] Evaluate Flash-Next MTP conversion as a follow-on project

## Dead ends (measured, don't retry)

- Deep drafts ndt≥15 on MoE — marginal positions cost expert fetches, gain little (ornith)
- CUDA graphs on AR decode — measured +round time on ornith (but +14% on DRAFT loop per echowarp)
- 1k-column sparse draft heads — -19% cliff (halfbit); ≥4k columns minimum
- int8 router approximation in multi-row verify — divergence amplifier (ornith)
- Spec-sampling full-vocab Leviathan math at small sizes — measured slower (halfbit 167 vs 210);
  greedy/typical acceptance is the right regime for us
