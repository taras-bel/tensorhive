# 04 — The death of predictive prefetch, and what survives

weaver §16.3 is the single most important negative result for tensorhive's original architecture sketch, which assumed router-based lookahead as a primary lever. Read together with infernix's success *without* prediction, the strategy question is now settled.

## 1. The measurement (verbatim numbers)

weaver built the transition-matrix oracle: count `P(expert j at L+1 | expert i at L)` **online** from routing the engine already performs (zero-cost training data), prefetch top candidates into a staging window carved out of the cache — with correct guardrails (staging never evicts residents, every speculative byte counted, off by default). Same binary, same container, three runs:

| prefetch depth | 0 | 8 | 16 |
|---|---|---|---|
| decode tok/s | **12.75** | 5.97 | 3.98 |
| read wait ms/token | 48 | 126 | 208 |
| MB/token read | 91.2 | 361 | 618 |
| issued / used | — | 3,645 / 71 (**1.9%**) | 7,099 / 167 (2.4%) |
| hit rate | 0.9006 | 0.9032 | 0.9044 |

**4 bytes of speculative read per useful byte, at 2% precision, for a quarter-point of hit rate** — on a drive that is already the bottleneck. The guardrail held perfectly; the mechanism was correct. The prediction itself is worthless.

## 2. Why it cannot work — the information-theoretic core

Their analysis, which should be quoted in full because it terminates the design space:

> "A first-order transition matrix answers 'which expert follows this one', and the answer is a popular one — **which is what the cache already holds**. The misses are the tail of the routing distribution, which is the part this predictor is worst at. Speculation pays only when a guess is right more often than the cache is already wrong, and here it was right one byte in fifty. Making M3 work needs either a predictor with information the router does not have yet (**the next layer's input does not exist until this layer finishes**) or a smaller miss rate first, so a wrong guess costs less than it did today."

Two independent walls:
1. **Correlation wall**: any predictor trained on routing statistics predicts *popular* experts; the cache already captures popularity. Predictor output and cache content are correlated *by construction* — the oracle is redundant exactly where it's accurate, and inaccurate exactly where it's needed (the tail).
2. **Information wall**: layer L+1's routing input is layer L's output. Within-decode-step lookahead across layers is not a statistical problem — the information *does not exist yet* at the time it would be needed.

Corroborating evidence from the rest of the program: our own early measurement — statistical next-expert prediction on Mixtral was 38.7% vs 25% random; thymos2027's online caching hit only 6–17% cross-task. And weaver measured the second-order effect too: the engine keeps only **~2.3 reads in flight** because misses arrive ~1 per layer and the next layer is unknowable — the disk never even reaches its depth-8 knee in decode.

## 3. What survives — the four legitimate prefetch forms

Not all lookahead is dead. What survives scrutiny, ranked by evidence strength:

1. **Structural streaming in prefill** (infernix-proven, strongest): during prefill, *all* experts of layer L+1..L+k will be needed with high probability regardless of routing, because the batch of positions covers the routing distribution. Layer-order streaming with big ring buffers: SSD reads 54,602→4,654, prefill 784→2,360 tok/s. **This is not prediction — it's the certain future.**
2. **CPU-miss-tolerance turning latency into throughput** (infernix/weaver/capy-flash): the reason prefetch mattered was hiding read latency. CPU-computing the miss in place hides it *perfectly* — the read never happens at all for that token. This doesn't reduce bytes but removes the critical-path exposure entirely. **This is the primary decode-time answer.**
3. **Demand batching within a layer** (weaver `begin_layer`): not prediction — just submitting the layer's known misses as one overlapped batch rather than serially. Free, correct, already in the design.
4. **Speculation-visible union** (nuance, untested): speculative verification drafts k tokens ahead — the router for *all k positions* of the *same layer* can be evaluated once hidden states exist. That's not cross-layer prediction, but it widens the per-layer expert union known in advance, giving the pager more parallelism per layer. The cost side (union inflation, kt-05) is documented; the *parallelism benefit* side is genuinely novel upside that the cost(k) replay must now also credit.

## 4. What this means for the tensorhive architecture — the correction

**Before weaver**: the sketch assumed router/momentum-prediction lookahead feeding SSD prefetch as a primary decode-path optimization.

**After weaver**: the decode-path design centers instead on —
1. Maximize cache coverage (RAM+VRAM tiers; frequency placement validated offline).
2. CPU-compute every miss in place — the miss never stalls anything; disk is off the critical path in decode entirely.
3. Disk reads serve only **background cache promotion**: warming experts the cache policy expects to need *soon* (next tokens, same layer — temporal locality, not cross-layer prediction). Wrong guesses cost nothing critical — they are throttled background traffic, and the cache policy's own decayed-frequency ordering *is* the predictor. This is exactly infernix's actual architecture, now with the negative evidence explaining *why* it's the right shape.
4. Prefill: structural streaming, layer-ordered, deep ring.
5. Router-prediction research is shelved as a measured dead end unless a predictor with *orthogonal information* ever appears (their lookahead probe measuring whether early hidden states predict final routing exists as an instrument — `WEAVER_LOOKAHEAD_PROBE` — but produced no positive result as of v0.9.2).

The program ordering survives this correction intact: measure-first still gates everything; frequency placement is *more* important now (it's the only "prediction" that works); the MESH/GEC/infernix tier hybrid is unchanged; CPU lane is again promoted — it is now clearly the decode-path miss answer, not a fallback.
