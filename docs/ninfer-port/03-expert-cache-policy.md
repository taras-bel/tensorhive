# 03 — Expert cache policy: the cross-ecosystem synthesis

Four independent implementations in this ecosystem alone (infernix decayed-LFU, star1872 decayed-frequency, ninfer-3090 LFRU+aging, capy-flash conversation-aware policy) plus springrain GEC from the kt study. They agree on the shape of the answer — and the agreement is backed by measurements, not taste.

## 1. The decisive experiment: star1872/ninfer-offload dynamic slots

`docs/maintainer/expert-offload.md` (verified), Xeon E5-2673 v3 + RTX 4060 Ti, Qwen3.8-Flash-Next, 64 slots/layer:

| Configuration | essay | code edit | translation | explanation |
|---|---|---|---|---|
| static slots (statistics-ranked) | 15.34 | 13.56 | 14.28 | 14.77 |
| **dynamic slots** | **24.08** | **19.17** | **19.16** | **21.76** |
| dynamic + MTP 1 draft | 25.53 | 22.57 | 21.66 | 25.42 |
| draft acceptance, 1 draft | 58% | 97% | 85% | 84% |

**Dynamic slots: +34–57% over the best static choice**, 1.6–1.8× over no-cache. The policy details are the treasure:

- **Score**: per-layer decayed frequency `f[e] ← f[e]·2^(−T/16) + count` — half-life **16 routed token columns**. Not marginal frequency: *recency-weighted* frequency.
- **Admission**: after a call, host-computed experts with `f ≥ 3` replace the lowest-f slot resident if they outrank it, **at most two per layer per call**. The cap exists because "every copy reads the expert from host memory once — the same DRAM traffic as computing it once on the CPU". Admission economics must respect copy cost.
- **Offline replay first**: a recorded routing trace (2,826 decode tokens) predicted hit rates 32.7% (static) → 64–68% (this policy) at ~14 copies/token — **plain LRU admission reached 70–74% hits but needed 45–130 copies/token**. LRU *won on hit rate and lost on traffic*. This is the cleanest measurement in the entire program of the principle: **hit rate is not the objective function; hit-rate × bytes-served − copy-bytes is.**
- **Replacement protocol** (verbatim-transferable hazard discipline): (1) victim's map entry set to −1, current request count `n` recorded after a full fence; (2) once the service thread has taken request `n+2`, every call that could have read the old entry has finished (calls share one stream, each ends with its request); (3) new expert copied into the slot on a separate non-blocking stream in relaxed capture mode (concurrent graph capture unaffected); (4) when the copy event completes, the new map entry is set. *A slot is never read while written; a selection never computed twice or zero times.*
- **Determinism cost, documented honestly**: dynamic slots make greedy outputs non-reproducible across runs (385 vs 399 tokens in two repetitions of the same benchmark) because the device/host split depends on timing. `--moe-static-experts` where bitwise repeatability matters. tensorhive must offer the same escape hatch and document it.

## 2. infernix: decayed LFU + shadow rules + admission gates

From doc 02: `v = Σw·2^((t_use−base)/h)` h=64 uses; shadows-first-but-most-used-first victim ordering (demotions 24,318→2,057/request); pin bits (`H2D/Queue/D2H/Use/Prefetch`) + load serials per slot; demotion allowance 32/decode-boundary then admissions wait rather than drop. The **admission-waits** rule is notable: when the demotion budget is spent they prefer a stall to a correctness-adjacent drop — the opposite of approximate computing, and the right call for exactness-critical serving.

## 3. ninfer-3090: LFRU with aging + ghost counts + exclusive mode

`expert_tiers.h` / `expert_cache/`: frequency counts **halved every 2^14 calls** (aging without floating point); **ghost counts survive eviction** — a re-admitted expert keeps its history instead of restarting at zero (this is the GEC probation-protection insight inverted: instead of protecting newcomers, remember the departed); `exclusive` mode makes RAM+VRAM tiers hold distinct records (no duplicates wasting capacity). ResidencyState machine: `kAbsent/kLoading/kReady` + 6-bit generation + 24-bit frame index packed in one atomic u32 — read without locks. `LfruPolicy::step()` with admission budgets ("the DRAM/PCIe token bucket"), eviction *gates* with gate classes: a refusal refuses the key's whole class for the step, so a step costs O(residents) + O(classes).

Their `Stats` struct is the telemetry contract tensorhive needs: `routed / hits / promotions / seeded / write_backs` — counted per round.

## 4. capy-flash: the cache follows the conversation

`expert_cache_policy.cpp` + `qwen4-exp-model.md:461–478` — routing log written by the publish kernel, read by the host policy **while the GPU is still in the round**, issuing H2D fills for the next layer's slots as soon as the GPU passes that layer. Plus two conversation-locality rules, both measured:

- A prompt that **continues** a cached conversation (≥half restored) changes **neither residency nor frequencies** — the cache was already tuned for exactly that continuation (`count_prompt` off).
- A **new** conversation's prompt routes like its own decode: counts summed over prompt windows, applied once when first decode begins; frequency-only, *no forced residency pre-warming* — pre-warming **hurt** TTFT (0.58→0.69 s, measured, reverted).
- Layer slot allocation from **measured slot-demand curves** (`qwen4_slot_curves.h`, generated offline from routing dumps): each marginal slot goes to the layer whose modeled GPU wait drops most. Layer-sensitive allocation — not uniform slots-per-layer — is a refinement tensorhive should adopt from the start (our 56 layers will not have uniform routing entropy).

## 5. springrain GEC cross-check (kt study)

GEC's independent design agrees: LFU counts **only router demand** (hits/prefetches don't inflate); probation protection; inflight dedup. The ecosystem-wide consensus shape:

```
score(e) = decayed_frequency(e, half-life ~16-64 tokens)
admit if score(new) > score(victim) AND copy_budget_allows
cap copies per layer per round (2 per layer, or byte-budgeted)
victims: shadows first (most-used-first), then lowest score
never evict: pinned (in-use/in-flight/loading), probationary newcomers
persist counts across restarts; seed on warm start
```

## 6. What this means for tensorhive's near-uniform routing worry

The carried-over concern: Mixtral routing is near-uniform marginally (445/448 distinct keys; statistical next-expert prediction only 38.7% vs 25% random). This ecosystem's answer, measured repeatedly: **marginal uniformity doesn't matter; temporal locality is what caches exploit**. star1872: "the experts a layer chose for the last few dozen tokens are far more likely to be chosen next than the statically most frequent ones" — validated by +34–57%. infernix hits 94–97% with no router prediction at all.

However — honesty requires noting the difference in scale: Flash-Next has 512 experts/layer with strong specialization; Mixtral-8x22B has **8 experts per layer, top-2**. Our per-layer choice space is tiny, which cuts both ways: (a) temporal locality may be weaker because even random routing reuses experts often (25% baseline hit by chance for top-2-of-8 in a small cache — the null hypothesis hit rate is *high*), and (b) the cache-capacity question is totally different: the full expert set is 448 experts; at ~100 MB/expert a 20 GB RAM tier holds ~200 — half the experts, not a small fraction. **Our problem is less "which few hot experts" and more "which half".** The replay harness must measure this against real traces before any placement machinery is built (program item 1, unchanged).

## 7. Implementation contract for tensorhive

1. Pure-policy module, unit-testable, replayable offline against recorded traces (their `test_expert_trace_replay.cpp` pattern; NINFER_DSV4_EXPERT_TRACE NDXT format is a fine template for our trace format).
2. Decayed frequency, half-life ~16–64 tokens (sweep offline).
3. Copy budget in bytes per round, not count; admission strictly score-ordered.
4. Victim order: evictable shadows (most-used-first) → lowest-score non-pinned, skipping in-flight.
5. Replacement protocol: quiesce-counter lag (n+2) before reuse; publish-on-event.
6. Expert-state persistence from day one.
7. Stats: routed/hits/promotions/writebacks per round + copy bytes — logged always.
