# 03 — The cache-policy tension: LRU vs decayed frequency, measured both ways

The most important open empirical question for tensorhive's expert cache. Two camps of *correct, contradictory measurements* now exist. This document lays out the evidence, the synthesis hypothesis, and the experiment that settles it — which is already program item 1, now better specified.

## 1. The evidence matrix

| Source | Model shape | Cache regime | Winner | Margin |
|---|---|---|---|---|
| **weaver §16** (measured) | Qwen3-30B, 128 experts/layer, 6,144 total | 20–37% capacity, VRAM-only, Linux | **plain global LRU** | **68.9% vs 36.9% hits** vs aging-LFU |
| weaver §17.3 | same | same | global > per-layer partition | 70.7% vs 69.9% (small) |
| **star1872 ninfer-offload** (measured) | Flash-Next, 512 experts/layer | 64 slots/layer = 12.5%, VRAM slots + CPU-computed misses | **decayed frequency** (half-life 16 tok) | dynamic +34–57% tok/s over static-frequency; LRU admission had *higher* hits (70–74% vs 64–68%) but lost on copy traffic (45–130 vs ~14 copies/token) |
| **infernix** (production) | Flash-Next | multi-tier incl. SSD | decayed-LFU h=64 + shadows rules | 94–97% hit rates achieved |
| **ninfer-3090** (production) | Flash-Next/35B-A3B | VRAM+RAM | LFRU with aging (halve every 2^14) + ghost counts | production-validated, no head-to-head published |
| thymos2027 (kt study) | DeepSeek-ish | RAM tier | online caching only 6–17% cross-task hit | argues for static/frequency on frozen workloads |

## 2. weaver's exact words on why LFU lost

> "LRU, not the aging-LFU that was written first — measured 68.9% vs 36.9% hits at 20.8% capacity. **Frequency pinning keeps the prefill's experts and thrashes on the next layer; this routing skew is short-window.**"

Note the mechanism: the LFU failure is *prefill pollution* — frequency accumulated during the prefill phase pins experts that decode doesn't need, and decay too slow to unpin them in time. Their aging halved counts every 8,192 ticks — at 48 layers × 1 tick per layer-use, that's ~170 tokens of half-life: **far slower** than star1872's half-life of *16 tokens* or infernix's h=64 uses. The camps may not disagree at all:

## 3. The synthesis hypothesis

**The policy continuum is decay speed, and the optimum is fast.** Pure LRU = infinite decay (only last-use matters). Pure frequency = no decay. The measured winners cluster at *fast-but-not-instant* decay:

- star1872 half-life **16 tokens** — very fast, close to LRU but with a few tokens of memory smoothing
- infernix h=64 uses — moderate
- weaver's loser: effective half-life ~170+ tokens plus prefill-pollution — too slow
- weaver's winner: LRU (infinitely fast decay)

Secondary design elements that decide as much as the score function:
1. **Admission control** (star1872's f≥3 threshold + max-2-per-layer cap) — limits copy traffic regardless of scoring; their LRU had better hits *and still lost the war* on traffic.
2. **Prefill/decode phase separation** — capy-flash's rule: continuing conversations don't update frequency from prompt processing *at all*; weaver's LFU died precisely of violating this. ninfer-3090 seeds counts from prefill but caps them. **Non-negotiable design point: prefill routing either doesn't count, or counts capped/discounted.**
3. **Eviction protection** — probation/ghost counts/reservation pins matter at the margin.

## 4. The Mixtral regime difference — why none of these numbers transfer directly

- **8 experts/layer, top-2** — the smallest choice space of any model in the matrix. Random re-use is high; popularity skew exists but the tail is shallow. The distinction between "hot" and "cold" experts is least sharp exactly where we operate.
- **~100 MB/expert** vs weaver's 2.4 MB and Flash-Next's ~2.7 MB — our copy-traffic penalty per admission mistake is **40×** higher. star1872's traffic-avoidance argument amplifies proportionally: admission control matters more than hit rate by even more.
- **RAM tier holds a large fraction**: 30–40 GB of tier vs 45 GB of experts — 67–89% capacity at the RAM level, before any VRAM cache. weaver's wall was 20–37%; infernix's SSD tier exists below ~100%. **Our regime is "almost everything fits in RAM" — the marginal question is which 10–30% lives on disk, and the miss cost is so high that even 2% SSD-miss rates dominate token time.** In this regime the policy question may matter less than the eviction-safety discipline (never evict in-flight) and the CPU-miss path.
- 56 layers × top-2 = 112 expert-visits/token: with 90% hit, 11 misses/token × 100 MB = 1.1 GB/token of traffic — nowhere near acceptable. **We need ≥99% aggregate hit or CPU-absorbed misses.** At 99%: 1.1 misses × ~100 MB ≈ 110 MB/token ≈ 20–30 ms at realistic disk rates — still the dominant cost. This arithmetic is why the miss *path* (CPU compute) matters more than the hit *rate* at the margin — and why the last points of hit rate are worth more than the first ones.

## 5. The resolving experiment (already program item 1, now specified)

The trace-replay harness must compare, on **recorded real Mixtral routing traces** (teacher-forced, weaver-01 rule):

1. Plain global LRU (baseline — weaver's winner, simplest)
2. Decayed frequency, half-lives {8, 16, 32, 64, 128} tokens
3. LRU + admission cap (2/layer/round, score threshold)
4. Each × prefill-counting {on, off, capped}
5. Metrics — **not hit rate alone**: bytes-read/token, copies/token, p99 miss latency exposure, and end-to-end modeled tok/s using measured disk/PCIe/CPU rates. The cost model is part of the harness, per ninfer-06.

Trace format: weaver's is the simplest reference (`layer expert` per demand access, `paged.rs:923`); their `slot_curve.py` replays one pass into hit curves at *every* capacity via LRU stack distances — predicted 89.0% vs 91.9% measured, validating replay fidelity. Two-queue/LFU don't have the stack property, so they need per-capacity simulation — still cheap.

## 6. Interim design decision (to not block implementation)

Build the cache with the **policy as a pure, swappable module** (their `Policy::Lru|Lfu` trait shape), default **global LRU with prefill-exemption and admission caps** — the configuration that is never worse than second in any measurement, simplest, and Belady-stack-safe. Sweep the rest offline. Do not ship a frequency mechanism as default until replay says otherwise.
