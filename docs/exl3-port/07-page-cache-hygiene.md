# 07 — Page-cache hygiene: prefetch-ahead, cache probing, and the NO_BUFFERING reconciliation

**Value: MED | Effort: LOW | Phase B**

## The apparent contradiction

tensorhive measured negative: `FILE_FLAG_NO_BUFFERING` on expert reads → 2800-3500ms/token
vs 1150-1400 buffered (documented in AGENTS.md). danielusg measured positive:
`posix_fadvise(DONTNEED)` after reads/writes → page-cache residue 405→0MB, protects hot memory.

**These are not the same operation.** Resolution:

| Operation | What it does | Verdict for tensorhive |
|---|---|---|
| NO_BUFFERING on reads | bypasses cache entirely + forces aligned bounce copies | **negative confirmed** — we re-read experts across tokens; unmanaged cache reuse was doing real work |
| DONTNEED after use | data lands in cache normally, then is explicitly evicted once copied into a managed tier | positive when the byte is now managed elsewhere (RAM tier slot) — the cache copy is a pure duplicate evicting other hot data |
| WILLNEED / prefetch ahead | kernel reads ahead into cache before demand | positive — converts serial faults into overlap, see below |

The rule: **the page cache is a competitor when it duplicates what we manage, and an ally
for what we don't**. tensorhive's RAM tier doesn't hold everything (45GB working set vs
~10-15GB available RAM tier) — so completely bypassing cache starves the unmanaged portion.
Correct policy: evict-after-copy for tier-managed bytes only; leave the rest cached.

## Windows API mapping

| Linux (forks) | Windows tensorhive | Notes |
|---|---|---|
| posix_fadvise(DONTNEED) | no direct equivalent — closest: `VirtualUnlock`+trim heuristics; practically: control what enters cache via read pattern, or use `FILE_FLAG_NO_BUFFERING` selectively for bytes guaranteed tier-managed | needs experiment |
| posix_fadvise(WILLNEED) | `PrefetchVirtualMemory` (works on mapped pages) or plain async ReadFile into tier buffers | **the important one** |
| preadv2(RWF_NOWAIT) probe | no exact equivalent — overlapped ReadFile completes near-instantly for cached pages; measure completion time to infer hit/miss | yeasah pattern |
| O_DIRECT ring (deepseek strata) | NO_BUFFERING ring — measured negative for reads; untested for a small dedicated write path | defer |

## 1. Prefetch-ahead (vcruz ATS pattern — the high-value piece)

vcruz `posix_fadvise(WILLNEED)` warmup over exact weight byte-ranges: the OS reads pages
into cache **before** the tokens that need them. Combined with strata-port 01
RouterLookahead (which experts) and 02 IO scheduler (when), the fetch pipeline becomes:

```
lookahead predicts experts for layer L+1
  → prefetch issued NOW (during layer L compute, ~20ms of slack)
  → pages in cache (or in tier buffers directly) by the time L+1 routes
  → serial miss converted to overlap
```

This is strictly better than re-reading through whatever cache state exists. It also
reframes our earlier negative result: prefetch is not dead — *unscheduled, wrong-oracle,
cold-demand* prefetch was dead.

Windows implementation: plain overlapped `ReadFile` into the tier's own slot buffers
(direct admission path we already built — 13.1 GB/s measured) IS the prefetch; no separate
WILLNEED needed. The missing piece is only the scheduler (strata 02) and oracle (strata 01).

## 2. Cache-hit fast path (yeasah RWF_NOWAIT pattern)

Decode-sized gathers probe residency synchronously: cached pages return instantly, cold
ones go to the async pool. For tensorhive: when a read completes overlapped in <~50µs it
was a cache hit — use completion latency to (a) skip redundant tier admission, (b) feed
the hit-rate statistics honestly (distinguish cache-hits from tier-hits in telemetry).

## 3. Selective no-buffering — the experiment worth running once

Hypothesis: NO_BUFFERING was globally worse, but for **one-shot scan traffic** (prompt
prefill reading experts exactly once) bypassing cache avoids polluting it for the decode
working set. danielusg's decode-vs-prefill cost asymmetry again. Cheap experiment:
`TENSORHIVE_PREFILL_NOBUF=1` — measure prefill speed AND post-prefill decode speed
(the interaction is the point: does decode after prefill get faster because cache
wasn't thrashed?).

## Validation

1. Telemetry first: tag expert reads with completion latency → cache-hit inference
2. Prefetch-ahead is already architected — validate end-to-end after strata 01/02 land
3. The selective-nobuf experiment is one flag + two measurements; timebox it
