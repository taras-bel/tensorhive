# 05 — RAM tier policies: instrumentation, copy-back rule, settle+LRU, core/tail

Bundle of related small-medium improvements to the RAM tier, all from
measured fork experience.

## 5a. ssd_bytes instrumentation + idle-time refill (strataq lesson)

**Source**: qwertie/strataq `docs/ENGINE_NOTES_RTX_3000.md:308-341` — they
diagnosed: prompt path borrows pool buffers → evicts experts → re-reads them
from SSD (4-11 GB per 14K-token prompt!), and the RAM pool refill only ran
when idle so back-to-back requests never refilled.

**Implementation**:
- count exact disk bytes per token: instrument `read_range_parallel` and the
  mmap-fallback path; expose in `[tok]` trace as `ssd=NNmb`
- count copy bytes separately (memcpy traffic is a cost too)
- idle refill: between requests (generate loop idle gaps), the RAM tier
  pro-actively re-reads hot-but-evicted experts (frequency table already
  exists) within the byte budget (doc 02 scheduler)
- account for buffer-loan evictions: prefill batch workspace growth can
  pressure-evict expert copies — track eviction reasons in telemetry

**Effort**: hours. Do FIRST — it validates every subsequent change.

## 5b. Copy-back cost rule (strataq M5/card_rules)

**Source**: strataq `MEMORY_MANAGER_PLAN.md` M5: an expert the GPU evicts is
copied back to RAM **only when the copy measures ≥1.2× faster than an SSD
re-read** (probed at startup; `--copy-back auto`).

**For tensorhive**: our NVMe reads at 5.4-6.7 GB/s real. A RAM-to-RAM copy at
~10-20 GB/s effective (memcpy under memory pressure) is only ~2-3× faster —
barely worth the memory pressure it causes. Probe both at startup
(we already have coldread measurement logic) and set the rule honestly:
if copy_bw / read_bw < 1.2 → do not copy back; re-read from disk on demand.
This likely means: **RAM tier should be smaller or read-only-settle** — which
matches what pressure measurements already showed (ram-e 0 in traces).

**Effort**: hours.

## 5c. Adaptive settle + LRU with leases (deepseek + lighttransport)

**Source**: deepseek adaptive RAM tier — SSD-read experts settle in free RAM
slots, LRU evict between steps: 11.4 → 19.9 tok/s. lighttransport
ExactExpertCache: LFU with per-layer decayed heat ×0.97/240 accesses,
**leases pin in-use entries** (an entry being read by in-flight compute can
never be evicted), up to 4 reader threads, misses published async.

**tensorhive state**: we have settle-on-miss already but eviction is
pressure-driven panic, not policy. Implement:
- lease counting: admission/in-use refcount per entry; eviction skips leased
- decayed heat scoring (like GPU tier already has — unify the two policies)
- eviction runs between tokens, not mid-layer panic
- eviction victim: lowest heat among unleased, never current-layer entries

**Effort**: half a day, mostly tier.rs.

## 5d. Core/tail split (turing22g elastic cache)

**Source**: imanu86/Strata-2080Ti `docs/ELASTIC_CACHE.md` — fixed core never
lent to prefill/shrunk, rotating tail is elastic. Protects hot experts from
prefill-eviction churn. Later ported upstream — validated design.

**For tensorhive** (applies to BOTH VRAM and RAM tiers):
- core: top-N experts by decayed frequency, admission frozen
- tail: remaining budget, normal adaptive admission
- prefill workspace borrow may only consume tail slots
- periodic re-evaluation (every ~1000 tokens): core membership re-voted

**Effort**: hours in each tier; do after 5c.

## 5e. Negative result reminders (do not re-try)

- private RAM copies when the file fits page cache: 25-50% slower (4gbvram) —
  but our file does NOT fit, so pinned tier is correct here
- cudaHostRegister/managed UVM: slow everywhere (ac922)
- direct-swap overwriting victim bytes: measured loss (pancake LEADS)
- static closed cache + drift refresh: degraded outputs (turing22g)

## Validation for the bundle

- ssd_bytes/token must drop measurably after 5a+5c on repeated workloads
- decode improvement expected +10-25% cumulative in long sessions
- bit-identical greedy outputs throughout (pure caching changes)
