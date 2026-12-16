# 02 — The SSD expert tier (infernix Flash-Next): the existence proof

Source: `infernix/docs/maintainer/qwen3_8-flash-next-design.md` §19.3.7 + §4 (lines 7877–8230, verified), `src/runtime/expert_offload/`, `src/core/direct_read_queue.*`. This is the only production, measured, documented implementation of tensorhive's exact architecture: a giant MoE whose experts live **in place in the artifact file on NVMe**, streamed through a tiered residency system on a consumer GPU. Flash-Next: 122B-class MoE, experts ~63 GiB in NVFP4 (larger in GGML quants), RTX 5090, Windows native.

## 1. The architecture in one paragraph

Hierarchy: **VRAM frames ← pinned host slots ← unpinned host records ← artifact file on SSD** (read via DirectReadQueue). There is **no SSD cache file, no spill file, no swap** — the artifact already holds the exact bytes (rule U3: "SSD writes and wear for no gain"), so **eviction from RAM is a discard**, and demotion is a *re-read from the artifact*. Demand reads for SSD-resident experts execute **on the CPU** so the disk latency overlaps all of the layer's GPU work. Prefill streams experts through a lending ring layer-by-layer with lookahead.

## 2. Residency regimes (§4.1, verified lines 7877–7890)

With H pinned slots (H_res = H − 176 reserved: 128 landing ring + 16 prefetch + 32 demotion), U unpinned records, V_min smallest runtime VRAM frame count, experts-per-model E (24,576 for Flash-Next):

| Regime | Condition | Behavior |
|---|---|---|
| **full** | expert RAM ≥ need + banks fit pin room | everything pinned+mapped, SSD tier off |
| **tier without steady-state SSD** | V_min + H_res + U ≥ E | every expert in RAM, tier machinery runs for placement |
| **tier with SSD** | below that | SSD-resident experts exist; demand=CPU, refill=Restore reads |
| **refuse** | H < 1,024 pinned slots (2.64 GiB) | startup error — below this the machine cannot work |

`--expert-ram-mib N` caps the expert budget (keep RAM for other programs, or **simulate a smaller machine** — the exact knob tensorhive needs for testing tier behavior on a 64 GB box).

## 3. The RAM ledger (§4.2) — a pure, unit-tested function

Inputs: host-memory snapshot (Windows `ullAvailPhys`, commit, `PrivateUsage`; Linux `MemAvailable` under cgroup limit) + pin room. Reserved before experts get the rest: embedding (1.18 GiB), vision tower, prefix host tier, n-gram row cache, program buffers, load staging, 1.0 GiB process growth, 0.25% lock overhead, **CUDA kernel images (4.5 GiB!)** — read *before* the snapshot by launching an empty kernel at startup, because the driver loads module code at first use (a mis-ordering bug once left the FP4 config 7.0 GiB short of its plan).

Then: `expert_pinned = min(expert_RAM, pin_room − other_pins)`, `expert_pageable = rest`. Full mode registers banks once at load; a refused registration is a startup error. **This ledger is the direct template for tensorhive's memory planner** — we currently have nothing of the kind, and every reserve in it was bought by a real incident.

## 4. Measured end-to-end: decode is flat across every regime

NVFP4 Dense8, 8K prefill + 256-token decode, MTP4, 3 reps (line 7952, verified):

| Configuration | prefill tok/s | decode tok/s |
|---|---|---|
| full mode (everything pinned) | 3,297 | **191** |
| tier, all experts pinned | 3,222 | **192** |
| 25.4 of 63.3 GiB unpinned | 2,692 | **181** |
| **64 GB-report config: 42.8 GiB expert RAM, 24.4 pinned** | **1,125** | **177** |
| same capped at pin room | 703 | 178 |
| counterfactual all-42.8-pinned | 1,232 | 184 |
| 6 GiB pinned + 58.4 unpinned | 1,337 | 182 |

Greedy outputs (200 tokens) **identical in every configuration**. Three lessons:

1. **The tier is free when pinned** (192 vs 191) — the machinery costs nothing.
2. **Decode is nearly constant (177–192) across a 4× spread in memory** — because decode touches few experts and the demand/miss machinery hides them. *Prefill* is what pays for memory scarcity (3,297 → 1,125). For tensorhive this inverts the optimization target: decode quality-of-service comes from overlap + cache policy, prefill throughput comes from streaming breadth.
3. Their "64 GB report" machine is **our machine class exactly** — 177 tok/s decode on a 122B MoE with 42.8 GiB expert RAM. Our model is smaller (52 GB total, ~45 GB experts) and our quant dumber (Q2_K vs NVFP4 — but they support GGML quants too, see doc 04).

## 5. The demand path: SSD experts are CPU jobs

> "SSD-only experts in decode/verify become **CPU jobs** — a RecordProvider does the read, the CPU computes the expert there, so the read overlaps *all* the layer's GPU work." (§19.3.7)

This is the key architectural decision, and it is *anti-intuitive* until costed: a synchronous SSD read on the decode path costs ~0.6 ms (measured 0.566–0.7 ms). Their measured negative: **synchronous SSD round-trips cost 10–26% decode** (lines 7975–7981, the "joint-plan" failure). With CPU-service, the read+compute both hide under GPU work; the expert arrives as an FP32 partial, combined exactly as RAM-resident CPU experts are. **Consequence for tensorhive: the CPU expert lane (doc 04) is a prerequisite for the SSD tier, not an optional optimization.**

Prefill/overflow path instead uses a `MoeFetchChannel`: host agent reads into a 128-slot landing ring in job order, a device poller mirrors `landed` flags into L2, a stage kernel copies each record into VRAM as it lands; SSD-only jobs run last. Bounded waits via 10 s host heartbeat (TDR discipline, doc 01).

## 6. Demotion = refill-from-artifact, and shadows-first eviction

Two measured, counterintuitive rules:

1. **Refill read from the artifact file beats D2H copy-back** when demoting a VRAM expert to RAM (`HostExpertTier::refill`, Restore class, 4×1 MiB sub-reads) — faster *and* doesn't congest the single copy engine; falls back to D2H only when the refill would land >4 ms behind (`kRefillBudget` from measured startup read rate).
2. **Shadows leave RAM most-used-first**: a VRAM resident's RAM copy ("shadow") is the first eviction victim — but when evicting shadows, evict the *most* used first (not least). "This one change cut demotions 24,318 → 2,057 per request and restored full-layout speed" (lines 8077–8083). Rationale: a hot shadow's RAM slot is the most valuable to free because its expert is the least likely to ever need the RAM copy.

RAM policy otherwise: decayed LFU `v = Σw·2^((t_use−base)/h)`, h=64 — one multiply-add per use. Slots carry pins (`H2D, Queue, D2H, Use, Prefetch`) and load serials: a slot is never rewritten while read, never publishes stale bytes. Demotion allowance: 32 per decode boundary, unlimited at prefill boundaries; when spent, VRAM admissions *wait* rather than drop.

## 7. Streaming prefill through the SSD tier (verified lines 11656–11666)

- SSD-only experts join the layer walk's stream (`ExpertStream::SsdReads`, ≤¼ of stream slots per layer, lent from RAM residents for the span): a 32K prompt's SSD reads **54,602 → 4,654**, prefill **784 → 2,360 tok/s**.
- 1,280 stream slots (up from 640): the stream takes *every* SSD-only expert of a span: 32K prefill **2,850 → 3,945–3,986 tok/s**, decode after it no slower.
- Lookahead: a fetch of ≥64 records reads up to 32 of the *next* layer's records ahead.
- **`--expert-stripe`**: the tail of every expert record lives on a **second drive**; records read as two concurrent parts — **743 vs 588 tok/s** (+26%) on pp4096. Ready-made for a two-NVMe tensorhive box.
- Hit rates after the policy fixes: decode-only hit rate after 32K/128K prompts 86–88/81–85% → **94–95/90–97%**; MTP4 162.2 → **185.4**, plain 115.7 → **129.0** tok/s.

## 8. Persistent expert state (`--expert-state`)

Use-counts ranked and persisted across restarts; startup fills the VRAM cache with top-ranked experts and seeds the LFU (counts capped so stale experts yield). ~1 s for a full cache. ninfer-3090 independently converged on the same mechanism (`expert_state.cpp`). **This is the cheap version of offline frequency placement: you don't even need an analysis pass, just persistence.** For tensorhive: this is day-one functionality of the placement system, before any offline trace analysis.

## 9. What transfers directly vs what needs adaptation

| Transfers verbatim | Needs adaptation |
|---|---|
| No-spill-file, read-in-place, eviction=discard | Flash-Next experts are uniform-size records; Mixtral GGUF experts vary by tensor — need extent packing (sglang-01 layout work composes) |
| Demand-on-CPU for SSD misses | Mixtral top-2-of-8 vs Flash-Next top-10-of-512: our fanout is tiny, so per-miss cost is *more* exposed — union economics even more important |
| Refill-from-artifact vs D2H | same logic, but our experts are ~100 MB triples vs their 2.64 MiB records — the granularity decision is different: consider sub-expert extents |
| Regime table + RAM ledger | port directly; our box: 64 GB RAM, pin room to be measured with their DXGI formula |
| expert-state persistence | verbatim |
| expert-stripe | only if a second NVMe exists |
| Stream-slot lookahead machinery | our lookahead oracle is router-stats based; theirs is layer-order based (no router prediction!) — **note: they never predict within-layer routing at all; lookahead is structural (layer n+1's experts), hits come from cache policy, not routing prediction** |

That last point deserves emphasis: infernix achieves 94–97% hit rates **without any router prediction** — purely from temporal locality of routing + decayed-LFU caching + structural layer lookahead. This is a strong signal that tensorhive's near-uniform routing marginal statistics are not the obstacle we feared: the cache doesn't need prediction, it needs *recency-weighted frequency* and time to warm.
