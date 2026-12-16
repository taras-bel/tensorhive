# mistral.rs fork-ecosystem scan — one relevant fork, incremental value

Scope: `EricLBuehler/mistral.rs` (7,940★, Rust) — all 800 forks in DB, 194 compare-scanned, 44 ahead, top-14 triaged by commit messages, key fork cloned and read. Scan time ~1.5 hours.

## Upstream calibration: not our problem class

mistral.rs is a general Rust serving framework (candle-based): broad model support including Mixtral GGUF, paged attention, ISQ quantization, multi-GPU device mapping — but **everything fits in VRAM by design**; there is no memory-tier or disk-streaming architecture upstream. The ecosystem scan therefore hinged on whether any fork added tiering. Answer: none did — **the disk/streaming niche remains occupied exclusively by the engines already studied** (ninfer-lineage, weaver, krasis, kt-forks). This is itself a useful negative confirmation: the fifteenth-largest Rust inference community has produced zero competition in our problem class.

## The one relevant fork: IcyPerson/mistral.rs (+37)

CPU-MoE execution infrastructure for MXFP4 (gpt-oss-class) models, ~2,500 lines in `mistralrs-quant/src/moe_cpu/` — the *only* expert-offload work in the entire fork ecosystem. RAM-resident only (no disk tier): the model fits in RAM; the work is making CPU expert execution fast and safe. Transferable mechanisms, in descending order of value:

1. **Lease-protected eviction via strong counts** — the Rust-idiomatic shape of the rule every tier system needs: an expert cannot be evicted while a lease (Arc strong-count) is held. Eviction candidates limited to entries with refcount 1. Simple, obviously correct, no epoch machinery needed at this scale.
2. **Inflight dedup + panic-safe wakeup**: concurrent misses on the same expert coalesce (single-flight); if the loading thread *panics*, all waiters are woken with the error instead of hanging forever. The failure-semantics detail everyone else documents and nobody else implements. (Their commit `f03ffe92` exists precisely because the hang happened.)
3. **Grouped-prefill dispatch threshold — concrete numbers**: rows counting-sorted per expert; the grouped dense path dispatches when average ≥ **3 routed rows per expert**; below that the decode path wins. Zero-copy borrow of contiguous CPU stacks through candle storage guards — 0 weight bytes copied per call (was: full copy per token).
4. **AVX2 MXFP4 kernel technique**: one gather per 8 weights (byte dup + variable nibble shift + 16-entry FP4 LUT), **scale folded into activations** — the scale-folding trick is format-independent and applies to our Q2_K CPU lane.
5. **Byte-bounded cache budget aware of cgroup v2/meminfo** — container-aware memory budgeting, now the third implementation (ninfer, weaver, here) — standard practice confirmed.
6. **Honest scoping documentation**: "the budget bounds retained entries only; leased-but-unretained and in-flight bytes are documented as living outside it" — memory accounting that states its own blind spots. Copy this honesty into our ledger design.

## Everything else in the ecosystem (negative space)

haricot +170 — CI orchestration mirror for legacy-GPU (sm61 Pascal!) builds; atelico +62 — iOS/candle autorelease plumbing; rileyseaburg +96 — gemma3n model porting; xeonai44 +30 — V100/sm_70 support; david-t-martel +36 — test infrastructure; the rest — serverless wrappers, docker, renames. Nothing on memory tiers, streaming, eviction policy, prefetch, or speculation anywhere in 800 forks.

## Banked value

Low-moderate: five mechanism-level details for the CPU-lane component (lease eviction, panic-safe singleflight, grouped-dispatch threshold, scale folding, budget honesty), plus the negative-space confirmation that no unseen competitor exists in the Rust ecosystem. The mistral.rs community optimizes serving breadth, not memory pressure — consistent with the program's picture that disk-bound MoE streaming is practiced only by the small set of engines already mapped.
