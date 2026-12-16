# 02 — Memory-Pressure Residency Discipline (Xavier production patterns)

## Source

cortexist Xavier fork — a 32GB unified-memory edge box serving 5 resident models (27B + 12B + E4B + 2B + embedding) where free memory drops to 1.0-2.4 GiB. Every pattern below was forced by a real failure and is documented with measurements.

## Patterns to adopt in tensorhive's tier system

### 1. Load biggest-first; pre-allocate worst-case workspace at startup

Their failure: "a Nemotron-first restart encountered a late 1 GiB NvMap allocation failure despite available system RAM" — fragmentation meant a late allocation failed even with free memory existing. Fix: load biggest model first; at startup, allocate the workspace of a full prefill chunk at once.

**tensorhive rules**:
- Allocate ALL long-lived buffers at startup in decreasing size order: VRAM expert slots → pinned RAM staging rows → I/O scatter buffers → KV cache → small control structures.
- Pre-touch/prefault the pinned rows (Windows: no madvise; touching pages is the prefault — vllm-06).
- Never allocate on the token hot path (converges with lmdeploy-01 RequestPool discipline — independent confirmation).
- The Windows-specific extra: watch the commit limit; file-backed mappings don't count against it, pagefile-backed do (vllm-06).

### 2. Strict budget accounting with page rounding BEFORE admission

`prepare()` accounts the whole active request rounded to 16-token pages plus pinned prefixes plus stored state, evicting LRU entries until it fits. Admission decisions happen before any allocation, never midway.

**tensorhive analog**: the byte-budget scheduler (strata-02) admits a prefetch/read plan atomically — either all its bytes fit the budget or the plan is trimmed before issue; never start reads and discover exhaustion mid-step.

### 3. Ordered-map LRU — the bug they actually hit

Their prefix cache used `unordered_map` + `.begin()` as an LRU approximation — but `begin()` on an unordered map is NOT the minimum/oldest element. Silent wrong-victim eviction. Fixed to ordered `std::map`.

**tensorhive**: in Rust the equivalent trap is using a HashMap plus ad-hoc scan, or a priority queue with stale entries and no lazy-deletion discipline. Rule: one authoritative ordered structure (BTreeMap/IndexMap with explicit repositioning) — the same conclusion modular reached with their `(priority, seq)` ordered job map. Test eviction order explicitly in unit tests.

### 4. Scratch-slot isolation

Requests marked scratch (`X-Xavier-Scratch: 1`) get their own slot so routing/decision calls never evict a real conversation.

**tensorhive analog**: prefetch reads go into scratch/free slots or must not evict the protected hot set — the same rule Quest's negative result established in vllm-02 (speculative prefetch 2× worse when it evicts residents). Second independent confirmation from a completely different constraint domain.

### 5. Pinned prefix as a separate cache entity

≥512-token system blocks survive their conversation as their own cache sequence (plus recurrent-state copies), evicted only when memory pressure requires. Measured: first conversation with a 2,540-token system block starts in 27s, the next in **1.4s**.

**tensorhive analog**: when the SSD prompt-cache tier lands (mlxlm-03), the system prompt / agent scaffolding is the prime candidate for pinned status — in agentic loops it is re-fed every turn. Composes with lmdeploy-04 routed-expert replay: pin both the KV and the routing history of the scaffolding prefix.

### 6. Model unloading policies by memory, not configuration

Their models are mutually exclusive *by memory arithmetic*, with documented per-component cost (27B = 16.2 GiB at 8K context; KV = 64KiB/token for the 27B, 4KiB for MTP head). **tensorhive**: maintain an explicit memory ledger — every tier and buffer accounted in one place, decisions computed from the ledger, not scattered. At 45GB expert working set vs 24GB VRAM + ~10GB RAM tier, the ledger IS the design document.

## Validation plan

- Startup-time audit: allocation order log; fragmentation stress test (allocate/free churn then attempt full-size allocation).
- Eviction-order unit tests with deterministic seeds.
- Chaos test: force allocation failure mid-plan; verify no partial state corruption.

## Effort

Mostly design constraints absorbed into existing items — slot pager (vllm-02), scheduler (strata-02), tier implementation (sglang-01). Ordered-structure audit: hours.

## Their measured reuse wins (calibration for prompt-cache tier value)

- Second turn of 1,782-token conversation: 1.5s vs 20.9s
- Repeat 910-token prompt: 0.945s vs 2.865s
- Pi turn after cache: 0.66s vs 27s cold

These are small-model edge numbers, but the RATIOS (14×, 3×, 40×) calibrate what prefix reuse is worth in agentic loops — reinforces program item 6 (prompt-cache tier) priority for agent use cases.
