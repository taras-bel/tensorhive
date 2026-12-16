# 01 — Slot-File Disk Tier (Modular rust_kv disk_tier.rs, verified in clone)

## Source

`rust_kv/kv-tier-connector/src/disk_tier.rs` (1,925 lines) in upstream modular/modular — verified against local clone at `/tmp/mod_upstream`. All citations below re-verified by hand. Apache 2.0 WITH LLVM Exceptions — patterns and structure may be ported with attribution.

## Verified design facts

### 1. Slot-file layout — one sparse file per object class, NEVER file-per-object

Their words (doc header): each leaf owns one file `<cache_dir>/leaf-<leaf_idx>.bin` cut into slots of that leaf's block size. "A file per block would cost an inode per block per leaf, millions per engine, and the kernel does per-inode work for each when the process's cgroup exits. On Linux 6.17 that cgroup writeback inode switch serializes on one lock and **has stalled nodes for hours**."

tensorhive mapping: one slot file per layer (or one for all layers) for any repacked expert cache — NOT file-per-expert. Note sglang-port/01's `.experts` per-layer files already satisfy this. Windows note: NTFS inode pressure is less documented but `FSCTL_SET_SPARSE` + `FSCTL_SET_ZERO_DATA` is the hole-punch equivalent — same "reclaim space without shrinking the file" intent, different mechanism; must be prototyped (their code is Linux `fallocate`).

### 2. Priority I/O pool — verified exact mechanism

`disk_tier.rs:74`: "Priorities: lower runs first. **Reads preempt hole punches preempt writes**"; `:197` — jobs ordered by `(priority, seq)` tuple in a BTreeMap-like structure, pop-min runs highest-priority-oldest; `:202-244` — fixed-size `PriorityPool`, submit(priority, task).

The ordering is load-bearing: reads serve the latency-critical path; hole punches are cheap metadata ops that must precede writes they might otherwise re-dirty; writes (evictions/write-through) are deferrable. **tensorhive adaptation**: our disk tier is read-through (immutable weights), so writes exist only during initial repack — but the priority lesson transfers to *read prioritization*: demand reads (decode critical path) > lookahead prefetch reads > prefill bulk reads. Implement the same `(priority, seq)` min-queue.

### 3. Direct-I/O alignment discipline — verified

`disk_tier.rs:127`: `pub const DIRECT_IO_ALIGN: usize = 4096`; `:131` — `ptr.is_multiple_of(4096) && len.is_multiple_of(4096)`. Rows padded to alignment; slots carry the padding. Reads land directly into the pinned host row the H2D copy will use — zero bounce buffers, matching sglang's preadv-into-pinned-rows design (independent convergence).

Their Python counterpart documents the direct-IO tradeoff knob: ON when host memory is scarce (page cache is competition), OFF when the cache can help. This is the SAME coverage-dependent rule as mlxlm-port/01 — third independent confirmation.

Windows mapping: no true direct IO needed initially — measured negative for NO_BUFFERING at our coverage (vllm-06). Keep alignment discipline anyway: it future-proofs and costs nothing.

### 4. Slot-reuse safety — the hold-pin rule (verified)

"A slot must not take a new block while an op on its old one is outstanding, or a read would return the new block's bytes (or the zeros of a hole) as the old one's. A slot's pending write and each pinned read hold it, and **eviction skips a held slot**." The pool holds a raw host pointer per op; the caller guarantees the block stays pinned (refcount) for the op's duration.

This is the read-vs-recycle hazard every tiered system hits. tensorhive rule: expert slots carry a hold count incremented at read-submit and decremented at completion-poll; eviction candidate selection filters `holds == 0`.

### 5. Eviction = hole punching, in-memory LRU index, cold start only

Evicting punches the slot hole so on-disk bytes track the live index rather than the high-water mark. `DiskTier::new` refuses filesystems that can't punch holes. The index is **deliberately cold-start** — no warm rebuild (their shutdown reasoning: correctness first; a stale index entry is corruption, a cold cache is merely slow).

tensorhive adaptation: for immutable expert weights we do not need hole punching at all (the backing GGUF is the permanent copy) — but the *repacked* per-layer layout (sglang-01) is a derived cache where the cold-start-staleness lesson applies exactly: validate by fingerprint (trtllm-04), never trust a possibly-stale index, rebuild rather than risk corruption.

## Integration points

- The repacked expert store (sglang-01) adopts: per-layer slot files, 4KiB alignment, fingerprint validation, cold-rebuild.
- The disk read pool (strata-02 scheduler) adopts: `(priority, seq)` ordering with demand > lookahead > bulk classes.
- Slot lifecycle in the pager adopts: hold-pin eviction skip.

## Validation plan

1. Prototype `FSCTL_SET_SPARSE`/`FSCTL_SET_ZERO_DATA` on NTFS — measure hole-punch cost; if painful, note that our read-through design doesn't need it anyway.
2. Priority-queue microbench: demand-read latency p99 with concurrent bulk prefetch, with vs without priority classes.

## Effort

Folded into sglang-01 + strata-02 implementation — this doc supplies verified Rust structure (PriorityPool is ~90 lines in their code; port directly).

## Dead ends documented

- File-per-object layouts (inode catastrophe, their production incident).
- Warm-starting a derived-cache index without full validation.
- Taking index locks on the hot path — maintenance is folded into the lane's ordered job stream (see 02).
