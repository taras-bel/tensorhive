# 08 — fast_file patterns for the NVMe KV/prompt-cache tier

Source: upstream sglang `mem_cache/storage/fast_file/` (~830 lines, production). Complements vllm-port 04 (content-addressed fs tier) — sglang's implementation is more mature in IO details; merge both into the final design.

## What fast_file adds beyond vllm-port 04

**Direct vectored IO**: page-first host pool buffers expose `(ptr, len)` iovec lists → `os.readv/writev` straight between pool memory and page files — **zero staging copies**. Windows equivalent: `ReadFileScatter`/`WriteFileGather` on aligned pool memory. For tensorhive: KV blocks should live in contiguous aligned slabs so disk IO is a direct scatter/gather, never a serialize-copy.

**Parallel reads, serial writes**: `ThreadPoolExecutor(read_workers)` for reads and existence checks; writes serialized under a **256-stripe lock** (`hash(key) % 256`) — write concurrency without writer collisions on the same key.

**Atomic publication discipline**: write `{key}.tmp.{pid}.{tid}.{uuid}` → writev → close → `os.replace` → then metadata-cache add + evictor commit. Stale temps older than 3600s cleaned at startup. Duplicate-write skip by size comparison (idempotent). Corruption handling: size mismatch or short read → remove file, forget from LRU, treat as miss (never fail the request).

**LRUFileEvictor — the watermark pattern**:
- `OrderedDict[key→size]` oldest-first + `_pending_writes` + total bytes
- `reserve(key, bytes)` BEFORE writing: evicts LRU until under `max_size` and above `min_free_space` (statvfs double-check — filesystems free lazily); key inserted at MRU flagged in-flight so eviction can't take it mid-write; `commit`/`abort` after rename
- **Background preeviction thread**: every 10ms, if bytes > 0.95·cap → drain toward 0.85·cap, ≤128 files per batch, releasing the lock between batches so writers never stall. Foreground eviction only when background can't keep up.
- `touch` on read = move-to-end; adopts untracked files with corrected sizes (crash recovery)

**MetadataCache**: positive exists()-cache with TTL (default 5s, −1 = forever), invalidated on evict/remove — stat syscalls are not free at scale.

**Namespace isolation**: `namespace-{sha256[:24]}` over (model, ranks, layout, page_size, dtype, bytes_per_token) — identity mismatch = miss, never collision. Same principle as jsboige's fixed-seed content addressing.

## HiCache write-back architecture (upstream)

- Backup is eviction-triggered at both transitions: GPU→host on radix-tree eviction, host→SSD as batched `batch_set` (up to 128 pages per call) on the same trigger. Write-back, never write-through — except TokenFlow's SyncCache (incremental write-through during decode so a paused request's KV is already tiered — relevant only for multi-request serving).
- Hit policies per pool: ALL_PAGES / TRAILING_PAGES / BLOCK_GROUPS; final hit = longest-prefix min across pools.
- Prefetch retry discipline (storage_prefetch.py): **"a speculative miss must never delay the queue head"** — non-immediate retries get `due_step = step + interval`; attempts ≥ max → admit with whatever the device holds. Step-counter keeps everything deterministic.
- TLRU eviction insight (arXiv:2510.15152): a conversation only needs `L + Q̂ − threshold` tokens cached to keep next prefill under TTFT budget — tokens beyond that are free to evict FIRST. Generalizes: size caches by what the next operation actually needs, not by recency alone.

## Merged design for tensorhive's prompt/KV cache

Unify vllm-port 04 + this document:
```
key: sha256 chain-hash of token block (fixed seed; restart-stable)
     + namespace digest (model identity, KV dtype, layout version)
layout: one file per block, raw KV bytes in contiguous aligned slab format
IO: overlapped ReadFile/ReadFileScatter directly into KV pool slabs
publish: temp write → flush → MoveFileEx replace; never partially visible
eviction: background janitor between 0.95/0.85 watermarks, 30min age guard,
          batched 128 files/round, lock released between batches
failure: any inconsistency → miss → recompute (never fail the request)
protection: volatile-prefix discipline (vllm-port 04); chain starts at stable boundaries
```

## Priority

Phase C — after expert streaming (docs 01-02) and speculation (03). Rationale: decode speed dominates single-user experience now; TTFT wins matter most for agentic multi-session workloads. When built, shivam/jsboige-class numbers suggest 5-500× TTFT improvement on repeated prefixes — the single largest remaining lever after decode is fixed.
