# 03 — SSD prompt-cache tier: the TTFT lever with measured failure modes

**Value: HIGH for agentic/multi-turn workloads | Effort: MEDIUM | Phase: after core decode**

tensorhive prefill is 8.2 tok/s — a 30K-token agentic prompt costs ~1 hour of prefill.
The corpus contains two independent measured implementations of persistent KV reuse
that compress this to seconds. Extends strata-port 08 (KV-snapshot) with the block-level
design and the failure-mode catalog.

## Measured results

**shivam** (`docs/SSD_CACHE_BENCHMARK_RESULTS.md`, Qwen3.6-35B-A3B 4-bit, M1 Max):
- Cross-session prefill: **4.5 tok/s broken → 2,418 tok/s** (75.8s → 11.2s); 89% of prompt
  served from SSD blocks
- Within-session RAM trie hit: **30,101 tok/s effective prefill** (0.9s for 27K tokens)
- Multi-turn: prefill flat 13-18s while prompt grows 29K→47K (only delta recomputed)
- Startup warm: 64 most-recent SSD blocks → RAM in 52ms

**daizz**: warm-hit cut prefill from 300→12 recomputed tokens. Honest caveat: cache-hit
path slightly slower than no-cache at SMALL prompts (139ms vs 82ms) — lookup overhead is
non-trivial; bypass the lookup for short prompts.

## Design pieces

### Chain-hashed blocks (both forks converge)

```
block_size = 256 tokens (shivam) or 16 (daizz) — 256 better for long prompts
hash(block) = SHA256(model_id || parent_hash || block_tokens)
```
- Chain (not content) hashing: KV at position N depends on ALL tokens 0..N-1 —
  content hashes are diagnostics-only, NEVER reuse keys across positions
- Model-scoped hash prevents cross-model poisoning
- O(block_size) incremental vs O(N²) rehash

### Write path discipline (shivam — the critical failure-mode list)

1. **Never GPU-sync per block**: batch all block loads then one eval — per-block eval was
   120 sync points → 4.5 tok/s (the "broken" number). Rust analog: one CUDA sync per
   restore batch, not per block
2. **Writer thread does zero GPU API calls**: extract tensor bytes once on the inference
   thread, hand raw bytes to the writer; hand-rolled safetensors writer (raw header+bytes)
3. **3-phase write**: validate under lock → disk I/O outside lock → finalize — decode
   never blocked
4. **Deferred eviction**: per-block inline eviction caused thrash — moved to post-request
   flush; `_MAX_PENDING_WRITES=64` queue with synchronous fallback
5. **Deep-copy elimination**: 279→95 copies for N=94 blocks on the hit path (66% cut)
6. Atomic tmp+rename writes; dedup-by-hash; TTL pruning

### Volatile-prefix poisoning (shivam hermes_prefix_cache — subtle and important)

One drifting token (timestamp, random seed, tool output) invalidates the entire chain
AFTER its position. Their fix: scan for volatile regions (timestamp regexes), truncate
hashing beyond the first volatile token. For agentic workloads with tool outputs this is
the difference between 89% hits and 0% hits. Generalize: detect volatile segments
per-template; bound the cacheable prefix.

### Radix tree for in-RAM prefix reuse (trillion `radix_cache.py`, 505 lines)

RadixAttention-style tree over token prefixes → shared KV nodes; LRU byte-budget eviction;
lock-count protects in-use nodes; `BytesPerToken` estimated from actual array nbytes on
first insert. Correctness catalog (t0msilver — real upstream bugs):
- trim must return MIN across layers, not first layer's value
- window-slid cache (start_position>0) must NEVER be reused as a prefix
- reuse only if EVERY layer trimmed fully
- LRU touch on hits

### Asymmetric quantization of stored blocks (shivam)

K at 8-bit, V at 4-bit (`--kv-bits "(8,4)"`), boundary layers (first/last 2) full K8V8:
~30% smaller. K feeds precision-sensitive dot products; V feeds tolerant softmax sums.
Halves SSD traffic for the V component.

## tensorhive implementation shape

```
Layer 1 (RAM): radix tree over token prefixes → KV slices in VRAM/RAM
Layer 2 (SSD): chain-hashed 256-token blocks, write-through async, ~4-16GB budget
Lookup: bypass entirely for prompts < ~2K tokens (measured overhead)
Restore: batch-read all hit blocks → ONE upload + ONE sync
```

Mixtral KV is small per token (~28KB/token fp16: 56 layers × 8 kv-heads... measure exactly)
— a 16GB SSD budget holds ~500K tokens of prefix state. At 8.2 tok/s prefill, each cached
token saves 122ms of compute — the cache pays for itself on the second use of any prefix.

## Interaction with other plans

- strata-port 08 (KV-snapshot) is the per-session checkpoint mechanism; this doc is the
  cross-session block-level reuse — complementary layers, share the serialization format
- KV compression (doc 04) multiplies the effective budget when implemented
- Agentic workloads also benefit from ipsupport's adaptive prefill chunking
  (attention-score memory budget, closed-form quadratic) — implement in the same phase
