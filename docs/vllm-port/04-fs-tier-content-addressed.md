# 04 — Content-addressed NVMe tier for KV/prompt cache

## Why this document exists

jsboige production-validated the simplest possible restart-surviving disk cache design: content-addressed filenames where `os.path.exists` IS the index. Converges with mlxlm-port 03 (shivam: cross-session prefill 4.5→2418 tok/s) and strata-port 08 (KV snapshot TTFT −73-90%). For agentic workloads — repeated system prompts, tool outputs, file contents — this is the largest TTFT lever available.

## jsboige fstier anatomy (measured, production pitfalls documented)

**Mechanism** (upstream TieringOffloadingSpec, production-validated): GPU → CPU(8GiB) → fs(NVMe) tiered KV. Key insight: **content-addressed filenames** — sha256 of chain-hash with FIXED seed ⇒ identical token sequences produce identical filenames across restarts AND instances. No in-memory index needed; `os.path.exists` is the lookup; the cache survives engine restart for free.

**Writes**: temp file + `os.replace` (atomic); store skips existing files.

**Measured** (Qwen3.8-27B, 2×24GB TP, WSL NVMe):
- GPU→CPU store 2.0 GB/s; fs write ~136 MB/s effective; **fs read 2.1 GB/s**
- post-restart replay **1.41s vs ~11s cold prefill (~8×)**; 98% disk-hit on 17K-token prompt
- blocks ~25MB (~900 tokens, ~22.6KB/token at nvfp4)

**Production pitfalls (copy the mitigations, not just the design)**:
1. fs tier has NO eviction/ceiling — external pruner by mtime/cap is mandatory, not optional.
2. pruner-vs-lookup **TOCTOU race** breaks ~5 requests/12h under `kv_load_failure_policy=fail` → set policy `recompute` (a miss just recomputes).
3. Deleting a live-read block: clean miss only with >30min age guard on pruner.
4. volatile-prefix poisoning (mlxlm/shivam): one drifting timestamp/token early in the prefix kills the entire hash chain — chain-hash keys must start at stable content boundaries.

## tensorhive design

```
Block structure (align with mlxlm-port 03):
  block = 256 tokens of KV, all 56 layers, quantized format as in VRAM
  key = sha256(prev_block_hash || tokens[256])  — chain hash, fixed seed
  file = %TENSORHIVE_CACHE%/kv/<hex>.block
  
Store path (async, never in decode hot path):
  completed block → serialize once → temp file → rename atomic
  
Load path (prefill):
  walk prompt in 256-token blocks, chain-hash incrementally
  exists() hit → mmap/read block → verify chain continuity → skip prefill compute
  miss → compute prefill for the remainder; fill blocks as they complete
  
Eviction: external janitor thread
  cap (configurable, default 20GB) + mtime LRU + 30min age guard
  failure policy: any inconsistency → treat as miss, recompute (never fail the request)
```

## Numbers to calibrate

- Our KV block size: Mixtral KV per token per layer × 56 layers — compute actual bytes; fp16 vs q8 (exl3/echowarp: q8 KV ~28% faster streaming at same window on 3090).
- fs read bandwidth on our NVMe for 25MB-class files: expect 3-6 GB/s single-file sequential — the jsboige 2.1 GB/s was WSL-throttled.
- Breakeven: prefill compute time per 256-token block (at 8.2 tok/s ≈ 31ms) vs disk read time (25MB at 4GB/s ≈ 6ms) — expect ~5× TTFT win even before quantization.

## Interaction with other work

- Independent of expert-streaming path (docs 01-03): can ship in any order.
- The same content-addressed design can cache **embedding/ngram tables or any immutable derived artifact** — reuse the janitor.
- volatile-prefix discipline: hash chains start at session-stable boundaries (system prompt start), never include timestamps/random seeds in hashed regions.
