# 08 — Persistent KV + state snapshot to NVMe

## Source

- turing22g `--prompt-cache-file`: serializes prefix KV + full state;
  fresh-process restore TTFT 5.000 → 1.344 s at 4K prefix (−73%), ~−90% at
  27K; cap 32K tokens / 512 MiB payload; SHA-256 integrity, bitwise-identical
  logits verified
- mnemosyne cartridge concept: fingerprint-gated restore — config hash
  (engine version + model + layout + settings) invalidates snapshots,
  preventing silent corruption after upgrades
- quantfork: 100K-chat restore from NVMe 0.45 s vs ~50 s re-read;
  incremental save 126 MB vs 1.65 GB full
- cachekv fork: per-stage files, index-commit-last ordering, validation
  before overwrite, async writer overlapping next generation

## Why for tensorhive

Our prefill is 8.2 tok/s — a 2000-token system prompt costs 4 minutes EVERY
session. Agentic/coding workflows reuse long prefixes constantly. At NVMe
speeds a KV snapshot loads in seconds. This is the single biggest UX win
available for interactive use — bigger than any decode optimization for
prompt-heavy work.

KV size for Mixtral-8x22B: 56 layers × kv dims × ctx — int8 KV keeps it
modest (~200-500 MB for typical contexts — verify actual layout).

## Design

1. Snapshot format: header (magic, version, model hash, engine config
   fingerprint, kv layout description, token count) + token ids + KV blocks
   + sampling-relevant state.
2. Fingerprint: SHA-256 over (model file hash or first+last bytes+size,
   engine version string, dtype layout, kv type, rope/norm parameters).
   Mismatch → silent ignore (fresh prefill), never corruption.
3. Write path: async writer thread, bounded blocks (cachekv measured: writes
   bounded <40 MiB chunks), index/manifest committed LAST with its own
   checksum — partial writes never validate.
4. Read path: verify SHA-256 over payload, token-prefix match against the
   incoming prompt — longest-match prefix reuse, not exact-match only.
5. Incremental save: dirty-block tracking since last snapshot (quantfork:
   126 MB vs 1.65 GB).
6. CLI: `--kv-snapshot path` on generate/serve; auto-save on exit and
   periodic every N tokens; `TENSORHIVE_KV_SNAPSHOT_MB` cap.

## tensorhive integration points

- `src/engine.rs`: KV cache storage layout — currently per-layer blocks;
  need serialization order + reconstruction logic. The paged block-table
  design already exists for continuous batching — snapshot the pool.
- `src/main.rs`: CLI flags.
- `src/cont.rs`: server path — per-slot snapshots for conversation park.

## Validation

- bitwise logits comparison: restored session vs continuous session at
  several positions — must be bitwise identical (same dtype bytes)
- corruption resistance: truncated/bitflipped files never produce garbage
  output — must fail validation and fall back to fresh prefill
- measure restore time vs prefill time at 1K/4K/16K tokens

## Effort

1-2 days. The format/validation is careful work; the KV layout read/write
is mechanical.
