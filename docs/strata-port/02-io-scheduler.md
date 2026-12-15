# 02 — I/O scheduler: byte budget, deadlines, batched contiguous reads

## Source

- upstream `expert_source.cpp:1216-1411` — `io_budget_now`, `io_window_tick`,
  `warm_scored` with confidence bar rising under queue pressure
- cascade `tiered_source.cpp:634-690` — `read_into_many` merging contiguous
  expert blobs: measured 2.3 GB/s at 2 MiB requests → 6.6 GB/s at 8 MiB
- upstream queue depth 256/thread, request merging up to 32 MiB, gap merging
  ≤1 MiB on Windows

## Problem in tensorhive today

- Production reads achieve 5.4-6.7 GB/s vs 13.1 peak (moe-layer telemetry:
  cpu1 layer = 109 MB in 20.27 ms → 5.4 GB/s; cpu2 = 218 MB in 32.5 → 6.7)
- Reads are per-expert parallel but per-matrix serial within an expert, and
  there is no cross-expert merging: gate/up/down of one expert are adjacent
  in the GGUF only within their own tensor — but different experts of the
  same tensor ARE contiguous (expert dimension is the outer one — verify
  gguf layout!). If experts E and E+1 are both missed, their byte ranges in
  `ffn_gate_exps` are adjacent and can be read as one span.
- No budget: lookahead prefetch (doc 01) would compete with demand reads
  without a scheduler.

## Design

### Part A: merged contiguous reads (cascade pattern, hours)

1. At miss resolution time in `engine.rs`, sort all missed (layer, expert)
   keys by tensor byte offset *within each matrix* (gate, up, down separately).
2. Adjacent experts in the same tensor merge into single positioned reads up
   to 8 MiB-32 MiB per request (cascade sweet spot 8 MiB, upstream cap 32 MiB).
3. Verify GGUF layout first: `ffn_gate_exps` tensor layout is
   `[n_expert, rows, cols]` — expert-major outermost, so expert e and e+1 ARE
   contiguous within the tensor. Confirm offset arithmetic in gguf.rs.
4. Keep the existing 8 MiB × N-thread chunk parallelism inside merged reads.

### Part B: budgeted scheduler (upstream pattern, rest of the day)

```
io_budget_bytes = measured_bw (EWMA) × threads × window_time × frac × scale
```
- `measured_bw`: EWMA of bytes/second actually read by workers
- `window_time`: EWMA of decode window (token) duration
- `frac`: 0.5-0.7 headroom target
- `scale`: feedback controller — shrinks ×0.7/window (floor 0.05) when
  useful-bytes ratio < target, grows ×1.1 (cap 1.0) when above
- each prefetch job carries: confidence, byte cost, layer-epoch deadline
- confidence bar rises with queue pressure: `bar = minconf + (1-minconf)×pressure`
- stale jobs (deadline passed) dropped at worker pickup time

### tensorhive integration points

- `src/tier.rs`: `read_range_parallel` gains a multi-range variant
  `read_spans_merged(&[(path, off, len)])` — sorts, merges, parallel-chunks.
- `engine.rs` miss-resolution block (the rayon par_iter over miss keys)
  replaced by scheduler-aware batch read.
- New `IoScheduler` struct in tier.rs owning budget state, ticked per token.
- Telemetry: `ssd_bytes/token`, `io_useful` ratio, queue depth — extend the
  `[tok]` trace line.

## Validation

1. Microbench first: re-run `examples/coldread.rs` pattern with merged spans —
   expect to close from 6.7 toward 10+ GB/s in production conditions.
2. Then e2e decode measurement. Success: decode +20% minimum from merging
   alone (before lookahead even lands).
3. Budget correctness: with lookahead shadow-off, io_useful should stay ~1.0
   (all demand reads are useful); with prefetch on it drops — controller
   should stabilize it near target 0.6-0.7.

## Effort

Part A: half a day incl. layout verification. Part B: half a day. Validation: half a day.
