# 02 — Copy-Engine Lanes and Completion Discipline (verified in clone)

## Source

`rust_kv/kv-tier-connector/src/lane.rs` (243 lines), `copy_engine.rs` (628), `connector.rs` (1,741), `transfer.rs` — all citations verified by hand against the local clone.

## Verified design facts

### 1. The lane model — cheap bookkeeping on caller thread, I/O on background lanes

`connector.rs:18-22` (doc header): load/offload run on the caller thread doing ONLY cheap host block-pool bookkeeping, then hand H2D/D2H copies and disk I/O to background Rust OS threads (lanes), returning immediately with a transfer handle. "blocks are pinned at submit and freed by `reclaim` on the scheduler thread".

`lane.rs` verified structure: `POLL_INTERVAL = 500µs`; a `Pollable` trait with `is_ready() -> bool` that **never blocks**; work items are `RunFn` (produces a `Box<dyn Pollable>`) + `on_complete` continuation. This is the minimal correct shape: no futures/await machinery, no locks on the hot path, completion by polling atomics.

**tensorhive mapping**: exactly how the expert pipeline should be shaped — routing decision + slot assignment on the decode thread (microseconds), SSD read + H2D copy on lanes, completion polled once per layer boundary. trtllm-03's device-side gate then removes even the poll from the critical path for GPU consumption.

### 2. Duplex aux streams — verified

`copy_engine.rs:23-25`: each device has TWO aux streams — onload (H2D) and offload (D2H) — owned by their respective lanes. Never shared, no lock needed. `:170-174`: one H2D aux stream per onload lane, "so two in-flight host hits do not enqueue on the same stream".

### 3. One-copy-in-flight per lane — the copy-engine scheduling rationale

Documented in their Python connector docs: each copy lane does blocking `memcpy` + `cuStreamSynchronize` per block on its dedicated stream. Deliberately one in flight because **"copy-engine scheduling ignores CUDA stream priority"** — keeping exactly one copy in flight yields the shared copy engine back to the forward pass after every block, never starving the compute stream's own small copies. Default `num_h2d_onload_lanes = 1`; 2 only to overlap two host-hit onloads.

**Critical for tensorhive**: our expert H2D copies are ~100MB monsters competing with small control copies. Rule: chunk large expert copies into segments (they use block granularity; for us perhaps 8-16MB chunks) and interleave at chunk boundaries so control traffic is never starved behind a 100MB monster. Validate with measurement — the copy-engine arbitration on consumer GeForce may differ from datacenter cards; this is a microbench item.

### 4. Compute-event handoff — the race they hit in production

`copy_engine.rs:177-206` verified: compute-stream events are recorded on the MAIN thread (`record_compute_event`), packed into a structure, and lanes call `wait(streams)` — `stream.wait(event)` per device — before copying. Background: with overlap scheduling, a D2H on an aux stream raced main-stream writes to the same block → flaky `CUDA_ERROR_ILLEGAL_ADDRESS` on 8×B200. Fix: aux waits main.

**tensorhive rule**: any eviction-time D2H (if we ever write back computed data) or any copy touching memory the compute stream writes must event-chain: record on compute stream, wait on copy stream. Never assume submission order across streams implies execution order.

### 5. Completion contract — cheap poll, pin-until-done

Their `KVConnectorTransfer` protocol: `is_complete()` must be "a cheap, side-effect-free poll (plain atomic / cudaEventQuery-style), safe to call every scheduler iteration". Disk ops complete via `Arc<AtomicBool>` with Release-store/poll. In-flight transfers pin destination blocks; eviction skips pinned; `reclaim` on the scheduler thread frees pins after completion.

### 6. Ordered maintenance jobs on the I/O lane

`TieredConnector::touch` refreshes host-tier recency synchronously but hands disk-tier recency refresh to the disk-write lane **as one ordered job** — "the lane applies a touch before any write-through submitted after it, so later evictions see the new recency." Index maintenance rides the ordered lane queue instead of taking locks on the hot path.

**tensorhive mapping**: LRU/recency updates for the disk-resident index and the RAM tier should be posted as ordered jobs to the I/O lane rather than updating shared index structures under lock in the decode step. This composes with mlxlm-01's recency+frequency counters: increment on lane, not on decode thread.

## Integration points

- Slot pager (vllm-02) implementation adopts: lane.rs Pollable shape, duplex streams, chunked monster copies, pin-until-poll.
- Expert eviction (sglang-01/strata-05): compute-event chaining, lane-ordered recency.
- Coexists with trtllm-03 device gates: lanes manage host-side staging + H2D; device gate guards consumption. The lane's completion poll is still needed for slot recycling/eviction safety.

## Validation plan

1. Microbench: copy-engine preemption behavior on RTX 5090 Laptop — measure small-control-copy latency behind (a) one 100MB in-flight copy vs (b) chunked 8MB copies. Determines chunk size.
2. Race stress: synthetic test of cross-stream copy without event chaining — confirm the failure mode exists on our stack, then confirm chaining fixes it.
3. p50/p99 layer-time comparison: completion-by-poll vs device-gate consumption (trtllm-03 validation overlaps).

## Effort

2-3 days as part of the pager implementation. lane.rs + PriorityPool ports are each under 150 lines of Rust.

## Dead ends documented

- Enqueueing copies from multiple lanes onto one shared stream (ordering surprises; they pay one stream per lane).
- Relying on CUDA stream priority for copy-engine arbitration (ignored by the hardware scheduler — their production lesson).
- Callback-based completion on the scheduler thread (their contract is poll-based for a reason: no reentrancy, no lock inversions).
