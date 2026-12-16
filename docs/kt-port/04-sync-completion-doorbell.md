# 04 — CPU↔GPU Completion Signaling: doorbell words vs host callbacks

## Sources

- cfao_new fork (`kt064-glm52`): device-side completion words + GPU doorbell.
- upstream: `cudaLaunchHostFunc` stream-callback mechanics (verified) + the SyncArgs UAF fix.
- thymos2027: stack-allocated SyncArgs, GIL-release bindings.
- Converges with trtllm-03 device-side gates — now validated by a second independent production implementation.

## The cfao mechanism (most interesting)

Pinned `cudaHostAlloc(Mapped|Portable)` control words; a CPU task writes `1` as its last act; the GPU waits via **`cuStreamWaitValue32` memop** instead of `cudaLaunchHostFunc`. Doorbell: 80 per-layer words + batch-word + kill-word, one core-pinned dispatcher thread polls and dispatches — replaces 2 host-function submits per layer. **Works with CUDA graphs because memops are capturable; works on Windows CUDA identically** — driver memops and mapped pinned memory are portable primitives, unlike everything else in these forks.

**tensorhive application**: when the CPU expert lane produces output consumed by GPU (merge step), or when disk-read completion must release a GPU consumer:
1. CPU/Rust writes completion word in pinned mapped memory
2. GPU stream waits with cuStreamWaitValue32 (or cuStreamWriteValue32/WaitValue pair)
3. No host round-trip, no callback scheduling latency, graph-capturable

Compare trtllm-03's kernel-internal poll: same primitive family. The memop variant is cheaper (no kernel prologue poll) when the waiter is the stream itself rather than kernel logic.

## Upstream host-callback mechanics — the gotchas they hit

1. **SyncArgs lifetime**: cudaLaunchHostFunc args captured into a CUDA graph must live forever; eager callbacks self-free via `owned` flag + `cudaStreamIsCapturing` check. UAF otherwise. (vproxy fix)
2. Host-side drain can race ahead of stream callbacks — double-buffered pinned slots (`layer_idx % 2`) are the mitigation (upstream `experts_base.py:645-660` warning).
3. thymos2027: stack-allocate SyncArgs (no per-token heap alloc); GIL released during sync (Python-only concern).

## The protected_k correctness landmine (cfao, mandatory reading)

`select_deferred_experts` clamps `num_experts_per_tok − max_deferred` — when deferral ≥ topk, the clamp hits 0 and EVERY expert becomes deferred: the whole layer's MoE output silently shifts one layer downstream. Their test: 16/16 wrong outputs vs 0/16 after clamp min=1. **If tensorhive implements deferred experts: `immediate_k >= 1` always, enforced in the type or asserted.**

## Integration points

- Rust CUDA layer: use cudarc/cust driver-API memops for stream-ordered completion of CPU-side work.
- Slot lifecycle: pinned completion words allocated with the slot pool at startup.
- Deferred-expert clamp: assertion at config validation time.

## Validation

1. Microbench: host-callback latency vs memop-wait latency on our Windows/WDDM stack — WDDM batching may affect both differently; measure before committing (vllm-06 principle).
2. Graph-capture test if decode ever gets CUDA-graphed.

## Effort

Half day for the primitive + microbench; integration with pager/CPU lane when those land.
