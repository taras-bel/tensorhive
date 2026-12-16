# 01 — Rust Inference-Server Engineering Lessons (oliveagle hard fork)

## Source

`oliveagle/lmdeploy` (+2140 commits), `lmdeploy-rust-server/` + `docs/PRD_RUST_API_SERVER.md` + `.research/` analysis docs, analyzed in depth. Their context: Rust API server wrapping the C++ TurboMind engine through a hand-written versioned `extern "C"` API. All numbers below are *claims* — see doc 03 for why they must be treated as directional, not exact.

## Directly transferable patterns

### 1. Event-sync deferral (their measured/expected 5-10% TTFT)

`docs/event_sync_optimization_implementation_20260601.md`: defer `event.sync()` on the input-ids H2D copy until just before the forward call, letting CPU-side config preparation overlap the DMA transfer. Applied in 4 functions.

**tensorhive analog**: our expert H2D copies should be issued async as early as the routing decision is known, and synchronized only immediately before the consuming GEMV — CPU-side work (next-layer router computation, gather bookkeeping) overlaps the DMA. This is the same overlap philosophy as the SSD prefetch lookahead, one tier up. Note this is exactly what trtllm-port/03's device-side gate achieves more thoroughly; event-deferral is the cheap intermediate step.

### 2. Hidden sync audit (~5% loss each)

Their root-cause analysis found `cudaGetLastError()` after every kernel (240+ per forward) blocking the driver's async scheduling. In Rust+cuda, audit for: synchronous `memcpy` instead of async, `cudaDeviceSynchronize` in debug paths, event query spin loops, and implicit syncs from memory allocation (cudaMalloc on hot path synchronizes in many driver versions). Keep all error checks behind a cfg feature flag in the hot loop.

### 3. RequestPool / preallocated everything (2-3%)

Pre-created request slots + input/output tensor buffers acquired from a pool, never allocated on the hot path. **tensorhive rule**: expert slot buffers, pinned staging rows, and completion channels are all preallocated at startup; the token loop performs zero allocation. This is already the design intent of the slot pager (vllm-port/02) — this data point confirms it matters measurably.

### 4. Non-blocking completion plumbing

Token callbacks use `try_send` into an mpsc channel — a full channel must never stall the engine thread. Completion signaling via `Arc<(Mutex<bool>, Condvar)>` with `wait` (not `wait_timeout` polling) — replacing a polling loop gained a claimed 3-5%. **tensorhive analog**: disk-read completion callbacks (IOCP) must never block the I/O thread pool; decode-step completion should be condvar/event-driven, never polled. They also left a 1ms `get_streaming_state` poll in one path — documented as a mistake; at 1150ms/token a 1ms poll is negligible for us, but at the *per-layer* boundary (20ms) it is not.

### 5. Zero-copy tokenizer input path

tokens → `cudaMallocHost` pinned buffer → `cudaMemcpyAsync` H2D on dedicated stream → CudaEvent. Standard, but note the discipline: pinned staging is owned by the pool (pattern 3), reused every step.

### 6. FFI boundary design (if tensorhive ever embeds foreign kernels)

They rejected PyO3-embedded-Python in favor of a versioned C API (`TM_API_VERSION`, explicit error-code enum, create/forward/destroy symmetry). tensorhive is pure Rust+CUDA — the lesson applies at the CUDA driver-API boundary instead: version your kernel ABI expectations, keep a narrow explicit surface.

### 7. Parallel weight-loader divergence = #1 correctness hazard

Their FFI weight loader silently skipped all 2055 tensors (slot-name mismatches), then crashed downstream. A QKV-fusion transpose loop had an uninitialized variable. **Rule for tensorhive**: any rewrite of the GGUF loading/layout path (e.g., the repacked per-layer expert files of sglang-port/01) must be differentially tested per-tensor against the reference loader — byte-exact comparison on a sample of every tensor class, automated, in CI.

### 8. fflush-in-hot-loop (~0.2ms/tensor, 100-200ms/model load)

Their measured weight-loading bottleneck was debug `fflush(stderr)` calls, not I/O. At 448 expert selections per decode token, a stderr flush per expert read/write in tensorhive would cost ~90ms/token — nearly 10% of the budget. Rule: batched/interval logging in the tier system, never per-event flushes.

## What did NOT work / is irrelevant

- CUDA Graph FFI: stubs existed but were never implemented; estimated +20-30% but unverified. At batch=1 disk-bound, CUDA graphs are irrelevant to tensorhive anyway (I/O, not launch overhead, dominates).
- The gRPC/HTTP serving stack (axum/tonic) — useful only if tensorhive grows an OpenAI-compatible API later; orthogonal to performance.
- Decode +28-42% claim "from dropping Python GIL" — irrelevant, we never had the GIL; our Rust baseline already captures this.

## Validation plan

- Sync audit: `nsys` or manual review of the token loop; measure end-to-end step time variance before/after removing any sync found.
- Event deferral: implement when the slot pager lands; measure p50/p99 layer time.
- Differential loader test: part of sglang-port/01 implementation, not optional.

## Effort

Audit + logging discipline: hours, can be done immediately and independently. Event deferral: folded into pager implementation.
