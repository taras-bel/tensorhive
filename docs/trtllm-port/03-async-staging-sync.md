# 03 — Async Weight-Staging Synchronization (device-side gates, no host syncs)

## Source

Verified in upstream clone:

1. `tensorrt_llm/_torch/moe/kernels/cutedsl_megamoe/helpers/helper_weight_ready_gate.py` — the MegaMoE weight-ready gate, documented verbatim in its docstring:
   - `terminal_flags`: a device `uint64[EP]` array published by the weight transport.
   - **Bit 63 = terminal error bit**; low 63 bits = generation counter.
   - A weight source is ready when error bit clear AND `generation >= expected_generation`.
   - Expected generation is a launch-time scalar OR a **device int64 cell read once by each polling lane** — cell writes ordered on the main stream before launch; weights immutable until launch completes.
   - Kernel-side wait: each scheduler CTA polls once immediately before first use, with `nanosleep(100ns)` backoff (`HELPER_WEIGHT_READY_POLL_SLEEP_NS`).
   - Timeout policy is compile-time: 120s (`HELPER_WEIGHT_READY_TIMEOUT_NS`), statuses WAITING/READY/TERMINAL_ERROR/INVALID_EXPECTED_GENERATION/TIMEOUT.
2. Dynamic EPLB uses the same ready-flag + generation-counter pattern (`hot_expert_weight_ready_*` symbols in `per_layer_dynamic_eplb/arena.py`, `custom_ops/cute_dsl_megamoe_custom_op.py`) so GEMM launches are stream-ordered without host synchronization.
3. `live_rows.py` — a single int32 device word encoding real-vs-padded rows, written host→device, read by kernels: the general pattern of **device-visible control words** as the host↔kernel contract.

## Why this matters for tensorhive

Our expert pipeline will be: SSD read → host row → H2D copy → GEMV consume, with prediction/prefetch making staging asynchronous. The naive implementation synchronizes the host (cudaStreamSynchronize or event query per expert) — thireus measured a single host-sync regression inside the expert pipeline at 8.70→9.25s per run, and vLLM loses half its decode performance to 5-6ms/step host overhead. The TRT-LLM gate pattern lets the consuming kernel *itself* wait for data, keeping the host completely out of the loop.

## Pattern to implement

```
Per GPU expert slot: one uint64 device flag (part of a slot-metadata array):
  bits 0..62: generation counter, incremented per fill
  bit 63: error/cancelled

Producer path (host, async):
  1. SSD read into pinned host row completes (IOCP/overlapped completion)
  2. enqueue cudaMemcpyAsync H2D on copy stream
  3. enqueue a small device write (cuStreamWriteValue64 or 1-thread kernel):
       flag[slot] = generation+1   -- stream-ordered AFTER the copy on the same stream

Consumer path (expert GEMV kernel):
  - prologue: one lane polls flag[slot] with nanosleep backoff until
      generation >= expected_generation (passed as kernel arg or read from device cell)
  - then proceeds to read weights — no host involvement, no event, no sync

Safety rules (from their docstring, copy verbatim):
  - weights immutable until consuming launch completes
  - expected generation written/ordered on main stream before launch
  - bit-63 error path so a failed read doesn't hang the kernel forever;
    on TIMEOUT/TERMINAL_ERROR the kernel must write a status word the host
    checks at the next natural sync point (end of layer or end of step)
```

## Integration points in tensorhive

- Slot pager design (vllm-port/02 leoustc + sglang-port/01 paged_experts): both use CUDA events + host tracking. The TRT-LLM gate is a **strictly better consumer-side mechanism** for the same slot lifecycle; use events for host-side bookkeeping (eviction safety) and the gate for kernel-side consumption.
- CUDA graph compatibility: because the wait is inside the kernel and the expected generation can live in a device cell, the whole consume step is capturable — matches their `cuda_graph_grouped_gemm` design goal. This matters later if we graph the decode step.
- Windows/WDDM note: device-side polling of memory written by copy engine is fine (same device memory); do NOT poll host memory over PCIe on WDDM without benchmarking (vllm-port/05 zero-copy is contested).

## Validation plan

1. Microbenchmark: copy-engine write → kernel-side flag poll latency vs event+host-relay latency. Expect ~5-20µs saved per consume.
2. Correctness: stress test with random generation wraparound, error-bit injection, timeout injection.
3. End-to-end: compare layer time distribution (p50/p99) with event-based vs gate-based consumption.

## Effort

2-3 days including microbenchmarks, as part of the slot-pager implementation (not standalone).

## Dead ends documented

- Host-side spin on event query per expert (their design explicitly avoids it; vLLM ecosystem measures the cost).
- Polling without backoff — nanosleep(100) is required to not hammer memory bandwidth; they picked compile-time policy deliberately.
- Do not make timeout a runtime knob — compile-time constant, simpler ABI (their explicit rationale).
