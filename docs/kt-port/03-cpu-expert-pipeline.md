# 03 — CPU Expert Pipeline: per-expert DAG, deferred experts, kernel ceiling

## Sources

- Upstream ktransformers (deep-dive agent, verified): `llamafile/moe.hpp` forward_one/forward_many, `cpu_backend/worker_pool`, `experts_base.py` deferred experts.
- chenmz00 fork: `worker_pool.cpp` `do_expert_dag_job`, `amx/fp4-moe.hpp` packed-record layouts — Xeon 8368 + RTX 3090, measured ~800 tok/s prefill / ~25 tok/s decode single-request on DeepSeek-V4-Flash.
- thymos2027 fork: bandwidth-wall analysis, spin-pool discipline, routing telemetry.

## 1. The upstream pipeline (verified facts)

- Decode expert compute: input quantized once to Q8_0 (vec_dot type), then work-stealing jobs of `m_block=64` row-tasks; gate+up fused, SiLU-mul inline, intermediate re-quantized immediately, down GEMM iterates all activated experts per output slice with routing weights inline.
- Overlap mechanism: `cudaLaunchHostFunc(stream, ...)` inserts CPU expert work as a host callback in GPU stream order — CPU MoE fires after input D2H while subsequent GPU work proceeds. Pinned double-buffered slots (`layer_idx % 2`).
- Deferred experts: `select_deferred_experts` splits top-k by score — highest scores immediate, rest deferred; `sync(allow_pending=1)` lets deferred compute outlive the layer boundary, merged next layer. **springrain measured the ceiling of this overlap: +61% decode (36→58 t/s) — and rejected it as approximate/lossy.** For us: approximation-free since we defer disk READS, not compute correctness — different use, same machinery.

## 2. chenmz00 per-expert W13→W2 DAG — the pipelining refinement

Their replacement for flat work-stealing: stage1 = all W13 (gate/up) tiles of ONE expert; stage2 = that expert's W2 (down) tiles **unlocked the moment its own stage1 finishes — not after a global wave barrier**; join merges per-part outputs. Bounded-CAS claiming because "an unconditional fetch_add after tasks run out turns dependency waiting into a cache-line write storm"; idle workers `_mm_pause` and sample the clock 1/4096 polls (**50.9% of decode cycles were `__vdso_clock_gettime`** in a 94-thread spin pool — measured!).

**tensorhive application — the key adaptation**: under disk streaming, experts ARRIVE at different times. A global barrier wastes the arrival skew; per-expert completion granularity lets each expert's compute start the moment its bytes land. This is the compute-side mirror of the I/O pipeline: expert-level pipelining end-to-end. Our E=8 top-2 (vs their 256 top-8) means fewer, bigger units — the DAG degenerates to per-expert chains, which is simpler and still correct.

Also theirs: packed records with inline scales = one contiguous read per expert, no second scale file — matches sglang-01 repacked layout exactly (convergent).

## 3. Kernel efficiency ceiling — why kernel work is NOT the first lever

thymos2027 measured: CPU experts reach 91-96% of measured DRAM roofline; at that point every kernel optimization is capped at single digits. springrain: kernel diffs ≤5%, bytes/param dominates. exl3-01's paired-row +15% and similar tricks are real but second-order.

**tensorhive ordering confirmed**: bytes-touched reduction (placement, dedup, cache) ≫ bandwidth utilization (merged aligned reads) ≫ kernel micro-optimization. This is now confirmed by every study that measured it. Kernel work slots in only after the tier system exists.

## 4. Spin-pool discipline (thymos2027, measured)

- Workers spin ~50ms then park on condvar — decode submits get spin-wake latency, idle pool sleeps.
- `kt-cpuinfer=128` (all cores, zero reserved) → 6-14× spin-preemption cliff — **leave OS headroom: threads = physical cores minus 2**.
- Cacheline-separate hot atomics (`alignas(64)`), caller thread is worker 0.
- exl3-01 already established: threads = physical cores, no SMT siblings. Convergent.

## 5. Routing telemetry inside the kernel path (thymos2027)

Lock-free per-expert atomic tallies + hit/zero-miss step counters consumed via atomic exchange at ~0.061ms/token cost. tensorhive's trtllm-02 telemetry should use exactly this shape (Rust: atomics, periodic drain).

## 6. forward_one vs forward_many crossover at qlen=12 (thymos2027, measured)

Token-count crossover where batched expert compute beats single-token path: qlen 12. For speculation verify windows (k=3-5) we stay in the one/small-batch regime — but chunked prefill crosses it. Recorded as a calibration point for the expert-major prefill design.

## Integration points

- CPU expert lane in tensorhive = the miss-tolerance mechanism (GEC rule: miss → CPU fallback compute over direct-read weights, never block on slot copy). Implements with per-expert chains from the DAG pattern.
- Deferred split: defer disk READS for lower-scored experts rather than compute — approximation-free.
- Worker pool: reuse the existing Rust threadpool, add spin-then-park + headroom discipline.

## Validation

1. Microbench thread-count sweep once CPU lane exists: expect cliff beyond physical−2.
2. Measure: deferred-read overlap benefit vs demand-only in the MESH A/B.

## Effort

CPU lane: 2-3 days after MESH skeleton exists. Not phase 1.
