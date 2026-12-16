# 06 — Measurement discipline and the negative-results catalog

infernix `RESEARCH_NOTES.md` (786 lines) is the finest negative-results catalog in the program: every entry built, measured, and **not routed**, with explicit timing boundaries and the meta-rule "a one-side or single-kernel ranking is never used to move a route boundary". Combined with ninfer-3090's AGENTS.md honesty constitution, this is the measurement culture tensorhive adopts wholesale. Selected entries with direct bearing on our design — plus the WDDM trap catalog.

## 1. Dead ends that saved us months

| Tried | Measured | Verdict for tensorhive |
|---|---|---|
| PDL trigger at kernel *entry* | **10.4%/9.4% slower** at 16K/60K — early successors steal bandwidth from streaming kernels | if we ever use programmatic dependent launch: trigger *after* the main loop of streaming kernels (+2.5%/2.3% — the adopted form) |
| Bulk L2 prefetch (`cp.async.bulk.prefetch.L2`) during latency-bound kernels | **+24% latency — holds the grid hostage** | never bulk-prefetch into L2 from inside kernels; our prefetch belongs in the disk/tier layer |
| Fusing conv into GEMM epilogue | slower at every T (54.5 vs 52.2 µs at T=4…) | unfused materialized routes are fine; don't fuse for fusion's sake |
| Static fan-out draft trees | +14.6–23.8% ms/round at C=4/8 | (doc 05 — lattice or nothing) |
| Per-warp V decode removed (decode-once in smem) | ±2% wash — removed instructions were filling otherwise-idle issue slots | latency-bound kernels don't benefit from *fewer* instructions; occupancy/parallelism is the lever |
| FP16 P×V accumulation in INT8 verify | ±1–5% noise; kernel latency-bound at 33% occupancy, "no eligible warp in 62% of cycles" | **attention verify is latency-bound, not math-bound** — don't waste precision on it |
| INT8 u8 P×V attention | −8–11% per layer faster but **KL divergence doubles at long context** — probabilities below half a code step flush to zero | quantization wins must pass pre-registered KL gates (≤1.10× KL, ≤0.1pp top-1 — fixed *before* seeing results) |
| NVFP4 tile resize for more CTAs | unchanged — already ~75% DRAM peak | bandwidth-bound confirmation #5: when at roofline, only bytes matter |
| Rolling loop (`#pragma unroll 1`) | spills 176→8–16B, −3.7–4.9%/layer prefill | (positive, adopted — but note the inverse: unrolled nests enable ptxas pipelining; rolling loops can cost 1.44× elsewhere) |
| Their meta-lesson | probes disagreed with complete-Op measurements repeatedly | **we measure end-to-end token rate only**; microbenchmarks inform but never decide |

## 2. Hardware facts (RTX 5090, measured by infernix)

- 170 SMs, 96 MB L2, **99 KB smem/block cap** (repeatedly kills designs), ~1.7 TB/s DRAM.
- MMA rates: FP16/FP16-acc 508 TFLOPS, FP16/FP32-acc 254, E4M3-block-scaled 1013, INT8 IMMA 838 TOPS.
- Four-warp × 8-split attention **hung the GPU → TDR** — Windows TDR is a kernel-design constraint, not theory.
- PCIe 5.0 x8: pinned H2D 23 GB/s at 0.9 ms host-time per 5.4 GiB; pageable copies 13 GB/s with host held; CPU reads of host records 73–77 GB/s (6 threads).

## 3. The measurement constitution (distilled from three repos' AGENTS/CLAUDE/methodology docs)

1. **Every figure is a real measurement on that card at that scope.** Never extrapolate, round up, or carry across cards/builds. ninfer-3090 tags unmeasured cells "RTX 3090 NOT RUN" — the absence of a number is itself documented.
2. **Correctness gates speed**: a number is publishable only with correct output (byte-identical greedy or KL-gated), no thermal throttling during the run (sample `clocks_throttle_reasons.active` — discard throttled runs), fastest *valid* settings.
3. **ABBA ordering inside one lock/hold**; medians of 3+; report spread, not just best.
4. **Physical-bound sanity check on every number** — lmdeploy's 12,614 tok/s catastrophe happened because nobody divided bytes by bandwidth. tensorhive harness: 52.1 GB ÷ measured NVMe/DRAM rates ⇒ hard ceiling per configuration; any measurement within 2× of ceiling or beyond triggers automatic suspicion.
5. **Definitions precise to the denominator**: decode tok/s excludes prefill; acceptance = accepted/drafted summed (corpus) vs mean-of-ratios (phase) — never interchanged; three decode-rate definitions never share a column.
6. **Synthetic corpora lie for speculation** (doc 05: 326 vs 156!). Real-generation replay or nothing.
7. **Wall-clock per-request is not decode rate** — their own early bug folded HTTP time into "decode".
8. **Session-to-session GPU spread is real** (~9–10% on the same card): comparisons within sessions only.
9. Corrected measurements are documented, not deleted — the correction trail is part of the evidence.

## 4. Operational patterns worth copying

- **GPU lock**: `%TEMP%\ninfer-gpu.lock` held as an open `FileShare.None` handle — crash-proof mutual exclusion for benchmark exclusivity, no queue so poll fast (~0.5 s). Useful once we benchmark seriously alongside other work.
- **Host-only build tree** (`NINFER_HOST_ONLY=ON`): all host-side tests compile in minutes without nvcc; CUDA builds of everything take an hour and must never run while someone times the GPU. tensorhive already mostly-host (Rust) but the kernel/host split discipline applies to our build matrix.
- **Idle-time next-turn prefill** (infernix §7.9): 150 ms after the engine goes idle, render the conversation history exactly as the next request will and prefill it as a background request; cancelled at any real request within one chunk. On stripping templates (reasoning removed from history) ~37.5% of continuing turns re-prefill ~3,000 tokens otherwise. For tensorhive's agentic workload this is nearly free TTFT — schedule after the core loop.
- **Persistent disk write budget for SSD tiers**: `--ssd-context-gib-per-hour` default 8 GiB/h, continuous-refill bucket persisted across restarts — SSD endurance is a managed resource. Applies to any future tensorhive spill/checkpoint tier.
- **The fp32_row_codec**: lossless KV/state compression, 11.9% smaller, decode 20 GB/s×8 threads (faster than the NVMe) — compression of state for disk tiers is free when decode outruns the drive.

## 5. The WDDM trap catalog (single reference)

1. Pin room = `SharedSystemMemory` − NON_LOCAL usage − 1 GiB; page-locking beyond it fails (measured 76.61 of 95.8 GiB).
2. Device allocations count against commit charge; small pagefile ⇒ `cudaMallocHost` OOM even with free RAM.
3. `cudaMemGetInfo` lies; use `IDXGIAdapter3::QueryVideoMemoryInfo` + budget-change events.
4. Sysmem fallback is silent and several-times slower; watch for it (power draw signature; shared-memory counters).
5. `cuMemSetAccess` can return `CUDA_ERROR_NOT_READY` under budget pressure — treat as OOM.
6. TDR ~2 s: all in-kernel waits bounded below it; heartbeats on long host dependencies (10 s host heartbeat in infernix's fetch channel).
7. mmap + unbuffered reads on same file: 4× coherency tax — pick one per file.
8. Unbuffered submission can be *refused* (three quota errors) — retry protocol mandatory.
9. NTFS zero-fills past-valid-data writes synchronously — preallocate/allocate lowest-first.
10. `SetProcessWorkingSetSizeEx` hard minimum protects the host tier — but keep soft max above working set or it trims immediately.

Every one of these cost someone a multi-day debugging episode. They are now a checklist in our implementation order.
