# exllamav3 Fork Research — Implementation Plan for tensorhive

Companion to `docs/strata-port/PLAN.md`. Source corpus: all 367 forks of
turboderp-org/exllamav3 (compare-scanned, 36 with own commits, 26 cloned, 25 diffs analyzed
by 5 parallel agents) **plus upstream exllamav3 master itself**, which now contains a mature
CPU-MoE offload subsystem that is directly relevant — more relevant than most forks.

Research data: `D:/infer_research/exl3_forks/` (forks_db.json, compare_db.json, diffs/, repos/).
Full fork report matrix in the agent analyses; this directory distills what applies to tensorhive.

## Why this matters differently than strata-port

Strata forks taught us **disk/I/O-level** lessons (lookahead, scheduling, exchange rotation).
exllamav3 forks teach **compute-and-residency** lessons: how to execute experts on CPU fast,
how to decide *which* experts live where, and — critically — the first **honest measured
reality of speculative decoding on MoE** (ornith's retracted 91 t/s claim, real 1.25x;
the verify-parity kernel-family problem nobody else documents).

Upstream exllamav3 master already ships: persistent-worker CPU expert pool with job rings
(`exllamav3_ext/cpu/moe_handoff.h`), affine-codebook int8/VNNI expert GEMV kernels
(`cpu/moe_mul1.cpp`), promote-on-miss dynamic GPU/CPU placement
(`modules/block_sparse_mlp_cpu.py`), and GPU-streamed prefill hybrid (`EXL3_MOE_STREAM_*`).
tensorhive differs in format (GGUF Q2_K vs EXL3 trellis) and language (Rust vs Python/C++),
but every architectural pattern transfers.

## Consolidated technique ranking

| # | Technique | Sources | Expected value | Effort | Doc |
|---|---|---|---|---|---|
| 1 | Paired-row integer dot products in CPU expert GEMV | danielusg (job 344→218µs, decode +15%) | high — halves integer work at 2-bit | low-med | 01 |
| 2 | Decode-phase-weighted expert placement histograms | danielusg (hit 0.843→0.945, +15%) | high — fixes *which* experts are resident | low | 02 |
| 3 | Expert streaming ring state machine (ready/consumed fences, span coalescing, copy-ahead) | masterlego KV-stream, duyyudus (+5-11% prefill), qlora expert_stream | high — converts serial misses to overlap | med | 03 |
| 4 | Verify-parity harness + cost-aware draft windows | ornith, trisert (+38% ndt3), glm4x (ndt1), echowarp | high when MTP lands — and prevents wasting effort on deep drafts | med | 04 |
| 5 | fp16 MMA accumulate + Blackwell kernel fixes (sm_120) | echowarp (+6-14%), duyyudus (-9-12% latency) | med-high for GPU-side compute | low | 05 |
| 6 | Exact-size pinned slabs + raw cudaMemcpyAsync + memop flags | kytael, trisert (1-8ms silent staging bug), upstream | med — prerequisite for PCIe zero-copy (strata 04) | low | 06 |
| 7 | Page-cache hygiene: prefetch-ahead + cache-hit fast path | vcruz fadvise, yeasah RWF_NOWAIT, danielusg DONTNEED | med — must reconcile with measured NO_BUFFERING negative | low | 07 |
| 8 | CPU kernel micro: SW prefetch ~12 tiles ahead, physical cores only, packed in-kernel decode | halfbit (+3-9%), trisert (SMT hurts), upstream | med | low | 01 |
| 9 | int4 KV attention w/ Hadamard rotation | echowarp (1.82-1.88x capacity, +14-16% decode at 128k+) | low now — KV is 224MB, not bottleneck; document for long-context future | high | 08 |
| 10 | Persistent cooperative MoE kernels (atomic queue) | duyyudus (1.5-2.2x kernel), arbidev coop2 | low for us — disk-bound; revisit after I/O fixed | high | 05 |

## Phase plan

### Phase A — CPU expert execution (days, independent of strata plan)
tensorhive computes cache-miss experts on CPU today with plain per-row kernels.
1. Doc 01: paired-row integer kernels, software prefetch, physical-core pinning.
2. Validate: isolated GEMV bench + e2e decode trace (`MOE_PROF` decomposition).

### Phase B — placement intelligence (days, merges with strata 05)
1. Doc 02: dual decode/prefill histograms, decay, per-layer quotas, stats persistence.
2. Doc 03 pieces that are cheap: span-coalesced reads, end-cursor publication ledger.
3. Validate: hit-rate on the uniform-routing Mixtral workload; expect modest gains
   (our routing is near-uniform — honest ceiling applies, see strata report).

### Phase C — speculation done right (the big lever, 1-2 weeks)
Every fork agrees: speculation is the largest decode lever for a disk/residency-bound engine
because accepted tokens amortize expert fetches. But ornith proves naive deep drafts fail.
1. Doc 04 FIRST: build the verify-parity harness (forced-proposal oracle) before any draft head.
2. Cost-aware window selection driven by measured round-cost table.
3. Then evaluate draft mechanisms: ngram-SAM (upstream, no training needed!) vs Flash-Next MTP.

### Phase D — GPU kernel polish (as needed)
1. Doc 05: fp16 MMA accumulate on sm_120 (1-line class change, +6-14%).
2. Doc 06 prerequisites for strata 04 PCIe zero-copy.

### Deferred with justification
- int4 KV attention (doc 08): KV is 224MB — irrelevant until long-context focus.
- Persistent coop MoE kernels: disk-bound; compute is 10% of decode time.
- Mixed-K per-expert bitrates (vcruz): enables future hot=Q4/cold=Q2 — revisit after tiers stabilize.
- fp8/fp16 prefill re-tuning: prefill is memory-bound at 8.2 tok/s, not ALU-bound.

## Cross-cutting contradictions resolved

1. **NO_BUFFERING negative result vs danielusg DONTNEED**: not the same operation. See doc 07 —
   the correct Windows mapping is prefetch-into-managed-slots + hint-based cache eviction,
   not bypassing the cache for reads we don't manage.
2. **SMT: halfbit says SMT siblings hurt, upstream uses them for overflow**: measure on 285HX
   (P+E cores complicate this — physical-core-first ordering needs adaptation, doc 01).
3. **Deep speculation drafts**: orchastrated hype vs measured reality — doc 04 is the filter.

## Validation discipline (from arbidev/trisert measurement culture)

- Every kernel change: isolated bench + e2e + bit-exactness or KL check.
- Profiler overhead check: danielusg measured EXL3_SPLIT_PROF itself costing 10-15%.
- Cost tables measured on THIS machine, per phase (decode vs prefill economics differ).
