# binarius study — the ninfer lineage commercialized, plus three new mechanisms

Source: `binarius-ai/binarius` (C++20/CUDA13, **AGPLv3** — read for ideas, never copy code), deep analysis of the full tree. Scan time ~90 minutes including one misdirected agent run.

## 0. Lineage identification — read this first

binarius is **the ninfer/infernix stack continued as a commercial open-core product** (LAST REMIX), not an independent implementation. Evidence: artifact magic strings are literally `NINFER\0\x03`/`NINPRT`/`INFXSTR1`; the qwen4_exp rung inside is the infernix Qwen3.8-Flash-Next machinery verbatim in design (HostExpertTier, DecayedLfu h=64, ExpertResidency, ExpertStream, `--expert-state`, `--expert-stripe`, the same DirectReadQueue with demand/prefetch classes). The genuinely new contribution is the **GLM-5.3-Flash rung** (321B MoE) with its own simpler offload stack and the CPU-expert arbitration rule.

Consequences: (a) everything already documented in ninfer-port/01-07 is **independently revalidated** — the same architecture now carries a 321B commercial product; (b) the license hardened to AGPL — for code-level borrowing use the Apache-2.0 infernix lineage instead; (c) only the deltas are documented here.

## 1. The measured 321B calibration point

GLM-5.3-Flash: 321B MoE, 42 MoE layers × 288 experts = 12,096 routed experts at ~14 MiB/page (Q4-ish exl3). On one RTX 5090 + RAM + SSD:

- decode **8.4 tok/s** all-GPU-misses → **12.4–13.0 tok/s** with CPU experts on (+51–55%)
- bus copies per request **36,122 → 6,933 pages (−81%)**; CPU serves 26,293 of 95,424 expert evals (27.5%)
- first request ~2 min while the RAM tier warms from disk; startup 1–2 min; 131K–262K context

For tensorhive calibration: they run **321B** at 13 tok/s on a desktop 5090. Our target is a 141B-param model with 45 GB of experts — every architectural piece they validate applies to us with more headroom. The performance gap between us and them is not architectural permission but implementation.

## 2. The expert_split arbitration rule — crown jewel of this scan

`src/models/offload/expert_split.h` + docs/cpu-experts.md — the best-designed CPU/bus arbitration in the program. Properties worth copying exactly:

1. **Pure function** of (window, pages-on-card, usage counts, tier sizes) — no clocks, no runtime measurement; same inputs → same split, testable as a unit (`expert_split_test` verifies the whole plan matrix on CPU alone).
2. **The cost model**: time(split) = max(CPU-time for its share, bus-time for the rest); choose the minimizing split; ties go to the CPU because a CPU-served miss evicts nothing. Constants *measured once*: bus 14.4 GB/s flat regardless of copies in flight; CPU team 13 GB/s per worker, saturating 41–45 at 4+ workers (memory-bound), **32 GB/s when the bus is simultaneously active** — the shared-memory-contention correction is the non-obvious measured input. Env overrides, fixed per run.
3. **Ordering**: fewest-calls-first (8 rows per call amortize tile decoding — a call of 8 rows reads 15–30% fewer bytes/sec, quantified), then least-used, then lowest-id. Consequence: the CPU permanently absorbs the cold tail; hot experts promote to the card. The cold/hot separation emerges rather than being designed.
4. **Cache-policy interaction**: CPU-served experts are *invisible* to the card's LRU/LFRU (never touch the order), but usage counts still record them — the policy doesn't waste slots on experts the CPU serves well, yet the statistics stay complete. This is the precise refinement of GEC's "frequency counts router-demand only".
5. **The 32-token window cap**: wider windows send everything over the bus — one page copy beats many CPU calls once rows-per-expert is high. Prefill/decode asymmetry encoded in one constant.
6. **Tier-slot coupling**: the CPU's share is capped by host-tier free slots minus preload-resident pages minus one slot left for the bus. Memory pressure degrades the CPU lane gracefully to the all-bus fallback.

## 3. Three genuinely new mechanisms

1. **Layer-walk eviction override** (`expert_page_pool.h:115-122`): during long prefill each layer walks nearly every expert, and plain LRU evicts exactly what the next layer needs. In walk mode a miss evicts the page *whose layer comes round last*. Simple, prefill-specific, obviously correct once stated — our prefill streaming must implement this or lose to LRU pathology. Relates to weaver's LFU-prefill-pollution problem: all three findings say **prefill and decode need different cache semantics**.
2. **`queue_guess` micro-prefetch** (`cpu_expert_route.h:94-104`): using the *previous layer's router logits* (information that already exists — no prediction!), the ~8 most likely next-layer experts get warmed into CPU cache/memory. Covers ~63% of a layer's misses. This threads the needle of the weaver prefetch-death finding: it's not speculative disk traffic — just memory-hierarchy warming of pages already RAM-resident, costing nothing on wrong guesses, driven by real information rather than transition statistics. The legitimate middle form of prefetch.
3. **`cudaGraphConditional` device-side branching** (`core/decode_graph.h`): capture chains where each step body is inside a conditional IF node whose gate is set by device values (acceptance probabilities, step limits) — speculation control flow *inside* captured graphs without host round-trips. Beyond anything in the program; relevant when our speculation implementation matures.

## 4. The exl3 exactness architecture — technique transferable to Q2_K

`e3a16` reference: 16×16 tiles, Hadamard-rotated blocks, shared exponent + 14-bit integer values, **exact int64 accumulation**. The wide GPU route trick: split int14 activations and codebook values **into int8 limbs and combine four `mma.m16n8k32.s8` tensor-core MMAs so the integer sums reconstruct exactly** — bit-identical to the scalar oracle *while using tensor cores*. This is the general technique our Q2_K kernels need: exact integer domains composed into MMA instructions, with reduction order canonicalized. Their narrow/wide bit-identity is a design constraint from day one, matching ninfer-07's GGML-format exactness proof. Two independent exactness architectures now exist; the requirement is standard practice, not exoticism.

## 5. Windows observations

- DirectReadQueue is **Windows-first**: full IOCP/`ReadFileScatter`/`CancelIoEx`; POSIX is the degraded fallback (4 preadv threads, no cancellation, no timeouts). Validates ninfer-01's priority-queue design a second time, same lineage.
- WSL2 note: `dxcore_adapter` reads the same WDDM budget facts under WSL2 via DXCore — irrelevant for our native path but worth knowing the constraint travels.
- Measured pin room on RTX 5090 repeated: shared-system 76.61 GiB, locking fails at 76.07 — same numbers as ninfer-01, now from a second source tree.

## 6. Banked deltas for the implementation program

1. expert_split cost model — implement as pure function with measured constants, unit-testable; the 32 GB/s-shared constant re-measure on our box (PCIe5 + DDR5 will differ)
2. layer-walk eviction override — mandatory for prefill streaming
3. queue_guess-style warming — cheap, legal, defer to phase 3
4. int8-limb exact MMA composition — technique for Q2_K tensor-core kernels
5. Everything else in the tree is already covered by ninfer-port/01-07 — the convergence is itself the signal
