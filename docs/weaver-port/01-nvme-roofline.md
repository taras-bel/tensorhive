# 01 — The NVMe measurement corpus

Source: weaver `DESIGN.md` §10 (lines 321–464, verified), `bench/nvme_bench.c`, `bench/pipeline.cu`. All measured on a Micron 3400 1TB Gen4×4, ext4, `O_DIRECT`, 2026-11-08. This is the most careful consumer-NVMe-for-inference measurement set in the entire research program — and several of its lessons invalidate naive benchmark designs, including ones we have already run.

## 1. The SLC trap — the benchmark-hygiene correction of the year

A freshly written file is served from the drive's dynamic SLC write cache: **6.28 GB/s**. The *same file*, same 2 MiB random reads, same depth, **twenty minutes later** (after the drive folded it to TLC): **3.22 GB/s**. Same access pattern, same extents, same link — only the physical media changed. Fresh is *exactly 2×* sustained on this drive.

> "Every number is labelled fresh or sustained, and the design uses the sustained column — a container installed last week has no SLC residency." "On a consumer TLC drive the SLC cache is a gift at install-time verification and a trap at benchmarking time."

**Immediate action for tensorhive**: our existing NVMe numbers must be re-verified against an *aged* container — written, then read hours later after other disk activity has cycled the SLC cache. If our current baseline (and the 12× speedups we project) was measured on freshly written or recently converted files, it is inflated. The harness must include an aging protocol (write container → fill SLC with other data → wait → measure).

## 2. Roofline table — block size × depth

Random reads, 4 GiB extent (their verbatim table):

| Block | Depth | Fresh (SLC) | Sustained (TLC) |
|---|---|---|---|
| 2 MiB | 1 | 3.38 GB/s | 1.66 GB/s |
| 2 MiB | 8 | **6.27** | **3.22** |
| 2 MiB | 16 | 6.21 | — |
| 2 MiB | 32 | 6.16 | — |
| 512 KiB | 8 | 4.12 | 2.72 |
| 4 KiB (mmap cold fault) | 1 | ≤0.063 | ≤0.063 |

Rules extracted:
1. **Depth is a knee, not a slope**: 1→8 buys +85–94%; 8→32 buys +0.3% while p99 latency degrades 4.19→**67.11 ms**. Size rings at 8–16 slots and stop.
2. **2 MiB is the block-size knee** (6.20 vs 4.16 at 64 KiB); below 128 KiB the `max_sectors_kb` fan-out starts hurting. (For tensorhive: our experts are ~100 MB — the blob question is not size but *sub-splitting*: chunking big reads into 2–8 MiB sub-reads, matching infernix's 1 MiB Restore sub-reads.)
3. **mmap cold faults are 50–100× off**: 63 MB/s single-threaded, 0.40 GB/s with 8 faulting threads vs 3.2 sustained. "The single biggest reason llama.cpp-style engines collapse on memory-starved boxes." Third independent confirmation (with infernix's 7.54-vs-12.18 tok/s and the ninfer coherency tax) — the mmap question is permanently closed for the demand path.
4. **io_uring not worth it** (measured!): 8 pread threads hit 94% of fresh spec — the ceiling is NAND-side, not syscall-side. This transfers to Windows: IOCP vs overlapped-pread threads is likely a wash for throughput; choose by structure (priority classes argue for IOCP — ninfer-01).
5. **GPUDirect Storage unavailable on consumer cards** — cuFile falls back to bounce buffers. Dead end, documented, don't try.

## 3. The pipeline measurement that shrank the hypothesis

Serial chain `pread → cudaMemcpyAsync → sync`: 2.52 GB/s where reads alone were 4.12 — the harmonic mean `1/(1/4.12 + 1/10.5) = 2.94` predicts serialization cost. Hypothesis: a stage-decoupled ring recovers it. **Measured reality**:

| Config | Serial | Decoupled ring | Effect |
|---|---|---|---|
| 2 MiB, 8 threads, 2 slots | 6.05 GB/s | 6.12 | +1% (noise) |
| 2 MiB, **2 threads**, 2 slots | 4.76 | 6.30 | **+32%** |
| 512 KiB, 8 threads, 2 slots | 4.83 | 4.05 | **−16%** |

The harmonic law holds for *one* chain but not when the chain is *replicated*: with 8 blocking reader threads there are already 8 requests in flight and thread A's copy overlaps thread B's read. Decoupling buys only where thread count is the depth bottleneck, and *costs* when it doubles threads against a 16-thread box.

> **"The ring is a structure and latency tool, not a bandwidth tool."** Build it because the decode loop must never block on storage and because a fixed pool saturates the drive without per-miss thread spawning — not to lift GB/s.

## 4. H2D and pinning

Pinned 10.50 vs pageable 8.32 GB/s (+26%) on Gen4×8 — but the deeper property: pageable memory is *swappable*, and a pageable weight copy can be paged out mid-inference. Always pin. (infernix measures 23 GB/s pinned on PCIe5×8 — scale linearly, our laptop measured 48 GB/s zero-copy.)

## 5. Leverage ranking (their verbatim ordering)

| Lever | Effect |
|---|---|
| O_DIRECT blobs instead of mmap faults | **≥50×** |
| Depth 8 instead of 1 | **+85–94%** |
| 2 MiB blobs instead of 64 KiB | +49% |
| Pinned staging | +26% and unswappable |
| **2-bit cold experts instead of 4-bit** | **2× effective bandwidth — "bit-width beats I/O tuning"** |
| Stage-decoupled ring | +32% at low depth / noise / −16% over-threaded |

The 2-bit line deserves emphasis for tensorhive: our experts are *already* Q2_K — we start where their roadmap ends (their P2-3 "2-bit cold tier" is unbuilt). Their analysis validates the model choice: the cheapest bandwidth is the byte you never move.

## 6. Harness rules transferred to tensorhive measurement plan

1. **Aged-container protocol** for every disk number (SLC trap).
2. **Teacher-forced routing** for cache/hit measurements — greedy decode on a synthetic prompt collapses into a repetitive attractor with fake 97% hits; they got caught, fixed by replaying a fixed token stream.
3. **In-session A/B** — their box shows 9.2–11.4 tok/s spread for the *same binary* across sessions; any cross-session comparison is noise below ~20%.
4. **Double-counting audit** — their hits were counted twice (56.75% reported for true 36.9%) and caught only by an explicit check. Counters need invariant assertions, not just values.
5. **Stream-race invalidation** — every A2 number before their nonblocking-stream fix was invalid; `kernel_parity` now runs on every start. Our harness: correctness gate *before* every measurement run, automatically.
6. Depth rings sized 8–16; reads chunked at 1–2 MiB for latency even when blobs are large.
