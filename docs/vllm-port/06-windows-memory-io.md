# 06 — Windows memory/IO discipline

## Why this document exists

tensorhive is one of the very few serious inference engines running this workload on Windows. The windows fork (SystemPanic/vllm-windows, 701★) plus ampere production forensics document the platform-specific traps. Most are things we haven't hit yet — this document is the audit checklist before scaling memory tiers.

## Memory mapping: file-backed vs pagefile-backed (windows fork, HIGH)

- `CreateFileMapping(INVALID_HANDLE_VALUE, ...)` = pagefile-backed anonymous section — counts against COMMIT limit (RAM+pagefile). WinError 1455 (`ERROR_COMMITMENT_LIMIT`) when exceeded.
- **For the 45GB GGUF expert store: use file-backed `CreateFileMapping`/`MapViewOfFile`** — demand-paged directly from the GGUF on NVMe, zero commit charge, file cache works as a real second tier. (This is what we already do via mmap — validated as correct.)
- Pagefile-backed sections are only for cross-process shared memory (KV sharing etc.) — we don't need them.
- No `madvise` on Windows: prefaulting requires touching every page (one byte per 4KB). Large pages: `MEM_LARGE_PAGES` + SeLockMemoryPrivilege. `PrefetchVirtualMemory` exists (undocumented-ish, Vista+) — worth microbenchmarking as a WILLNEED equivalent for the file mapping.

## The NO_BUFFERING reconciliation — final resolution

Four datapoints now consistent (exl3-port 07, mlxlm-port 01, this study):
- windows fork has **zero** direct-IO code (no OVERLAPPED/IOCP/NO_BUFFERING anywhere) — vLLM on Windows does everything through the cache.
- Our measured negative: NO_BUFFERING 2800-3500ms/token vs 1150-1400 baseline — file cache honestly acts as a second tier when managed RAM tier is small (~10GB of 45GB working set).
- ipsupport/danielusg positives: bypass helps only when managed tier covers most of the working set.
- **Rule: bypass is a function of managed coverage. Revisit only when RAM-tier coverage ≥ ~70% of the decode working set — which won't happen soon (45GB experts, 64GB RAM, OS needs memory). Until then: keep buffered reads, invest in prefetch-ahead (overlapped ReadFile into slot buffers — already our direct-admission design).**

## Pinned memory on Windows (WDDM)

- WDDM pinned-memory caveats (exl3 upstream `moe_cpu_host.py` documentation): pinning large regions can fail or degrade the system; CUDA on Windows reports less free VRAM than Linux.
- Pin cap precedent: 50GB total broke NCCL host allocations in ampere. Our budget: pinned staging ≤ few GB + optionally a hot RAM tier — measure system stability at 16/24/32GB before committing.
- torch copy_ silently treats cudaHostRegister memory as pageable in some versions → synchronous staging 1-8ms (exl3/trisert). We use raw CUDA driver API — but VERIFY our copies are actually async (Nsight or simple timing: H2D of 100MB should return in µs, complete in ~2-4ms at Gen5).

## Allocation discipline (ampere production forensics)

Measured OOM anatomy: 82.5 GiB static + <1 GiB free-in-pool → 127 MiB transient allocation failed purely from fragmentation. Their dead ends:
- `expandable_segments`: not IPC-exportable, breaks KV connectors — dead end twice.
- `max_split_size_mb:256,garbage_collection_threshold:0.8`: measured NET NEGATIVE (storm wall +24%).
- **Architectural lesson for a Rust engine: pre-size arenas once, never allocate in the hot path.** Our arenas: VRAM expert slots (fixed count), pinned staging ring (fixed), RAM tier (fixed slabs). KV cache: VMM-style reserve-VA/commit-incrementally (cuMemCreate/cuMemMap) if context growth demands — sizing methodology: commit-to-measured-peak, not static fraction.

## Assorted Windows truths from the fork

- ZMQ ipc:// doesn't exist on Windows → loopback TCP (relevant if we ever multi-process).
- cudart DLL discovery via CUDA_PATH env — our build already handles, verify on clean machines.
- MSVC + CUTLASS/CUDA headers: guard PTX asm with `#if defined(__CUDA_ARCH__)` for host compilation units.
- TerminateProcess on exiting processes fails access-denied — tolerate (relevant to subprocess management).

## Audit checklist for tensorhive

- [ ] GGUF mapping is file-backed (verify: no commit charge in RAMmap)
- [ ] All hot-path allocations come from pre-sized arenas (audit: no cudaMalloc/VirtualAlloc in decode loop)
- [ ] H2D copies verified truly async
- [ ] Pinned total documented + stability-tested at target size
- [ ] `PrefetchVirtualMemory` microbenchmarked as WILLNEED candidate for GGUF mapping
- [ ] ReadFile OVERLAPPED depth calibration (mlxlm SwiftLM: queue depth 24 was their optimum — ours currently lower; calibrate 8/16/24/32)
