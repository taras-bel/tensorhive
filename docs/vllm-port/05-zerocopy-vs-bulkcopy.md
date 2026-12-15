# 05 — PCIe zero-copy vs bulk copy: contested evidence, measurement plan

## Why this document exists

strata-port 04 proposed PCIe zero-copy (GPU reads experts directly from pinned RAM) as a major lever — calibrated on our machine at 46.7-49.3 GB/s vs 13.1 GB/s NVMe. **The vllm fork study produced contradicting evidence** that must be reconciled before implementation. This document lays out the conflict and the decisive measurement.

## The evidence conflict

**FOR zero-copy**:
- Our own microbenchmark on RTX 5090 Laptop: 46.7-49.3 GB/s device-side reads of pinned host memory — 3.7× NVMe.
- Upstream vLLM ships UVAOffloader as a supported production path (`cpu_offload_params={"experts"}`) — selectively offloading expert params to pinned host memory, GPU kernels read over PCIe. Their docs note it "requires fast CPU-GPU interconnect".
- strata/dgxspark: 18.8 → 55-62 tok/s when GPU accesses all experts directly.

**AGAINST zero-copy (ampere fork, measured)**:
- `uva_offloading = False` with explicit comment: *"UVA zero-copy makes every tile read round-trip over PCIe = much slower"*. Image-tower calls 0.22-0.23s with offload; bulk copy overhead invisible at that scale.
- Confidential-compute platforms disable UVA entirely (incoherent device view) → fallback is pinned staging + explicit cudaMemcpyAsync.

## Reconciliation hypothesis

Zero-copy wins when: each byte is read **exactly once** per fetch (streaming), the access is the sole use of the data, and the alternative is disk→RAM→GPU (two copies + disk latency). This is tensorhive's expert-read pattern for non-resident experts: fetch → one GEMV → evict.

Bulk copy wins when: data is **reused** after landing (VRAM residency amortizes), or when reads are small/scattered (per-tile PCIe round-trips with poor coalescing — the ampere vision-tower case), or when zero-copy reads can't saturate the link because access granularity < PCIe transaction efficiency.

Key uncertainty specific to us: **WDDM**. Windows display-driver model may penalize large `cudaHostRegister` mappings or device-side host access. The exl3 study already documented WDDM pinned-memory caveats. Nobody in any fork measured zero-copy expert streaming on Windows/WDDM.

## Decisive measurement (before ANY implementation)

Microbenchmark extension of the existing PCIe bench:
1. Zero-copy GEMV: expert-sized read (100MB triple) device-side from pinned RAM, realistic Q2_K access pattern (sequential within expert, 128-byte+ transactions). Measure effective GB/s AND GEMV time.
2. Bulk-copy path: cudaMemcpyAsync H2D of same expert → GEMV from VRAM. Measure total latency INCLUDING copy, and the overlap potential (copy expert N+1 while computing N).
3. Access-pattern sensitivity: coalesced vs scattered reads within the expert — does zero-copy efficiency collapse at Q2_K's natural access granularity?
4. WDDM check: pin 20GB, verify no degradation/system instability; measure whether registration size affects bandwidth.

Decision rule: if zero-copy GEMV time ≤ bulk-copy total time (copy+compute, no overlap) AND ≤ copy time alone with overlap — adopt zero-copy for streaming experts. Otherwise bulk-copy ring (doc 02). Expect the answer to differ by expert size class — measure at real sizes.

## Pinned-memory disciplines (both paths need these)

From ampere/windows forks:
- **Pin cap**: `PIN_MAX_BYTES = 50GB` precedent — huge registrations broke NCCL host allocations. For us: pin only staging buffers + hot RAM tier; 45GB total pin is risky on a 64GB machine (OS + file cache need the rest). Consider 32GB cap.
- **Pageable→pinned memcpy is still fast**: don't pin the whole expert store; file-mapped pageable + staging copies.
- torch's pin_memory pow2 rounding wastes ~2× RAM (exl3) — we control our own allocation, exact sizes.
- Windows: no madvise; prefaulting requires touching every page; large pages need MEM_LARGE_PAGES + privilege.

## Fallback ordering

1. If zero-copy measures well: streaming experts read direct from pinned RAM tier (skips VRAM staging entirely for single-use experts); VRAM slots reserved for proven-hot experts (LFU).
2. If zero-copy disappoints on WDDM: bulk-copy ring per doc 02; zero-copy only as overflow path when VRAM slots exhausted and copy-engine saturated.
3. Either way: measurement lives in `benches/pcie_paths.rs`, rerunnable after driver/OS updates.
