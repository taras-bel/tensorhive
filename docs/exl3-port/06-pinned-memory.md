# 06 — Pinned memory management done right

**Value: MED — prerequisite for strata 04 PCIe zero-copy | Effort: LOW | Phase D**

Three independent forks hit the same pinning pitfalls. tensorhive's PCIe zero-copy plan
(strata-port 04) depends on getting this exactly right on Windows.

## Sources

- kytael `util/pinned.py` — PinnedPool: exact-size `mmap`+`cudaHostRegister`, background
  `reserve()` because registration costs ~1s/GB
- cosmicnag `cache/qsa_offload.py` — PORTABLE|MAPPED flags, device binding trap
- trisert diff 14474-14516 — torch `copy_` doesn't recognize cudaHostRegister'ed memory
  as pinned: **silent synchronous pageable staging, 1-8ms per batch**; fixed with raw
  `cudaMemcpyAsync`
- upstream `moe_cpu_host.py` — Windows named sections, MEM_LARGE_PAGES halving fallback,
  WDDM pinned budget ~half RAM per process, `EXL3_HOST_MEM_RESERVE_MB=2048` guard

## Rules distilled

1. **Exact-size allocations.** torch-style pow2 rounding wastes ~2× locked RAM (31GB→48GB
   measured). In Rust we control allocation directly — allocate exact expert-slot sizes.
2. **Registration is slow (~1s/GB) — pre-register in background at load time**, overlap
   with weight loading, never inline in decode.
3. **Bind registration to the right device/context.** torch's host allocator recycles
   blocks bound to whichever device was current — wrong-device bindings silently fail
   or slow down. Single-GPU tensorhive: trivial, but keep the registration context explicit.
4. **Bypass the runtime's memory-type detection.** The trisert bug class: a copy that
   doesn't recognize the memory as pinned stages through pageable buffers synchronously.
   In tensorhive we call the CUDA driver directly — use `cuMemcpyHtoDAsync`/`cuMemcpyDtoHAsync`
   explicitly on the right stream; never a generic copy path.
5. **Windows specifics**: MEM_LARGE_PAGES via VirtualAlloc with size negotiated down per
   chunk + plain-mapping fallback (upstream pattern); SeLockMemoryPrivilege needed;
   WDDM budgets pinned at ~half of RAM per process — we plan 30-45GB pinned for experts,
   which fits under half of 64GB but leaves little slack; keep `HostMemoryReserve` guard
   (≥2GB free at all times, pressure-evict the RAM tier first).
6. **CPU-side copies for page movement** (cosmicnag): when migrating pages host-side, copy
   with CPU memcpy, not GPU DMA — ~20% faster and keeps the PCIe link free for gathers.
   (Cross-check with strata exchange-rotation: rotation avoids the copy entirely when
   both sides are tier-managed buffers.)

## tensorhive integration

- `src/cuda.rs` — add pinned-arena allocator (exact slabs, background registration thread,
  large-page attempt with fallback). Status today: cudaHostAlloc small staging only.
- `src/tier.rs` — expert RAM tier becomes the pinned arena incrementally: register-on-admit,
  prioritized by the doc-02 histograms (hottest experts pinned first — pinning is a
  scarce resource under WDDM).
- Validate with the existing zero-copy microbenchmark (48 GB/s measured): re-run against
  the real arena, large pages on/off.
