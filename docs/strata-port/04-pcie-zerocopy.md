# 04 — PCIe zero-copy expert compute

## Source

- upstream `expert_source.hpp:251-265` — `device_alias`: GPU kernels read
  quantized expert bytes directly from pinned host memory over PCIe
- dgxspark (unified memory extreme case): decode 18.8 → 55-62 tok/s
- deepseek: implemented zero-copy mapped RAM experts with per-token quota;
  their optimum quota was **0** because CPU compute was faster for their
  tiny 1.4 MB experts — calibration-dependent, must measure for our shape
- **our calibration (zc.cu on this RTX 5090): zero-copy pinned reads sustain
  46.7-49.3 GB/s** vs NVMe peak 13.1 GB/s (bench in /tmp/pciebench/zc.cu)

## Why this is potentially the biggest lever

Current critical path per miss expert: NVMe read (13 GB/s peak, 5.4-6.7 real)
→ RAM → CPU compute or H2D upload + GPU compute. Zero-copy path for an expert
already in pinned RAM: GPU reads at ~48 GB/s with compute overlapped — no
upload step, no CPU involvement. Combined with lookahead prefetch (doc 01):
predict → async NVMe read into pinned slot → GPU zero-copy compute when the
layer arrives. The PCIe bus becomes a second, faster disk.

Note: our experts are 109 MB (vs deepseek's 1.4 MB) — the transfer/compute
balance is completely different from their quota-0 result. Weight-reading
dominates: the GPU kernel time ≈ bytes/48GB/s regardless of compute speed
for memory-bound GEMV shapes.

## Design

### Phase 1: prototype measurement (half day)

1. CUDA kernel reading Q2_K expert bytes from mapped pinned host buffer,
   computing gate/up dot products. Port the existing VRAM-resident expert
   kernel — it already reads quantized bytes; only the memory space changes
   (cudaHostAllocMapped or cudaHostRegister + UVA on modern CUDA is
   transparent).
2. Measure real per-expert time: theoretical 109 MB / 48 GB/s = 2.3 ms vs
   NVMe 8.4 ms vs CPU compute (measure current). Find the true ceiling —
   dequant math may bottleneck below bandwidth.
3. Concurrent access: 2-3 experts of one layer read simultaneously over the
   same PCIe link — measure aggregate scaling.

### Phase 2: integration (1-2 days)

- `src/tier.rs`: RAM tier slots allocated pinned+mapped (cudaHostAlloc with
  cudaHostAllocMapped). Budget caps: Windows pin limit ~half RAM; cascade
  measured driver page-lock failures above 6 GiB near display card / 24 GiB
  solo — probe at startup, graceful fallback to pageable.
- `src/engine.rs` expert dispatch gains a third path:
  gpu-resident / pcie-zerocopy / cpu-compute. Rule: zero-copy when
  pinned-resident and not in VRAM; CPU only when PCIe saturated (multiple
  misses same layer share one link — quota system like upstream pcie_frac,
  start simple: all pinned misses zero-copy, measure GPU congestion).
- Multi-stream: zero-copy kernels on the layer stream; no extra sync if the
  router-input dependency chain already serializes correctly.

### Phase 3: pinned prefetch target

- Lookahead prefetch (doc 01) reads into pinned slots — every successful
  prediction becomes zero-copy-eligible.
- Verify NVMe→pinned read bandwidth equals NVMe→pageable (should — DMA).

## Risks / documented dead ends

- deepseek quota-0 result: do not assume — measure. Their experts 1.4 MB,
  ours 109 MB — balance favors GPU strongly here, but verify.
- PCIe doorbell polling postmortem (exl3): spins doubled host time — sync
  must be event-based or throttled.
- WDDM pin limits: implement probe + graceful pageable fallback.
- cudaHostRegister of existing allocations measured slow/unstable in forks —
  prefer cudaHostAlloc at pool creation time.

## Validation

- bitwise comparison zero-copy vs CPU path (same quantized bytes, same math —
  must be bitwise)
- quota sweep 0/25/50/75/100% on mixed-hit decode workloads
- success bar: +30% decode in RAM-hit-heavy scenarios; no regression in mixed
- measure GPU timeline: zero-copy kernels must not starve attention/router

## Effort

2-3 days. Kernel port is the hard part; plumbing mechanical.
