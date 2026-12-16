# 02 — The pager architecture: a Rust blueprint

Source: weaver `crates/weaver-pager` (align/store/ring/q4/sink, ~1,400 lines total) and `crates/weaver-engine/src/expert/paged.rs` (3,196 lines). Apache-2.0 — structure and patterns portable with attribution. This is the only Rust implementation of the exact tier machinery tensorhive needs; read it as a reference implementation, not a dependency.

## 1. The format rule

> **"If a miss requires any compute, it is a bug in the format. Misses are pure memcpy."**

Container: one preallocated file (`fallocate`-style sequential write for contiguous extents, verified with FIEMAP on Linux), one contiguous blob per (layer, expert), fixed stride, page-aligned, blob bytes a multiple of 512. Manifest with per-expert byte offsets. Their WVQ4 blob: 512 B header + gate/up/down int4 nibbles + f32 scales `[row][group]`; nibble biased `value = (nibble−8)·scale` — exactly GPTQ symmetric encoding, so GPTQ payloads repack by *transposing bytes, never requantizing*.

For tensorhive the format question is different: our source is GGUF Q2_K and infernix proved **read-in-place from the artifact** beats maintaining a cache copy (no write wear, no conversion staleness). Synthesis: Q2_K expert triples in GGUF are already contiguous per tensor; what we lack is (a) 4 KiB alignment of tensor offsets — check the actual GGUF; GGUF pads tensors to 32-byte boundaries typically, so a repack-for-alignment pass *is* justified (this is the converted-weight-cache of kt-06, now with a concrete spec: same bytes, aligned placement, extent manifest), (b) per-(layer,expert) joint extents grouping gate/up/down — currently three separate tensors per expert scattered in the file.

## 2. The reader pool — the core mechanism

`expert/paged.rs` (verified): default **8 reader threads**, each owning:
- an `AlignedBuf` staging buffer (heap `alloc_zeroed` at 4096 — O_DIRECT-safe) **pinned** via `cudaHostRegister`
- its **own copy stream** (`wg_copy_in_reader`) — on a shared stream every sync waited on *all* readers
- job types: `Disk{idx, ram, dst, demote}` = pread → optional RAM-tier copy → optional victim copy-out → H2D; `Promote{idx, src, dst, swap}` = RAM→VRAM

The reader thread does **pread *and* H2D copy** — "the copy is a third of the per-blob cost; on the decode thread it serialises behind compute."

Their scar tissue, directly transferable:
- **Per-thread pinned staging, not a global ring** — a global pinned ring let two readers share a slot and land wrong-expert bytes (the P2-12 intermittent parity failure, 1-in-3 runs, timing-dependent). Fixed by `thread_local` slots.
- **Pool joins in Drop** — no detached readers at shutdown.
- `drain_full` correctness: a failed slot hand-back after producer exit must not strand queued blobs (tested: `consumer_drains_the_queue_after_the_producer_exits`).

## 3. The decode integration — the part most designs get wrong

`begin_layer/demand_layer` (paged.rs:1653–1842): dedupe the layer's expert set, touch residents, reserve slots, **submit all misses at once** — "announce the layer's experts before the first ask: turns five sequential stalls into one overlapped batch". Reserved-but-unconsumed slots are excluded from eviction.

**`next_ready` — consume in arrival order**: the expert sum is order-independent, so compute runs on whichever blob landed first instead of waiting for index 0. Third independent confirmation (chenmz00 per-expert DAG, infernix landing ring). `WEAVER_DETERMINISTIC=1` forces request order at up to **−21.6% decode** — the price of bit-reproducibility, offered as an explicit opt-in, documented. tensorhive: same flag, same honesty.

**The batched-launch negative** (measured, keep verbatim in mind): batching a layer's 8 experts into one GEMV launch pair cut kernel time 21.8→13.1 ms on hot blobs yet decode fell 11.37→11.02 tok/s — *one launch per layer must wait for the layer's last blob; the per-expert loop computes on the first arrival*. **Fine-grained arrival-driven compute beats batched efficiency whenever any miss exists.** This is a load-bearing architectural constraint for our decode loop design.

**GEMV and copies on separate non-blocking streams** — on one stream every GEMV's sync also waited for the readers' copies.

## 4. VRAM allocation strategy

One **contiguous** VRAM allocation for the whole expert cache, geometrically shrunk in 1/16 steps until `cudaMalloc` fits: "a per-slot allocation at 2.4 MB each fragments and fails at the same total; shrinking the slot count degrades instead of dying". And the probe granularity matters: 1/4-steps once cost ~3 points of hit rate (5.8 GiB asked when 5.5 fit landed at 4.34). tensorhive on 24 GB with WDDM: same pattern, plus the DXGI budget query (ninfer-01) instead of blind probing.

## 5. The zero-dep FFI structure (for our CUDA interop)

~110 hand-written `extern "C"` `wg_*` functions, each with one caller and one documented contract; single `.cu` translation unit built by `build.rs` with nvcc; static cudart when present; missing nvcc → CPU-only build, no failure. Their discipline: **"The CPU path always works — no feature may require the GPU to be present, only to be fast"** (GOALS.md hard limit). tensorhive already follows this shape; weaver validates it end-to-end (they ship CPU-only decode at 8.7 tok/s on the 35B — 12× their GPU-less baseline after CPU-expert work).

Notable detail: they declare even `mmap/madvise` as inline `extern "C"` to avoid the `libc` crate — zero deps is a hard aesthetic constraint. We needn't copy the extremity, but the layered structure (pager knows nothing of models, model knows nothing of storage, engine is the only meeting point) is exactly right and already matches tensorhive's intended shape.

## 6. Windows port surface (their code, our problem)

weaver is Linux-only, but the agent mapped the port surface: `O_DIRECT`→`FILE_FLAG_NO_BUFFERING`; `read_exact_at`→`ReadFile`+OVERLAPPED (traits exist in std on Windows — narrow shim); raw mmap arena→`VirtualAlloc(MEM_RESERVE)`/commit-on-touch; `/proc/meminfo`+cgroups→`GlobalMemoryStatusEx`+Job Objects; `fallocate`→`SetEndOfFile` (plus the NTFS zero-fill caveat from ninfer-01). **But: don't port their completion discipline naively** — ninfer's Windows-specific knowledge (polling rings, IOCP priority classes, submission-refusal retries) is the correct Windows layer; weaver's design intent (8–16 deep, blob-aligned, per-thread staging) maps onto it cleanly.

## 7. The kernel-level findings worth keeping

- 4-rows-per-warp GEMV (share activation chunk across 4 rows, 16 independent FMA chains, 80 regs no spills): expert GEMV 24.6→17.6 ms/token. Rows8 negative (32 accumulators cost more occupancy than saved loads). Split-K negative. ~60 GB/s on random 1.18 MB blobs vs 89 GB/s contiguous — **blob placement randomness itself costs bandwidth**; contiguous cache layouts matter.
- Launch-count economics upside-down at batch 1: 672 launches+syncs worth *nothing measurable* against the bandwidth wall — don't optimize launch counts, optimize bytes and overlap.
- Exactness by construction: `(nibble−8)·s·x` arithmetic and shuffle order unchanged across kernel revisions, parity prints the *identical* number (1.788e-7) — design kernels so parity is invariant, not just close.
