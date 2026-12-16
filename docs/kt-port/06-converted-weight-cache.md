# 06 — Converted-Weight Caches, Residency Probes, and the Locking Warning

## Sources

- vproxy_tools: `hugepage_weights.hpp` + `hugepage_cache.py` — persistent hugepage weight cache.
- agenchev: `KT_BF16_EXPERT_POOL` pre-dequantized pool + prefetch + mincore probes; the memfd/zram incident.
- thymos2027: host roofline measurement methodology.

## 1. Fingerprinted converted-weight cache (vproxy, production)

Problem: converting/quantizing expert weights at every startup costs 1-3 minutes (or much worse). Their solution: converted weights stored in per-NUMA hugetlbfs files at fixed virtual addresses; `.done` marker files with **FNV-1a fingerprints** covering layout + model stamp + backend tag + physical-to-logical map hash. Restart = mmap already-resident pages, skip conversion entirely ("weights REUSED: target 31.9s / draft 6.9s").

**tensorhive application**: any derived weight artifact — the repacked per-layer expert files (sglang-01), possibly transposed/padded layouts for aligned direct reads — gets the same validation discipline: fingerprint covering (source GGUF identity, layout version, transformation parameters), self-healing rebuild on mismatch (converges with trtllm-04 checkpoint fingerprinting and sglang digest validation — third independent implementation of the same rule).

## 2. Pre-dequantized expert pool + residency probes (agenchev)

Their extreme version: a 1.4TB flat pool file of pre-dequantized BF16 experts, `MAP_SHARED` mmap'd; background prefetch thread streams it into page cache at boot; **`mincore()` residency probe skips re-read on warm restart** ("pool ~100% still resident — 0s vs 20min"). NUMA-pinned prefetch threads so cache lands socket-local.

Windows equivalents (untested, prototype items):
- `mincore()` → `QueryWorkingSetEx` on the mapped range (per-page residency bits)
- background streaming → `PrefetchVirtualMemory` hints or explicit async reads discarding into cache
- mmap → file-backed `MapViewOfFile` (no commit charge — vllm-06)

**Applicability verdict for tensorhive**: PRE-DEQUANTIZATION DOES NOT APPLY — our experts are already Q2_K (smallest form); a BF16 pool would be 5× larger and strictly worse. But the residency-probe pattern transfers to any RAM-tier design that survives process restart through page cache: after restart, probe which expert pages are still resident and seed the tier index as warm-but-untrusted (validate before use per fingerprint rules).

## 3. The zram deadlock — the locking warning, mandatory

agenchev's production incident: memfd shmem pages are *swappable* — under memory pressure the kernel swapped 1.37TB of pool pages into zram → unrecoverable D-state deadlock, unkillable container. Their parallel-copy baseline also collapsed when unpinned: 2.4GB/s with 8 NUMA-pinned writers vs 0.1GB/s single unpinned writer that concentrated 1.37TB onto one node.

**Windows translation**: locked memory (VirtualLock/AWE, or large pinned cudaHostAlloc regions) cannot be paged out — under commit pressure the failure mode is system-wide stalls or allocation failure elsewhere (WinError 1455, vllm-06). Rules:
1. Cap total locked/pinned memory with a hard budget; our pinned staging rows are small (100s of MB), safe — but any "pin the whole RAM tier" idea is dangerous: RAM tier should be normal pageable memory, only staging rows pinned.
2. GPU-accessible pinned memory and CPU-resident cache memory are DIFFERENT tiers with different locking requirements — never conflate. cudaHostRegister is only needed for memory the copy engine reads; cache rows that are read by CPU or re-read from disk don't need pinning until staged.

## 4. vproxy's additional transferable numbers (calibration)

- Decode top-k reduction top-6→top-4 on layers 3-20 with renormalized weights: **+10% decode with DSpark, +3% without, no quality loss on their probes**. Mixtral is top-2 already — the direct knob doesn't exist, but the measured principle (routing sparsity tolerance) suggests deferred-expert dropping in verify is quality-tolerable. Test with KL harness (strata-06 methodology).
- GPU-resident experts: help prefill (+7-9%) but cost −40% decode if the compute path isn't batched — phase switching (prefill-only GPU experts). tensorhive version: VRAM-resident hot experts are permanent (they're computed by GPU anyway); the lesson constrains any future CPU-expert migration to GPU.
- HiCache NVMe KV tier reference numbers: 275,968-token snapshot save 0.72s/2.38GB, reload 0.13-2.8s — calibration for the future prompt-cache tier.

## Integration points

- Repacked-layout validation: fingerprint + self-heal (folds into sglang-01 implementation).
- Memory budget ledger (mlc-02): locked/pinned bytes as a separate accounted class with hard cap.
- Residency-probe warm-start: optional optimization for the RAM tier after restarts, phase 3+.

## Effort

Design constraints only — no standalone work. The fingerprint format should be defined when sglang-01 implementation begins.
