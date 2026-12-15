# 07 — Windows porting checklist (sglang fork evidence)

Sources: Maxritz/sglang-windows, c4801725870/sglang-win-nano, upstream paged_experts docs. Complements vllm-port 06 (Windows memory/IO discipline).

## New items from the sglang ecosystem

**WSL2 pinned memory cap** (upstream docs): under WSL2, pinned memory is capped at ~half system RAM — `--paged-experts-host-memory-gb` must be set below that. Native-Windows tensorhive doesn't hit this exact limit, but the principle holds: pinning has a platform cap; discover it by measurement, don't assume. If any user runs inside WSL2, the cap is hard.

**POSIX API gaps found in forks**:
- No `fcntl`/flock — use `msvcrt` locking or `LockFileEx` for cache-file locking
- `memmap2`/`mmap` on Windows: no MAP_POPULATE, no madvise, no hugepages flags — must be compile-time or runtime gated (win-nano zeroes all populate/madvise/hugepage flags)
- ZMQ ipc:// doesn't exist on Windows → loopback TCP (same finding as vllm windows fork — consistent)
- `resource`/RLIMIT doesn't exist; stdio fd limit via `_getmaxstdio`/`_setmaxstdio` capped 8192
- SIGQUIT→SIGTERM; no loop.add_signal_handler on Windows
- RDNA4 dead end documented: pow2 expert counts caused Wave32 divergent barrier launch failures — irrelevant to us (NVIDIA) but the pattern class matters: hardware-specific divergence bugs in MoE fast paths

**MSVC + CUDA kernel build hazards** (win-nano):
- SM100+ CUTLASS gencodes don't build under MSVC/CUDA-13 — skipped entirely in their build
- `__attribute__((weak))` → `__declspec(selectany)`; `/Zc:preprocessor /bigobj` required
- fp8/int8_gemm/fp8_blockwise_moe/causal_conv1d deleted on MSVC
- tensorhive is Rust+cuda — if we compile CUDA kernels with nvcc targeting sm_120, use nvcc directly not MSVC-driven builds; verify PTX asm guards (`#if defined(__CUDA_ARCH__)`) in any header that reaches host code

## The IO-mapping translation table (Linux reference → Windows)

| Linux (sglang upstream) | Windows tensorhive |
|---|---|
| preadv into pinned rows | `ReadFile` at offset (sync) or overlapped `ReadFile` / `ReadFileScatter` into aligned buffers |
| O_DIRECT | `FILE_FLAG_NO_BUFFERING` + 4KiB-aligned offsets/sizes/buffers — BUT see vllm-port 06 reconciliation: only when managed-row coverage is high; measure |
| posix_fadvise(DONTNEED) | no direct equivalent; closest: not opening with cache hints, or `DiscardVirtualMemory` for mapped pages (unverified for file cache — measure) |
| MADV_WILLNEED (startup replay) | `PrefetchVirtualMemory` — microbenchmark first |
| MADV_PAGEOUT (release checkpoint pages) | `DiscardVirtualMemory` / `VirtualUnlock` — verify semantics |
| posix_fallocate (ENOSPC early) | `SetEndOfFile` on pre-sized file or `SetFileValidData` (requires privilege); simplest: write a zero fill once at build time |
| temp+rename atomic publish | `MoveFileEx(MOVEFILE_REPLACE_EXISTING)` — atomic on same volume |
| statvfs free-space watermarks | `GetDiskFreeSpaceEx` |
| memfd + cudaHostRegister exact pinning | `VirtualAlloc`/`VirtualLock` + `cudaHostRegister` — exact sizes, no pow2 rounding (torch pitfalls don't apply to us) |
| IOV_MAX 1024 segments | `ReadFileScatter` uses PAGE_SIZE segments — max 64K pages theoretically; practically batch into ≤64MiB chunks like upstream |

## Startup validation discipline worth copying

- paged_experts checked-groups staleness validation translates directly: after building any derived cache (expert repacks, quantized artifacts), validate sampled groups byte-wise against source on subsequent starts; self-heal by rebuild; key includes artifact-producing-code versions
- 8 GiB free-disk margin before cache writes; never fail a start over cache trouble — cache errors cost time, never correctness (except on the disk tier where the files are required — then fail loudly at startup, never mid-serve)
- Cache directory access control = weight integrity; document
