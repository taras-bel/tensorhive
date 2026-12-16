# 01 — The Windows I/O layer, verbatim

The single most transferable artifact in the ecosystem. Two independent production implementations of direct disk I/O on Windows exist in the NInfer lineage, with **opposite completion disciplines, both measured**. tensorhive should copy the design decisions, not rediscover them.

## 1. The two completion disciplines

### A. Polling ring — `read_only_file_win32.cpp` (infernix → ninfer-3090, verified line-by-line)

`CreateFileW(path, GENERIC_READ, FILE_SHARE_READ|WRITE|DELETE, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)`. No IOCP, no memory mapping — deliberate.

`read_direct_blocks` (lines 62–126): caller supplies a ring of N slots; **one `OVERLAPPED` per slot, no event objects at all**; completion polled with `HasOverlappedIoCompleted` — *a memory read, not a syscall* (line 71 comment). Issue loop fills idle slots with `ReadFile(..., nullptr, &op)`, scan for completions, `consume(i, bytes)` in completion order, `YieldProcessor()` spin when nothing progresses.

Synchronous `read_direct` allocates **its own event per call** — comment lines 133–135: without it `GetOverlappedResult` waits on the file handle, which any concurrent `read_direct_blocks` on the same handle signals early. Chunked at 1 GiB.

infernix's variant adds `read_direct` at 8 MiB blocks × up to 16 in flight with per-slot events and `WaitForMultipleObjects` — used for bulk expert bank loads.

### B. IOCP priority queue — `DirectReadQueue` (infernix `src/core/direct_read_queue.{h,cpp}`)

**This is the demand-read engine for the SSD expert tier.** Real IOCP: `CreateIoCompletionPort` one per file, batched completions via `GetQueuedCompletionStatusEx` (up to 32). `OVERLAPPED` embedded in a `deque` element — never moves while issued (Windows writes into it).

**Three priority classes with per-class depth caps** (h:41–51): **Demand (depth 8) > Restore (4, split into 1 MiB sub-reads) > Prefetch (1, 256 KiB sub-reads)** under total depth 13. A demand read never queues behind a whole record of lower-class reads — the sub-read splitting is what makes prioritization real. This is the third independent discovery of modular's `reads > hole-punches > writes` priority discipline, here specialized for weights.

`ReadFileScatter` with `FILE_SEGMENT_ELEMENT` page lists, ≤16 destinations of 4 KiB multiples — "neighbouring records read this way reach a higher device rate than as separate reads". Timeout 1500 ms per ≤4 MiB → `CancelIoEx`, retry once.

### C. Which one for tensorhive?

| Pattern | Verdict |
|---|---|
| Per-token demand reads of individual experts (latency-critical, few in flight) | **Polling ring** — zero syscalls on the completion path |
| Bulk/prefetch streaming of many experts (throughput-critical, deep queue) | **IOCP classes** — batching + priority inheritance |
| Single-file synchronous tail reads (header, index) | per-call event pattern |

Both share the non-negotiables: `NO_BUFFERING | OVERLAPPED`, 4 KiB alignment of offset/size/buffer, retry protocol below.

## 2. The mmap coherency tax — explains our own negative result

`read_only_file.h:3–7` (ninfer-3090): they removed Infernix's whole-file mapping because **"on Windows every unbuffered read of a file with a mapped data section pays the cache manager's coherency work — Infernix measured random 4 KiB reads fall from ~220K/s to ~56K/s."**

**Never mix `MapViewOfFile` and `FILE_FLAG_NO_BUFFERING` on the same file.** This is a 4× penalty landmine. It also bears on tensorhive's negative result where `FILE_FLAG_NO_BUFFERING` measured slower: our baseline mmap-tier design implicitly depended on the page cache as the reuse mechanism. The resolution, confirmed by this ecosystem: unbuffered I/O wins **only when the application owns the caching layer** (expert cache with hit rates), because the page cache's accidental reuse is destroyed either way. infernix's tier-mode measurements (doc 02) were all taken with unbuffered reads.

Corroborating measurement (infernix flash-next-design line 8230): **mapped-file expert tier (Strata-style `--mmap-experts`): 7.54 tok/s vs unbuffered in-place reads: 12.18 tok/s, identical flags** — +62% for direct I/O over mmap on the same machine.

## 3. Submission-time quota refusal — the subtle Windows behavior

`SubmitRetry` (infernix `read_only_file_win32.cpp:27–46`): unbuffered+overlapped reads get **refused at submission time** when the system's locked-page/IO budget is spent. Retry **only** `ERROR_NO_SYSTEM_RESOURCES`, `ERROR_NOT_ENOUGH_MEMORY`, `ERROR_NOT_ENOUGH_QUOTA`: resubmit after an in-flight read completes, else doubling backoff 2 ms → 8.19 s max. Any other error is terminal. Copy this verbatim — it is invisible in testing until the system is under memory pressure, exactly when tensorhive operates.

## 4. Scratch files — the delete-on-close tier

`scratch_file_win32.cpp`: `CreateFileW(path, GENERIC_READ|GENERIC_WRITE, share=0, CREATE_NEW, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE)`. `FSCTL_SET_SPARSE` + `SetFileInformationByHandle(FileEndOfFileInfo)`. A killed process leaves nothing behind. infernix's `DirectScratchFile` adds: `FILE_ATTRIBUTE_TEMPORARY | NOT_CONTENT_INDEXED`, full-size reservation via `FileAllocationInfo` (instant startup, fails fast on insufficient space), **8 reader + 2 writer dedicated threads, reads always win** — a write is issued only when no read waits. Consecutive slabs over consecutive host addresses coalesce into single I/Os ≤ 8 MiB ("QD 8 of such I/Os reaches a PCIe 4.0/5.0 drive's sequential rate").

NTFS landmine (line 296): a write past valid-data-length completes *synchronously* after NTFS zeroes the gap — hence lowest-id-first free-list allocation, which avoids fragmentation holes. (And validates modular's cold-start-only validity rule for repacked caches.)

## 5. WDDM memory facts — verified across three repos

1. **Pin room is bounded by `SharedSystemMemory`**: WDDM page-locks only up to the DXGI shared-memory budget (measured 76.61 GiB of 95.8 on a 96 GB box; fails at 76.07 in 64 MiB steps). `pin_room = shared − NON_LOCAL_usage − 1 GiB`. Past it: `cudaHostAlloc`/`VirtualLock` failures. capy-flash exposes `--host-pinned-max-gib` and serves the rest pageable.
2. **Device allocations count against commit charge**: a small fixed pagefile causes `cudaMallocHost: out of memory` during host pinning even with free RAM (ninfer-5090-windows README:211–214). On a 64 GB box with a 52 GB model: watch total commit = device allocs + pinned host + pagefile.
3. **`cudaMemGetInfo` lies under WDDM**: use `IDXGIAdapter3::QueryVideoMemoryInfo` for the real local-segment budget; register `RegisterVideoMemoryBudgetChangeNotificationEvent` (ninfer-3090 `vram_budget.cpp:86–168`).
4. **`CUDA_ERROR_NOT_READY` from `cuMemSetAccess`** when mapping past budget while another thread queries memory — treat as OOM, not corruption (`cuda_vmm.h:60–67`).
5. **Sysmem fallback is silent**: spilled allocations run several times slower with no error. ninfer-3090 watches every GPU-lock hold with `gpu-spill-watch.ps1`; the visible signature was 176 W vs 315 W power draw. Note: shared GPU memory in Task Manager on a card with room is *pinned host memory*, not spill.
6. **TDR watchdog ~2 s**: in-kernel waits on mapped host flags must time out below it (`host_flag_wait.h` uses 1 s). infernix RESEARCH_NOTES records a real `UCodeReset TDR` requiring reboot from a hung attention kernel.
7. **Working-set hard minimum**: `SetProcessWorkingSetSizeEx(..., QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)` reserves a hard minimum working set so Windows trims *other* processes first — but keep the soft maximum above the working set: a lower maximum trims it at once (infernix measured this sending CUDA kernel images to the pagefile).
8. **CUDA kernel images cost RAM**: 4.5 GiB for the full Ops module, read by the driver at first launch. `-lineinfo` off: 4.6→1.5 GiB, CUDA init 2.8→0.85 s. Account for them in the RAM ledger *before* planning expert memory.

## 6. Parallel reads caveat

ninfer-3090 `expert_source.cpp:203–207`: on Windows they force `read_threads = 1` because their `InputFile` read path is not positioned per handle. If parallel expert reads are needed, open **one unbuffered handle per reader thread** — or use the ring, which provides parallelism per handle by construction. (tensorhive's +35% win from parallel positioned reads survives: `ReadFile`+`OVERLAPPED` carries the offset, so reads on the same handle never share a file pointer — `file_io.cpp:40–42`.)

## 7. Measured link/disk numbers (RTX 5090, PCIe 5.0, 990 PRO)

| Measurement | Value | Source |
|---|---|---|
| Single sync direct read | 5.4–5.9 GB/s | infernix artifact probe |
| 8 MiB × 16 in flight | 7.0 GB/s | same |
| DirectReadQueue QD1 latency | 0.566 ms p50 | §16.9 |
| QD4 throughput | 5.8 GB/s (~2,100 experts/s of 2.64 MiB) | §16.9 |
| Random 4 KiB read, one issuer | 4.3–4.8 µs | §12.4 |
| Pinned H2D copy | 23 GB/s, 0.9 ms host time per 5.4 GiB batch | line 7945 |
| Pageable `cudaMemcpyBatchAsync` | 13 GB/s, **host held for whole copy** | same |
| memcpy pageable→pinned | 20/36/41 GB/s on 1/4/8 threads | same |
| CPU reads of records | 73–77 GB/s on six threads | same |
| Bounced (unpinned→pinned→DMA) record | crosses DRAM 3×, caps ~⅓ DRAM bw | same |

**Design consequence for tensorhive:** at ~0.5 ms/SSD expert demand read, a disk-bound decode step serving even 5–10% of experts from SSD costs 3–6 ms/token serialized — hence demand-on-CPU and lookahead are not optional (doc 02). Our current measured baseline (1150–1400 ms/token) implies we are doing *everything* synchronously; the entire win is in overlap + hit rate.
