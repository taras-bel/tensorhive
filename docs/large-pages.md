# Enabling large pages on Windows (optional, significant speedup)

## Why

Measured on the calibration host (examples/bigfootprobe.rs): memory
streaming bandwidth decays with the size of the cycling working set when
using standard 4 KiB pages:

| cycling working set | bandwidth (24 threads) |
|---|---|
| 4.4 GB | 53 GB/s |
| 17.5 GB | 35 GB/s |
| 30.6 GB (the real miss tier) | 28 GB/s |

30 GB of 4 KiB pages is 7.5 million page-table entries; every streaming
pass over the tier pays TLB misses and page walks on nearly every page.
2 MiB large pages shrink the page count 512x (30 GB = 15k pages) and are
non-pageable by construction — the tier can never be pushed into the
pagefile. This is the same reason SQL Server and every serious inference
runtime lock their buffers.

## How to enable (one-time)

Automated: run the bundled script once **elevated** (right-click PowerShell
-> Run as administrator), then reboot:

```
powershell -ExecutionPolicy Bypass -File tools\grant-large-pages.ps1
```

It grants `SeLockMemoryPrivilege` to the current user through the LSA API
directly (no secpol needed, works on Windows Home too). Verify after the
reboot: `whoami /priv | findstr LockMemory` should list it.

Manual alternative: `secpol.msc` (Pro editions) -> Local Policies -> User
Rights Assignment -> **Lock pages in memory** -> add your account, reboot.

## How tensorhive uses it

Nothing to configure: the RAM tier's arena allocator tries
`MEM_LARGE_PAGES` first and silently falls back to regular pages when the
privilege is missing. Watch for the startup line:

```
[tier] arena allocated with large pages (30.6 GB)
```

Disable the attempt entirely with `TENSORHIVE_LARGE_PAGES=0`.

The arena tier itself is opt-in (`TENSORHIVE_RAMTIER=1`); large pages only
apply to it. The mmap zero-copy path cannot use large pages — Windows does
not back file mappings with them.
