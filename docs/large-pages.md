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

## How to enable (one-time, needs admin)

1. Open `secpol.msc` (Local Security Policy) as administrator.
2. Local Policies -> User Rights Assignment -> **Lock pages in memory**.
3. Add your user account.
4. **Reboot** (or sign out and back in).

Alternative, one command in an elevated PowerShell (uses ntrights from the
resource kit or `secedit` export/import — secpol is simpler).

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
