# 05 — CPU experts, KV tiering, and memory-pressure discipline

The remaining transferable systems from weaver: the Rust/AVX2 CPU expert lane, conversation-level KV tiering, and operational memory discipline bought with 45 OOM kills.

## 1. The CPU expert lane — Rust+AVX2, exact, measured

`crates/weaver-engine/src/cpu_experts.rs` — the fifth independent production CPU-expert implementation in the program, and the only one in Rust:

- **Prepared-x trick**: input activations preprocessed once per token — 16-column even/odd split matching nibble order + per-group input sums so the `(nibble−8)` bias correction folds into one multiply per group instead of per weight. This is the same algebra as kt's requant-once insight, in scalar-vector form.
- `row_dot_avx2`: 4 accumulators of 8 lanes, `cvtepu8`+mask+shift+FMA; persistent spin/park worker pool (default 6+caller — `std::thread::scope` spawn cost ~20 µs was the whole budget at their scale).
- **Bit-identical at any thread count** by fixed task→output-element mapping — determinism by construction, not by luck.
- Measured: 35B serve **13.6 → 16.8 tok/s** with CPU experts on; CPU-only build **0.7 → 8.7 tok/s**. "The biggest post-VRAM lever."
- Their int4-at-2.4MB-expert arithmetic transfers to our scale with a twist: on their box host bandwidth 60–80 GB/s vs disk 3.2 — CPU compute is 20× cheaper than a disk read per byte. On our box: DDR5 ~60–80 GB/s effective (single-socket laptop) vs NVMe ~5–7 GB/s — ratio smaller (~10×) but our experts are Q2_K (~2.5× denser than their int4 per weight), so the CPU lane reads fewer bytes for the same math. **The CPU lane is even more attractive for us than for them.**

Integration note from their `ExpertSource` trait (source.rs:44–206): `begin_layer_host` + `host_blob` are first-class beside device paths — the engine asks "who computes this expert" per selection, exactly the ninfer-offload slot-map pattern. Design our dispatch the same way from the start; retrofitting is where they lost time.

## 2. Conversation-level KV tiering (`kvtier.rs`)

The key insight: **the unit of KV tiering is the conversation, not the window** — attention reads every position every token, so a live cache cannot be partially resident. Three tiers:

- RAM (hot): zero-copy hand-back of the `KvCache` object itself
- VRAM (warm): parked blobs for quick resume
- SSD (cold): one file per record, `WKVT0001` format versioning the width (f32/f16/bf16/i8/k8v4/i4), carrying **token ids + config shape hash**; `resume_prefix` requires the new prompt to *extend* the stored ids (no mis-binding possible)
- Crash-safe: temp + fsync + rename, `.held` recovery

Measured: 100 s cold TTFT → **1.46 s** next-turn resume (69×); 16k context: 35→16.6 min build vs 2.29 s resume. For tensorhive's agentic workload this is the conversation-pause/resume primitive — composes with infernix's prefix SSD tier (which operates at finer block granularity for *shared* prefixes; weaver's is per-conversation whole-state). Both are needed eventually: blocks for shared prefixes, whole-conversation records for pause/resume.

## 3. Memory-pressure discipline — bought with 45 OOM kills

Their journal held **~45 OOM kills in three weeks, each 6–12.6 GB, each from a different sizing bug**. The response (`memguard.rs`, v0.9.2):

1. **10 Hz free-memory watchdog** (system or cgroup limit): when free memory drops under the floor (4% of RAM, min 512 MiB) *while weaver holds ≥1 GB*, stop with an actionable message — instead of the system swapping until the desktop freezes. Verified live: memory-filler test → weaver stopped cleanly, nothing killed.
2. **Raise own `oom_score_adj`** — if the kernel must kill something, it takes the engine, not the desktop. (Windows analog: the working-set hard minimum inverted — ninfer-01 item 7; plus Job Object memory limits as the hard cage.)
3. **MemAvailable-guarded lazy arena** (`RamTier`): guard every 32 claims; under headroom, `shrink()` hands pages back via madvise and regrows with a 512 MiB margin; helper thread prefaults 64 slots ahead (lazy faulting cost 8% without it).
4. **Sizing-probe granularity**: cache probes in 1/16 steps — coarse shrinkage once cost 3 points of hit rate in one shot.

For tensorhive on Windows: the zram lesson (agenchev) + this — implement the guard *before* the tier system, not after the first freeze. Windows equivalents: `GlobalMemoryStatusEx` polling, Job Object with `JOB_OBJECT_LIMIT_PROCESS_MEMORY`, hard working-set minimum for the pinned tier but *pageable* cache tier that can be trimmed under pressure (the trim-and-refill loop is exactly what infernix's refill-from-artifact makes cheap — the pieces compose).

## 4. Determinism and reproducibility contract

weaver's explicit tradeoffs, documented as flags: arrival-order dispatch breaks bit-reproducibility (`WEAVER_DETERMINISTIC=1` costs up to −21.6%); CPU-expert thread-count independence is free by construction. Adopt the same contract: fast-by-default, deterministic-on-demand, both documented with their costs.

## 5. The GGUF coverage gap — and our opportunity

weaver dequantizes **every ggml type 0–42** to f32 bit-exactly (codebooks ported from ggml) — including Q2_K — but has **no Q2_K GPU kernel**; Q2_K experts fall to host or repack to int4. Their `--recover` measurement argues hard against repacking: keeping the checkpoint's own rounding measured **14.4→25.8 tok/s** vs requantized. tensorhive's differentiator is exactly here: **native Q2_K kernels, GPU and CPU, bit-exact against each other** (the ninfer-04 exactness requirement), reading GGUF bytes in place (infernix rule). Nobody in the world has this combination: not weaver (no kernel), not ninfer (NVFP4 focus), not llama.cpp (mmap-tier collapse), not kt (BF16 focus). The niche is confirmed empty once more.
