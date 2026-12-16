# modular/modular Fork Study — Implementation Plan for tensorhive

Source data: `D:/infer_research/modular_forks/` (forks_db: 3,300 records; compare scan: 25+ ahead but ALL Mojo-language forks, behind=71,526 — dead for inference). Upstream clone deep-dive: `rust_kv` verified in local clone with exact citations.

## Ecosystem verdict

**The fork ecosystem is worthless for inference — but upstream contains the single most directly transferable Rust artifact in the entire seven-study research program.** modular/modular is primarily the Mojo language/compiler repo; its forks are language enthusiasts hacking the stdlib (typical fork: +1,480 own commits of stdlib work, −71,526 behind on MAX serving). Zero inference-engine innovation in any fork.

The crown jewel is upstream's **`rust_kv/`**: Modular's production tiered KV cache written in Rust — `kv-core` (Jenga block pool, prefix hashing, no GPU/async deps) + `kv-tier-connector` (host and disk tiers, copy engine, lanes; dlopens CUDA driver at runtime). This is a professional team's battle-tested Rust implementation of EXACTLY the tiered-memory problem shape tensorhive must solve for expert paging — the only such artifact found in seven ecosystem studies, and it is Apache 2.0 WITH LLVM EXCEPTIONS: **we can port patterns and even lift code structure with attribution**.

## Documents

| # | Doc | Content | Phase |
|---|---|---|---|
| 01 | disk-tier-slotfile | Slot-file disk tier design: one sparse file per class (never file-per-object), hole punching on eviction, priority I/O pool (reads > hole punches > writes), direct-I/O 4KiB alignment, slot-hold safety, cold-start rationale | A (with sglang-01 paged-experts port) |
| 02 | copy-engine-lanes | Lane model: duplex aux streams, one-in-flight-per-lane rationale, AtomicBool completion, pin-until-done lifecycle, compute-event handoff (aux waits main), ordered maintenance jobs | A (with slot pager) |
| 03 | platform-facts | sm_120/5090 kernel-coverage trap (fp8 1.2 vs bf16 200 TFLOP/s — tcgen05 is sm_100-only), Windows unsupported verdict, safetensors mmap handle caching, MAX adaptive-speculative-widths prior art | reference |

## How this study changes the program

1. **Architecture validation**: every major decision converged from six independent studies is confirmed by Modular's production design — priority-ordered disk reads, pinned-row direct I/O, eviction metadata off the hot path, completion by polling atomics rather than callbacks. We are not guessing.
2. **Concrete Rust patterns become available immediately**: their `Pollable` trait + lane work-queue shape, the `(priority, seq)` ordered job map, the pin/refcount slot lifecycle — all directly liftable into tensorhive's Rust codebase. This accelerates the paged-experts port (sglang-01) and slot pager (vllm-02) by providing proven Rust idioms instead of translating Python/C++ designs.
3. **The sm_120 fp8 trap is confirmed by Modular's own measurements** — reinforces the exl3-05 guidance: BF16-path is the safe baseline on RTX 5090; fp8/fp4 tcgen05 paths are datacenter-only. No FP8 compute plans for tensorhive.
4. **Windows verdict**: MAX/Mojo officially does not support native Windows either — one more data point that tensorhive's native-Windows disk-bound engine is unexplored territory industry-wide.

## Position in the program

No reordering. The modular study does not add new program items — it **de-risks and accelerates existing ones**:
- sglang-01 paged-experts port gains a production Rust reference implementation for its disk tier (modular-01)
- vllm-02 slot pager gains the lane/copy-engine completion discipline (modular-02)
- measure-first (trtllm-02 + lmdeploy-03) still gates everything
