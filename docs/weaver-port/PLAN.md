# Weaver Study — Implementation Plan for tensorhive

Source: `trowel344/weaver` (4★, Apache-2.0, created 2026-12-01 — two weeks old, zero external crates, pure Rust+CUDA), full clone at `/tmp/weaver`. DESIGN.md (1,537 lines of measurements) + GOALS.md gates + CHANGELOG to v0.9.2 read completely; key claims hand-verified.

## Why this study is uniquely important

weaver is the **only existing open-source implementation of tensorhive's exact architecture in the same language**: Rust, zero-dep, MoE experts bigger than RAM+VRAM, hot set in VRAM, the rest streamed from NVMe through a purpose-built pager. And it is two weeks old — a project *in flight*, hitting in real time the exact problems we are about to hit, documenting everything with a measurement discipline matching the best of the ninfer ecosystem.

Their box is far weaker than ours (RTX 4060 Laptop **8 GiB VRAM, 15 GiB RAM**, PCIe Gen4 ×8 12.5 GB/s, NVMe 3.2 GB/s sustained) — which makes their measurements a *lower bound* on what's achievable, and their constraint-driven design decisions more instructive. Current measured state: 30B-class from disk **48 tok/s at 98.8% disk-free**, 35B hybrid **24.4 cold / 51.7 warm tok/s**, **28.3 tok/s @32k context (2.4× llama.cpp)**, 122B-A10B at 2.0 tok/s. On hardware 3–5× weaker than ours in every dimension.

## Documents

| # | Doc | Content | Priority |
|---|---|---|---|
| 01 | nvme-roofline | The disk measurement corpus: SLC/TLC benchmark trap, depth knee at 8–16, mmap 50–100× death, block-size table, ring-is-not-bandwidth | A — measurement foundation |
| 02 | pager-architecture | The Rust implementation blueprint: container format, reader pool, arrival-order dispatch, aligned buffers, per-reader streams, zero-dep CUDA FFI — directly portable structure | A — core architecture |
| 03 | cache-policy-tension | LRU 68.9% vs aging-LFU 36.9% — the direct contradiction of ninfer/star1872 decayed-frequency, the synthesis, and the exact experiment that resolves it | A — policy design |
| 04 | prefetch-impossibility | The route oracle's measured death and its information-theoretic reason; what remains: CPU-miss-tolerance, structural prefill streaming, the speculation-union nuance | A — strategy correction |
| 05 | cpu-experts-kv-memory | CPU expert lane (AVX2 exact, biggest post-VRAM lever), exclusive RAM tier, conversation-level KV tiering, the 45-OOM-kill memory guard | A/B |

## How weaver corrects the program

1. **Router-prediction lookahead is demoted from primary mechanism to open question** (doc 04). Their transition-matrix oracle measured 1.9% precision and 2.1× slowdown — and the failure is *information-theoretic*, not implementational. infernix's success pattern (structural layer-order streaming + cache policy, no routing prediction) is now the consensus primary path.
2. **Cache policy is empirically unsettled — replay decides** (doc 03). weaver's LRU beat aging-LFU 2:1; star1872's decayed-frequency beat static +34–57%; infernix runs decayed-LFU at 94–97% hits. All three are correct measurements on different models/regimes. Our Mixtral regime (8 experts/layer, huge per-expert bytes) is unlike any of them — the trace-replay harness is not optional, it's the only way to answer.
3. **CPU-expert miss tolerance is promoted again** — now the strongest-validated component in the entire program (five independent production implementations: kt upstream, infernix, capy-flash, ninfer-offload, weaver). weaver's version is Rust+AVX2, the most directly readable.
4. **Measurement harness requirements grow** (doc 01): aged-container benchmarking (SLC trap), teacher-forced routing (attractor trap), in-session A/B (same-binary spread 9.2–11.4 tok/s!), parity-pinned kernels.
5. **The GGUF Q2_K gap is ours to fill**: weaver dequantizes Q2_K bit-exactly to f32 but has no Q2_K GPU kernel (they repack to int4 or fall to host). Their `--recover` lesson (keeping the checkpoint's own rounding: 14.4→25.8 tok/s) argues we must write native Q2_K kernels — no requantizing.
6. **Everything positive about our scale**: their wall was RAM (15 GiB). We have 64 GB — on their ratios, the RAM tier holds most of our 45 GB expert set, and the regime flips from "disk-on-critical-path" to "disk-feeds-background-promotion". Their 12.5 GB/s PCIe x8 vs our measured 48 GB/s zero-copy similarly flips the CPU/GPU arbitration math.
