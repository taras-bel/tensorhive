# 03 — Platform Facts and Misc Verified Lessons (modular upstream)

## sm_120 / RTX 5090 kernel-coverage trap — CONFIRMED BY MODULAR'S OWN NUMBERS

Source: modular/modular tracking issue #6570 and fixes #6596/#6599; `mojo/stdlib/std/gpu/host/info.mojo` (sm_120 = RTX 5090, sm_count=170, consumer Blackwell: 100KB smem/SM, 48 warps/SM).

Measured: RTX 5090 achieved **~1.2 TFLOP/s FP8 vs ~200 TFLOP/s BF16** because fp8/fp4 matmul kernels use `tcgen05` instructions that exist only on sm_100 (datacenter Blackwell) — consumer sm_120 fell through to naive fallback kernels. Fixes route fp8 to cuBLASLt instead.

**tensorhive rule, now triple-confirmed** (exl3-05 echowarp, vllm ecosystem, modular): the RTX 5090 is a BF16/FP16 tensor-core machine; all FP8/FP4 compute paths are datacenter-only regardless of what the marketing says. Our GGUF Q2_K dequant-to-fp16 GEMV path is the correct design; no fp8 compute plans, ever. Also confirms sm_count=170 for kernel grid sizing (exl3-05).

## Windows verdict — industry-wide confirmation

MAX/Mojo officially support Linux + macOS only; Windows = WSL at best ("pip install max: not available for Windows"; native Windows Mojo announced but not shipped). Combined with: TRT-LLM zero consumer paths, vLLM Windows forks being one-person patches, lmdeploy Windows = build-only support — **tensorhive's native-Windows disk-bound MoE engine is industrially unexplored territory**. No prior art exists for WDDM-specific pinned-memory/copy behavior at our scale; every WDDM assumption must be benchmarked locally (vllm-06 experiment matrix remains the plan).

## Safetensors mmap handle caching (verified upstream commit)

`max/python/max/graph/weights/load_safetensors.py`: re-mapping per tensor "easily exhausted the 128TB virtual memory limit" on MoE models with hundreds of expert weights per file — they cache `safe_open` handles per file. **tensorhive lesson**: open file handles / mapping views per GGUF shard once at startup, cache forever; never open-per-read. Our current design already keeps the GGUF open — this confirms and extends to any future repacked per-layer files: open all 56 layer files once, keep handles in the tier struct.

## MAX speculative decoding — adaptive width prior art

`max/python/max/pipelines/speculative/`: eagle/eagle3/mtp/dflash/dspark proposers with `--num-speculative-tokens` and **`--adaptive-speculative-widths`** flags; `SequentialDriver` runs a 7-phase loop (merge, verify, mask, accept, shift, propose, pack). No ngram/retrieval proposer — all model-based, all irrelevant for weightless drafting, BUT: the adaptive-width flag is more industry validation that speculation depth must be runtime-adaptive (vllm-03 controller, sglang-03 ridge point, mlxlm-02 controllers — fourth independent convergence).

The 7-phase loop decomposition is a clean checklist for our verify implementation order: merge (accepted tokens into sequence) → verify (forward pass) → mask (compare) → accept (count) → shift (KV/state realignment) → propose (next draft) → pack (batch update). Compare with the rollback-by-carry design (mlxlm-02) before implementing `shift`.

## MoE kernels — nothing transferable

`max/kernels/src/nn/moe.mojo` + `grouped_matmul.mojo`: warp-vote bucket sort of tokens by expert, `block_idx.z` = expert slot dispatch, `expert_id == -1` zero-fill for inactive tiles. All assume every expert is resident in VRAM. Mojo, not Rust. sm_120 coverage immature. **Nothing to port** — recorded so nobody revisits.

## AsyncRT — one design dogma worth restating

Their C++ runtime excludes blocking I/O entirely: work items never block, one OS thread per core, only top-level await blocks; blocking file I/O lives on the dedicated lane pool instead (the kv-tier-connector split). tensorhive already has this shape by intention — this is professional validation: **never run a blocking NVMe read on a compute-scheduling thread; I/O lanes are separate, bounded, priority-ordered** (modular-01/02).

## `hyukudan/tierstream` — external pointer

The analysis surfaced this small project: a 3-tier VRAM/pinned-RAM/NVMe weight-unit cache with an address table. Unverified, small, but the closest named prior art to tensorhive's exact architecture. Worth 30 minutes of reading before finalizing the tier metadata design (address-table-per-unit vs our planned slot-map).

## Integration points

- BF16-only rule → kernel config validation (exl3-05).
- Handle caching → trivial audit item, fold into measure-first phase.
- 7-phase verify checklist → trtllm-01/exl3-04 speculation implementation.
- tierstream review → one-time homework before sglang-01 implementation starts.

## Effort

Zero standalone — reference facts folded into the items they constrain.
