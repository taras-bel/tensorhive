# Hugging Face org scan — the distribution layer, not an engine ecosystem

Scope: targeted search of `org:huggingface` — transformers/accelerate offload internals, TGI, candle, kernels hub, pi-llama, optimum-quanto, MoE/expert/offload repo search. Scan time ~40 minutes.

## The org's role in the ecosystem — confirmed negative space #6

Hugging Face is the **distribution and modeling layer** of the ecosystem, not engine innovation: model definitions (transformers), training parallelism (FSDP/expert parallelism for multi-GPU clusters), quantization wrappers (optimum-quanto), serving frontends (TGI), the Rust framework layer (candle). Zero memory-tiered/streaming MoE inference work anywhere in the org — the problem class remains exclusive to the already-mapped independent engines. This is the strongest negative-space signal yet: if the largest ML organization in the world doesn't work on consumer-memory-tiered inference, the niche is structurally underserved, not just accidentally empty.

## The one genuinely useful extraction: accelerate's offload.py — the canonical naive baseline

`src/accelerate/utils/offload.py` — this is the implementation every "N× faster than naive offload" claim in the literature is measured against, now precisely characterized:

- Per-weight **numpy memmap files** (`.dat` per tensor, bf16/fp8 reinterpreted as int16/int8 because numpy lacks the dtypes)
- Layer-granular, **synchronous**: a weight is memmapped into place when its module runs; no prefetch, no overlap, no alignment discipline, no readahead control, no grouping — the OS page cache is the entire "tier design"
- The offload *index* is a JSON of dtype+shape; loading reconstructs via `np.memmap` views copied into torch tensors

Every pathology the ninfer/weaver measurements documented (mmap fault storms, no depth control, serialized latency) is present here by construction — this is the strawman. **For tensorhive's benchmarking narrative**: our comparison baseline is well-defined (accelerate offload ≈ the 0.1–0.5 tok/s class), and more importantly the delta between it and a managed tier is now fully explained mechanism-by-mechanism, not just measured.

## Marginal items noted

- **kernels** (811★) — HF's kernel hub: prebuilt CUDA kernels distributed via Hub with versioned ABI. Relevant at distribution time for tensorhive's kernels, not before
- candle has quantized mmq/mmvq fast paths — but mistral.rs--scan already covered that layer; nothing new
- TGI: production serving frontend, fit-in-memory; no extraction
- expert_parallelism docs — multi-GPU training parallelism, different problem

## Banked value

Low but positive: the naive-baseline characterization sharpens our measurement narrative, and negative-space #6 closes the last major org. The HF scan confirms what the ninfer study already implied — the consumer-MoE tiering niche is occupied by a handful of independent engines exactly because the big ecosystem players don't consider it their problem.
