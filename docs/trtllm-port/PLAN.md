# TensorRT-LLM Fork Study — Implementation Plan for tensorhive

Source data: `D:/infer_research/trtllm_forks/` (forks_db: 3,014 records; compare scan: 167 resolved, 28 ahead; upstream clone + deep-dive agent; targeted fork diff/clones).

## Ecosystem verdict — fundamentally different from vLLM/sglang

**The TensorRT-LLM fork ecosystem is dead for our purposes; all innovation is NVIDIA-internal in upstream.** Evidence:

- Only 28 forks ahead out of 167 scanned (vs 213/915 for vLLM, 99/507 for sglang).
- The three highest-ahead diffs (andreslavescu +23, jamesthesnake +21, quantjia +22) are byte-identical 268MB snapshots of the **2023-era codebase** (pre-cxx11 ABI static libraries, `gptSession`/`gptManager` API deleted upstream long ago). Their "ahead" counts are few commits on an ancient base — pure noise, zero unique value.
- rmittal (+53) — IPC/executor tweaks + DeepSeek-R1 blog examples, datacenter-only.
- High-star orgs (janhq/cortex 41★, mistralai 17★, nv-auto-deploy) are ahead=0 on default branches; janhq work is 2024-era, nv-auto-deploy has active branches (`ad-fast-iter/gemma4-moe-0409`, `ad-multistream-cudagraph-fix`, `ad-nvfp4-rmsnorm-fusion`) but all target datacenter GPUs/NVFP4.
- **Zero consumer-GPU support anywhere**: no sm_120/5090/GeForce-specific paths in upstream or any fork. TRT-LLM is a datacenter product (B200/H100, NVFP4, multi-node).
- SparseBitNet fork: 1.58-bit quantization experiment — not applicable, we already run Q2_K.

**Strategic conclusion**: tensorhive (consumer Windows, GGUF, disk-bound MoE) fills a niche TRT-LLM does not touch. What we take from this ecosystem is upstream's *mature patterns*, not fork innovations. Confirmed-by-contrast findings: nobody in datacenter land cares about disk-bound expert streaming — the sglang paged_experts gap (demand-driven disk reads) exists here too, worse.

## What IS valuable — upstream reference implementations

| # | Doc | Content | Phase |
|---|---|---|---|
| 01 | suffix-automaton-port | Full SA/ngram retrieval-drafting system: suffix automaton + NGramPoolManager + sa_worker pipeline + SpeculationGate + accept_stats — the most production-hardened weightless-drafting stack found in any ecosystem | A |
| 02 | expert-telemetry | expert_statistic.py per-layer expert histogram collection — the measure-first instrumentation, env-gated, safetensors dumps | A (do first) |
| 03 | async-staging-sync | ready-flag/generation-counter gating for async weight staging; stream-ordered GEMM launches without host syncs; live_rows device control word | B |
| 04 | checkpoint-streaming | rank_striped_read_ahead: striped parallel prefetch into page cache, residency-refresh loop, admission check, POSIX_FADV_DONTNEED release, fingerprint self-heal — applicable to tensorhive prefill/load path | B |
| 05 | kv-tier-patterns | storageManager multi-tier eviction; batchedPageCopy granularities; keep-disk-copy write-through; cold-page quantization — conceptual reuse for expert tiering | C (reference) |

## Cross-study position

TRT-LLM does not change the priority order established by the previous five studies — it **reinforces** it:

1. Measure first (doc 02 gives the exact histogram design).
2. SSD prefetch lookahead (sglang 02) — still nobody does it, confirmed again.
3. Paged-experts port (sglang 01) — TRT-LLM has nothing comparable (it assumes weights fit).
4. **Weightless speculation — TRT-LLM contributes the best reference implementation** (doc 01): their SA+ngram+MTP combination claims up to 40% acceptance boost, with production telemetry (accept_stats) and a circuit breaker (SpeculationGate) nobody else has.
5. Async staging sync patterns (doc 03) — directly portable to the Rust/CUDA implementation of sglang's paged-experts port.

The unique contributions here vs. vLLM's suffix/ngram coverage: TRT-LLM's implementation is the Baseten `sa_spec` lineage — native C++ automaton with workspace allocation, a global+private pool split, an enhancer that merges SA and ngram drafts, and a *permanently-disabling* speculation gate based on rolling acceptance. This is the most complete blueprint for the speculative pipeline control plane.

## Fork noise catalog (do not revisit)

- andreslavescu / jamesthesnake / quantjia — identical 2023 snapshots, no unique content.
- rickyhong (+23), byjswr (+36) — old-base drift dominated by kernel churn; spot-checks showed datacenter-only changes.
- rmittal — IPC hash hardening, DeepSeek-R1 perf notes (TP8/EP8 datacenter).
- janhq/cortex.tensorrt-llm — 2024 inference-server glue (stop-word handlers), dead since mid-2024.
- mistralai — build fixes only (bam4d/build_fixes, tlax/fix_build_v080).
- nv-auto-deploy — active but 100% datacenter: NVFP4 fusion, multistream CUDA graphs for H100/B200. Not portable to sm_120/Windows meaningfully.
- vmarkovtsev — sm87/TRT9.0 experiments, alibi-pow-2; stale.
