# 01 — Suffix-Automaton Retrieval Drafting (the best weightless-speculation reference)

## Source

Upstream TensorRT-LLM, Baseten `sa_spec` lineage. Verified in clone at `D:/infer_research/trtllm_forks/repos/upstream/`:

- `tensorrt_llm/_torch/speculative/suffix_automaton.py` — `SAConfig`: `max_seq_len=262144`, `max_slots=256`, `threshold=4`, optional global pool (`effective_pool_size = max(_DEFAULT_POOL_SIZE=64, max_slots)` when enabled). Native bindings: `invoke_extend`, `invoke_extend_ngram`, `invoke_global_search`, `allocate_workspace`.
- `tensorrt_llm/_torch/speculative/ngram.py` — `NGramPoolManager` (verified): pool maps ngram pattern → list of continuations; knobs `max_matching_ngram_size`, `is_keep_all=True` (keep every distinct continuation), `is_use_oldest=True` (prefer oldest match — recency-inverting, interesting), `is_public_pool` (shared across requests vs per-request). `get_draft_tokens` walks pattern sizes from `min(max_matching_ngram_size, prefix_len-1)` down to 1, first hit wins.
- `tensorrt_llm/_torch/speculative/sa_worker.py` — `SAWorker` pipeline: `_generate_draft_tokens` → `_forward_impl` → `_sample_and_accept_draft_tokens`; CUDA-graph-safe metadata preparation.
- `tensorrt_llm/_torch/speculative/sa_enhancer.py` — `SADraftEnhancer.extend_and_prepare` + `maybe_override_all_draft_tokens`: SA drafts **override** base drafter tokens via `torch.where(mask, sa_draft_tokens[:n,:K], draft_tokens)` — i.e. SA is a patch layer on top of whatever base proposer exists.
- `tensorrt_llm/_torch/speculative/speculation_gate.py` — `SpeculationGate` (verified verbatim): rolling window of true acceptance rates, O(1) running sum, **permanently disables speculation** when window-average drops below threshold, once `num_recorded_samples >= window`.
- `tensorrt_llm/_torch/speculative/accept_stats.py` — `DFlashAcceptStatsRecorder`: per-position acceptance histograms, draft-confidence binned histograms (`_conf_bin`), `calibration_table` merging snapshots across ranks.
- Claimed effect (NVIDIA/Baseten): SA combined with MTP boosts acceptance up to 40%.

## Why this is the reference to port

Across all five studied ecosystems, weightless (CPU, no extra weight reads) drafting exists in three lineages: vLLM suffix-speculator (ring corpus + golden-ratio hashing), sglang SSSD (tree drafts + live self-index), and TRT-LLM SA+ngram (this one). TRT-LLM's is the most production-complete **control plane**: native automaton with preallocated workspace, pool-sharing policy knobs, an enhancer that *merges* retrieval drafts with a base proposer instead of replacing it, acceptance telemetry with calibration tables, and a circuit breaker. vLLM's speculator is simpler to write from scratch; TRT-LLM tells us how to *operate* it.

For tensorhive the drafter must be weightless — any draft model's weight reads would thrash the 10GB expert cache. All three lineages agree on that.

## Algorithm to implement (Rust, CPU-only)

```
Core automaton (per generation stream):
  - suffix automaton over the token sequence of THIS session (live self-index, sglang/SSSD agrees)
  - extend with every accepted token immediately after verify (not after emit — include rejected-then-corrected tokens too)
  - search: longest suffix of current context matching a historical position; draft = continuation tokens after that position

Draft merge policy (from sa_enhancer):
  - SA draft overrides base ngram draft positions where SA has a confident match (length >= threshold=4)
  - else fall back to ngram pool continuation

NGram pool (from ngram.py):
  - map pattern (last k tokens, k = max_matching..1) -> continuations
  - keep-all distinct continuations; pick oldest match (is_use_oldest=True — matches earliest occurrence = most "canonical" continuation; measure both)

Control plane (from speculation_gate + accept_stats):
  - per-iteration acceptance rate = accepted/(drafted) recorded
  - rolling window W (they use configurable; suggest 32-64 iterations)
  - if window avg < threshold -> disable speculation PERMANENTLY for this session (their design) or for a cooldown (our adaptation — disk-bound economics differ: a dry patch can end)
  - per-position acceptance histogram + draft-confidence calibration table dumped for offline analysis
```

## Integration points in tensorhive

- New module `src/spec/suffix_automaton.rs` — the automaton itself is ~150 lines in Rust (standard SAM construction: states with `len`, `link`, `next` transitions; extend in O(1) amortized).
- `src/spec/ngram_pool.rs` — HashMap<u64 pattern-hash, SmallVec<continuation>>; golden-ratio hashing of 2/4/8-grams per vLLM lineage.
- `src/spec/gate.rs` — SpeculationGate port verbatim; add cooldown-re-enable variant behind a flag, measure both.
- Decode loop: after verify step, feed accepted tokens into automaton before next draft round. Draft length adaptive per sglang-port/03 (traffic-aware depth).
- Telemetry: reuse histogram format of trtllm-port/02 for offline acceptance analysis.

## Critical tensorhive-specific adaptation — depth is traffic-limited

Their threshold/draft-length tuning assumes compute-bound verification. Ours is disk-bound: verify of k tokens touches `E·(1−(1−2/8)^k)` distinct experts for Mixtral (k=4 → ~6 of 8). The gate's threshold must therefore be calibrated against **expert traffic per emitted token**, not raw acceptance — see sglang-port/03. The automaton/pool/gate machinery is unchanged; only the depth controller differs.

## Validation plan

1. Offline first: instrument decode to dump emitted token streams; replay automaton offline → measure acceptance length distribution at depths 1..16 on real sessions before any GPU work. Cost: hours. Decision gate: if mean acceptance < 1.5 at depth 4 on agentic/coding workloads, deprioritize.
2. Verify-parity harness per exl3-port/04 BEFORE merging: verify batches are numerically unequal to AR decode; measure flip rate.
3. A/B in decode loop: tokens/sec with gate forced-off vs adaptive.

## Effort

Automaton+pool: 1 day. Gate+stats: half day. Offline replay harness: half day. Depth controller integration with expert-traffic cost model: 1-2 days (depends on sglang-port/03 measurements).

## Dead ends documented by upstream

- Private (per-request) pools without public sharing: their TODO comments show public pool update strategy is unsolved — for batch=1 tensorhive this is moot (single stream = private IS public).
- They never re-enable after permanent disable — for long heterogeneous sessions this leaves value on the table; our cooldown variant addresses it.
