# 03 — MTP Verify/Commit Pattern and Deferred State Commit (reference)

## Source

cortexist Xavier fork: `python/mlc_llm/model/qwen35/qwen35_model.py`, `scripts/qwen35_spec.py`, `op/xavier.py`, `cpp/serve/engine_actions/dflash_*.cc`, `model.cc` BatchVerify machinery.

## The architecture they built (for the record)

Qwen3.5's checkpoint ships its own MTP block. Xavier compiled it into the target library as `mtp_prefill/mtp_verify/mtp_step`; the head's K/V lives as **a 17th layer of the target's paged attention cache** (`num_attention_layers + 1`), so "the decoder keeps one hidden state beside the cache and no second model reads the prompt." Verification is a 4-row `verify_hold` step. Measured: head proposes 3 tokens in 32ms/round vs 65-77ms for three 2B-draft steps; **11.7-17.2 tok/s at 68% acceptance** vs 6.1 target-only.

## Why this is reference-only for tensorhive — but the primitive transfers

No MTP/DFlash/EAGLE head exists for dolphin/Mixtral-8x22B GGUF, and training one is out of scope. The architecture itself cannot be used. BUT the commit primitive solves a problem we WILL have:

### verify_hold / commit_rows — deferred commit for non-rollbackable state

Their problem: Qwen3.5's recurrent GDN (gated delta) state **cannot roll back** — once advanced, rejected rows can't be un-applied. Solution: verify packs per-layer rows (`pack_rows` of conv_input/k/v/gate/beta), then `commit_rows(held, rows)` advances state only by the accepted count. The state update is a two-phase hold-then-commit.

**tensorhive analog**: expert-tier state in a speculative verify step has the same shape. When verifying k rows:
- the verify step may fault-in experts for rows that get rejected — but that's fine, experts are read-only cache (no rollback needed)
- HOWEVER: eviction decisions, recency counters, and momentum/predictor state updates triggered by speculated routing are NOT obviously correct if the rows are rejected. The hold-then-commit rule: **routing-driven predictor/cache metadata updates are buffered during verify and committed only for accepted rows**. Rejected-row expert selections must not train the momentum oracle or count as authentic demand in eviction frequency counters — they were never really "needed", they were speculated.
- This is a correctness-of-learning issue, not a crash issue: polluted frequency counters would skew eviction toward speculated experts (compare: Quest's speculative-prefetch-eviction negative result in vllm-02 — same family of hazard).

### GPU-side argmax (small but real)

`BatchArgmax` on GPU: 0.66ms vs 1.17ms CPU — avoids vocab-sized readback per round. tensorhive already keeps the pipeline GPU-side; confirms the rule for the verify path: never read back vocab-width logits to host during verify; transfer only the small accepted-token result. (Our disk-bound budget makes 0.5ms/round negligible — but the readback stall also serializes the pipeline, which is the real cost.)

### Draft-model statelessness note

DFlash draft has NO KV cache — stateless per round, KV recomputed only over committed rows, rejected rows never appended. For retrieval drafting (ours) the analog is trivially satisfied: the suffix automaton indexes only ACCEPTED tokens (already the rule in trtllm-01).

## Integration points

- Speculation implementation (program item 4): two-phase commit protocol for predictor/eviction metadata, designed from the start, not retrofitted.
- Telemetry (trtllm-02): record speculated-vs-committed routing separately — enables measuring exactly how polluted the counters would have been (validates the design).

## Validation plan

1. Unit test: verify with forced rejection — frequency counters and momentum state must be bit-identical to a run that never speculated those rows.
2. Offline replay: compare eviction decisions with naive (speculation-polluted) vs committed-only accounting — quantify the effect on our traces.

## Effort

Design constraint absorbed into speculation implementation — zero standalone cost if planned from the start, significant cost if retrofitted.

## Calibration numbers from their MTP deployment (what a head would be worth)

- Gemma4 12B: 13.26 → 34.37-36.70 tok/s with all optimizations
- Qwen3.5 27B at 8K: 6.1 → 11.7-17.2 tok/s
- Nemotron E4B at 9.5K context: 10.5 → 40.8 tok/s (!)

If a dolphin/Mixtral MTP-compatible artifact ever appears, these ratios justify a re-evaluation. Until then: weightless retrieval only. Note their numbers are small dense models at the COMPUTE+memory floor — our upside at the disk floor is structurally larger because verify amortizes disk reads, not just bandwidth.
