# 04 — Routed-Expert Replay in the Prefix Trie (upstream lmdeploy)

## Source

Upstream lmdeploy (verified in clone): `lmdeploy/pytorch/paging/block_trie/trie.py`, `node.py`, `checkpoint.py`, `README.md`; config `enable_return_routed_experts`; consumers in `engine/engine_instance.py`, `strategies/ar/sequence.py`, `kv_connector/mooncake/`.

## What upstream built

The prefix-caching block trie optionally stores **per-block routed-expert history** alongside KV identity:

- `Node.routed_experts` — numpy array of expert selections for the block's tokens, attached when a sequence that recorded them is cached (`_try_cache_node_routed_experts`).
- On a prefix cache hit, `_append_matched_routed_experts` **replays** the cached routing decisions into the new sequence — the hit enriches the sequence with full routing history without recompute.
- Design rules (verbatim from their comments): routed experts "enrich a hit when complete block rows are available, but they are **not part of cache identity**" — routing never affects matching; slices must be complete per-block or the replay is skipped entirely.
- matrix72c's fork contributes one correctness fix: migrated-prompt placeholder rows must never enter the cache.
- The primary consumer in their system is export/observability (`enable_return_routed_experts` → API outputs, mooncake disaggregated serving). They do not appear to use it for prefetch — but the infrastructure is exactly what a prefetch oracle needs.

## Why this matters for tensorhive — the zero-cost perfect oracle

The SSD prefetch lookahead (sglang-port/02) needs an oracle for future expert selections. Candidates ranked by cost/accuracy: momentum (cheap, ~70% claimed), router-lookahead (one layer ahead, needs validation), statistical (measured weak: 38.7%). **Cached routing history is perfect and free** wherever it applies: in agentic/coding workloads the same long prefix (system prompt + conversation + file context) is re-fed every turn. When the prompt-cache tier (mlxlm-port/03) hits, the attached routing history tells us exactly which experts every layer will need for the entire prefix span — prefill expert-major waves (sglang-port/06) become fully deterministic, and even the first decode steps after the prefix can be partly anticipated.

Note the asymmetry: this helps prefill-heavy agentic workloads enormously and steady decode not at all (decode routing is new every token). It composes with, not replaces, the momentum/lookahead oracles.

## Design constraints to copy verbatim

1. **Routing is never part of cache identity** — match on token ids (+ multimodal hashes) exactly as before; routing is an optional enrichment only.
2. **Complete rows or nothing** — replay only full-block routing rows; partial rows are dropped silently rather than padded with guesses.
3. **Replay is copy-on-attach** — the cached arrays are immutable; sequences get copies.
4. **Placeholder exclusion** (matrix72c): rows that were never actually computed must never be cached. For tensorhive the analog: if prefill is ever short-circuited (expert-major waves skipping cold experts?), those tokens' routing rows are invalid and must be excluded.

## Integration points

- Data layout: per block of N tokens: `routing[N][L][k]` expert ids — for Mixtral k=2, L=56, block 16 tokens → 16×112 u8 = 1.8KB per block. Negligible next to KV.
- The trace infrastructure (trtllm-port/02) already records exactly this data — the cache tier just persists it keyed by block hash.
- Consumer: expert-major prefill planner reads the replayed routing to build exact wave plans; eviction/prefetch oracles read the first decode steps' rows as a Bayesian prior.

## Validation plan

1. Measure on real agentic sessions: what fraction of prompt tokens repeat across turns? (If low, deprioritize the whole feature.)
2. Simulate: prefill time with exact prefetch vs current. Expected: near-total elimination of demand-miss stalls during cached-prefix prefill.

## Effort

Folded into the SSD prompt-cache tier work (mlxlm-port/03) — routing persistence adds perhaps half a day to that project. Not standalone.

## Dead ends

- Do not use replayed routing beyond its token span — it says nothing about new decode tokens.
- Do not make routing part of block identity "for consistency" — their explicit design choice not to is correct: routing is deterministic given weights+tokens but is an output, not an input.
