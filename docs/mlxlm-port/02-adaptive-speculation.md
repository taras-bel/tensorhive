# 02 — Adaptive speculation: draft-depth controllers, rollback consensus, kernel window

**Value: HIGH — completes exl3-port 04 | Effort: MEDIUM | Phase C**

exl3-port 04 established: speculation is the big lever, verify parity is the prerequisite,
shallow drafts win. This corpus adds the **control theory** (how to pick depth online),
the **rollback engineering consensus** (5 forks converged), and a **hard kernel constraint**
(verify must stay in the weight-reuse window).

## 1. Adaptive draft depth — the meow optimal controller (best in corpus)

`redjumpfox/mlx-meow generate.py mtp_generate_step` (~580 lines), two controllers:

**Greedy heuristic**: grow depth on full acceptance; shrink when sliding-window acceptance
drops below `n/(n+1)` — the marginal-acceptance breakeven.

**Optimal controller** — the only fork maximizing the true objective:
```
E[tokens](n, α) = Σ_{k} (k+1)·α^k·(1−α) + (n+1)·α^n      (expected accepted per round)
cost(n) = t_backbone + n · t_draft                        (measured, per machine)
pick n* = argmax E[tokens]/cost
```
- α estimated per-position via EMA; periodic probe rounds (`optimal:probe:K`, default 20)
  run a full-depth draft to measure per-position Δα
- ipsupport variant: decayed Beta-binomial per-position stats (prior 50%, decay 0.95),
  probe k±1 every 16 iterations

**tensorhive adaptation**: our cost model differs from theirs — for us cost(n) is dominated
by **expert-union paging**, not draft compute:
```
cost(n) ≈ t_backbone_disk(union of experts across n+1 rows) + n·t_draft
```
Round-cost table measured empirically (exl3 04 step 1) — the controller then runs verbatim.
Expected optimum: shallow (2-5), confirmed by every measurement in the corpus:
- phrz EAGLE3 on sparse MoE: block2=32, block4=24, block6=17 tok/s
- avlp12: verify width drifting to mean 9.5/max16 cost **43% throughput**; block 8 optimal
- krystophny: mis-speculated wide verifies cost ~0.3 plain-steps per extra token on MoE
- benjamin depth-1 ceiling formula: speedup = (1+a)/(2−a); a=0.85→1.32×

## 2. The rollback consensus (5 independent forks, same design)

meow (gdn_tape), joshua (`_spec_history`), avlp12 (pending-carry), benjamin (mark/capture),
krystophny (trimmable cache) all converged:

1. **Snapshot state/offsets before verify**
2. **Prefer replay/carry over re-forward**; wholesale restore only when k_accepted == 0
3. For attention: rollback = `cache_len -= rejected` — free
4. For recurrent/SSM state: per-token checkpoints during verify, commit at accepted boundary

**avlp12 rollback-by-carry** (the most elegant): rejected-but-unverified tokens are not
restored at all — they're carried into the next verify pass; one target forward per step
at ANY acceptance rate. Naive replay measured **0.4× plain decode** — the naive approach
is worse than nothing. This is the design tensorhive must implement.

For Mixtral (pure attention): rollback is trivial length truncation — no tape needed.
But the sampler state / token feed must carry correctly.

## 3. The kernel-window constraint (avlp12 fast_qmm + ipsupport qgemm)

Measured pathology on both Metal and (independently) exllamav3: small-M quantized matmul
re-reads weights per row — **30-58 GB/s at M=4..8 vs 92 GB/s at M=1** (ipsupport).
Weights must be read/decoded ONCE per verify window for all rows:

- avlp12: fused 8×8 MMA tile kernel, crossover measured: stock wins M<4, custom wins
  1.37-1.92× at M=6-8; dispatch heuristic M_MIN=6; **benchmark as dependent chains —
  latency not throughput decides in decode**
- danielusg (exl3): 8 rows same experts 181µs vs 524µs disjoint — the CUDA confirmation

**tensorhive rule**: the verify path processes rows per-expert, not per-row — for each
resident expert, all rows routed to it compute in one weight-stationary pass. Our CPU
tiled GEMM prefill already does this; decode verify needs the same discipline on both
CPU and GPU paths. For disk-bound experts the weight is read once regardless — the
constraint binds on the COMPUTE side for RAM/VRAM-resident experts.

## 4. Prompt-lookup drafting — the zero-cost first step (krystophny)

`_find_suffix_draft`: n-gram suffix match against the current context (n≤6, min_match=4,
draft≤6). No weights, no training, ~15 lines. Wins on repetitive output (code, structured
text, reasoning loops). daizz's blueprint extends it: incremental suffix index updated per
generated token (patch only the tail window), search 4-gram→1-gram reversed.

Also upstream exllamav3 `ngram.py` — frozen SAM banks over a corpus (exl3-port 04 option 1).
**Order of implementation**: context-local prompt lookup first (free), corpus SAM later if
acceptance justifies.

## 5. Supporting details worth copying

- **Truncated rejection sampling correctness** (meow): draft AND target logits pass through
  the client's top-p/top-k before acceptance comparison — most implementations get this wrong
- **Draft-head precision schedule** (meow): later draft positions tolerate lower precision
  (`8,8,4` bits per position) — applicable if a trained drafter ever lands
- **EMA-based disable** (daizz blueprint): acceptance EMA < 0.3 → speculation off entirely;
  hard-off at batch_size ≥ 8 (server concern, not ours)
- **FSM/grammar interaction** (velum): structured-decoding FSM state must also rollback —
  note for future constrained generation
- Acceptance telemetry counters — one-liners, add with the harness (sealad pattern)

## Implementation order (merged into exl3-port 04 plan)

1. Verify-parity harness (exl3 04) — unchanged, still first
2. **Prompt-lookup proposer** — trivial, zero-risk, immediate measurement of acceptance
   rates on real workloads (informs whether deeper investment pays)
3. Weight-stationary multi-row verify kernels (the window constraint)
4. Rollback-by-carry engine loop
5. Adaptive depth controller (meow optimal formula with our disk-dominated cost table)
6. Then evaluate trained drafters (Flash-Next MTP / ngram-SAM corpus)
