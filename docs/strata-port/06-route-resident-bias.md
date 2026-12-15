# 06 — Route-resident bias (opt-in, lossy)

## Source

- lighttransport `glm_decode.cpp:5829-5952` — STRATA_GLM_ROUTE_AFFINITY:
  GPU-resident experts win router selection within a probability margin:
  measured 0.15 → 62% GPU share at KL 0.198
- v100 `--route-resident`: decode 17 → 43.5 tok/s (Hy4 engine)
- deepseek route tail skip: experts ranked 5-6/6 skipped: 44.8 → 28.7 ms/step
  at KL 0.029-0.032, HumanEval −1.2pt (within noise), GSM8K +0.5
- turing22g negative result: STATIC closed cache + drift refresh degraded
  outputs — the bias must follow the live cache, not a frozen snapshot

## Why this matters for tensorhive specifically

Our hit-rate ceiling is capacity-bound (~35-40% at 15.4 GB VRAM of a 45 GB
working set). No eviction policy fixes that — but the bias SHAPES demand to
fit capacity: routing preferentially selects already-resident experts, so the
working set contracts toward what the cache holds. Cache hit rate is no
longer a passive measurement — it becomes a control target.

Mixtral specifics: top-2 of 8 per layer. Bias candidate selection: within
margin of the #2 expert's score, prefer resident experts. Since routing is
near-uniform naturally, many decisions are close — bias applies often.

## Algorithm

1. Compute router logits as usual (8 values).
2. Apply bonus to resident experts: `score[e] += margin` for each resident e
   (margin in probability units, env-controlled, default 0 = off).
   Implementation detail: lighttransport uploads a per-layer bonus row to GPU
   rebuilt per step; for us simpler — adjust on CPU since router output is
   already downloaded for the top-k decision.
3. Select top-2 over biased scores. Renormalize weights over the selected
   pair as usual.
4. Per-layer margin profile support (lighttransport: sensitive layers keep
   original routing — measured per-layer KL impact guides which).

## Quality measurement harness — mandatory before enabling

The feature is lossy; the entire point is trading small quality for large
speed. Need:
- KL divergence measurement vs unbiased baseline on fixed prompt set
  (deepseek methodology: noise floor 0.012, their tail skip measured 0.029)
- downstream spot check: HumanEval-style or at minimum perplexity on a
  fixed text corpus
- margin sweep: 0.0/0.05/0.1/0.2/0.4 — pick knee of speed-vs-KL curve

## tensorhive integration points

- `src/engine.rs` routing decision: after `router` matvec produces logits,
  before top-k selection — needs residency query into both VRAM cache and
  RAM tier (resident-in-either counts; arguably RAM-resident gets half bonus
  since it still needs PCIe/disk time — tune later, start simple)
- env: `TENSORHIVE_ROUTE_BIAS=0.1`, `TENSORHIVE_ROUTE_BIAS_PROFILE=path.json`
- telemetry: biased-fraction per layer, hit rate, KL tracking in validation
  harness (`examples/klmeasure.rs` — new)

## Interaction with other features

- Synergy with lookahead (doc 01): prefetching predicted experts makes them
  resident, then bias reinforces them — positive feedback loop toward locality.
  Watch for instability: if bias+prefetch lock onto a wrong subset, quality
  degrades without disk relief. Mitigate: cap biased-fraction per layer.
- Orthogonal to `TENSORHIVE_TOPK_DECODE=1` — can combine (top-1 biased is
  the aggressive end of the same tradeoff spectrum).

## Validation

- KL ≤ 0.05 at chosen margin (deepseek's acceptable range), benchmark
  quality spot checks within noise
- hit rate target: ≥55-60% combined VRAM+RAM
- decode improvement expectation: substantial — potentially 1.5-2× when
  hit rate doubles, since miss bytes dominate token time
- OFF by default; documented as quality-affecting in README

## Effort

1 day including the KL harness.
