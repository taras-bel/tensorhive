# vLLM Fork Study — Implementation Plan for tensorhive

Source data: `D:/infer_research/vllm_forks/` (forks_db.json: 25,304 metadata records; compare_db.json: 915 resolved, 213 ahead; 60+ diffs; 30+ clones). Analysis by 4 parallel agents, all significant forks covered.

## What this study changes

vLLM upstream is now extremely mature: adaptive speculative verification with online acceptance estimation, suffix/ngram speculators, UVA/prefetch weight offload, KV tiering connectors. **The single most important reframing**: speculation decisions should use ngram/suffix/context-lookup drafting — NOT a draft model — because a draft model's own weight reads would thrash the 45GB expert working set. jsboige measured context-lookup drafting at 7.4× on repetitive output and +24-59% in the low-concurrency regime that single-user inference lives in. And critically for us: in a disk-bound engine, verification of k draft tokens amortizes each expert read across up to k+1 emitted tokens — speculation attacks the DISK bottleneck directly, not compute.

## Documents

| # | Doc | Content | Phase |
|---|---|---|---|
| 01 | suffix-ngram-drafter | The drafter: pure CPU suffix/ngram/context-lookup. Upstream speculator anatomy, jsboige measurements, no-model rule | A |
| 02 | expert-slot-pager | leoustc slot-cache blueprint + upstream PrefetchOffloader ring + device semaphores | B |
| 03 | adaptive-verify-controller | argmax accepted/cost controller, logistic acceptance estimator, cost tables | B (after 01) |
| 04 | fs-tier-content-addressed | sha256-filename NVMe tier for KV/prompt cache; restart-surviving; production pitfalls | C |
| 05 | zerocopy-vs-bulkcopy | Contested evidence on UVA zero-copy; measurement plan; when each wins | A (measurement) |
| 06 | windows-memory-io | Windows file mappings, commit limits, prefaulting, pin caps, arena discipline | A |
| 07 | gguf-kernel-guidance | tensor-core mmq not dp4a; host-overhead elimination; packed vs dequant threshold | B |
| 08 | phase-separation-telemetry | EB+ phase separation; expert-ID tracing pipeline; calibration methodology | B |

## Interaction with prior studies

- **strata-port 01/02** (RouterLookahead + IO scheduler): vLLM evidence strongly confirms — but adds the protected-scratch-slot rule (Quest negative: speculative prefetch can be 2× WORSE if it evicts residents on wrong guesses).
- **exl3-port 04** (speculation reality): convergent. vLLM adds: the winning drafter class for us is weightless (suffix/ngram), the controller is argmax accepted/cost with profiled tables, and the acceptance estimator is a 50-line online logistic regression.
- **mlxlm-port 01** (SwiftLM queue-depth-24): convergent on deep async IO. vLLM fs-tier adds restart-surviving content-addressed storage.
- **strata-port 04** (PCIe zero-copy): CONTESTED by ampere fork measurements — see doc 05. Must measure both paths on our exact access pattern before committing.

## Measured numbers worth remembering

| Source | Measurement |
|---|---|
| jsboige DFlash2+lookup | quote/copy workload 374 vs 50 tok/s (7.4×); +59% @N=2 concurrency; collapses −46% @N=16 |
| jsboige fstier | fs KV reads 2.1 GB/s; post-restart replay 1.41s vs 11s cold prefill (8×); 98% disk-hit on 17K prompt |
| jsboige llama.cpp mmq | tensor-core MMQ prefill 213→2440 tok/s; vLLM OLMoE decode 202 vs llama.cpp 412 tok/s — gap is 5-6ms/step HOST overhead |
| leoustc | expert slots 16/32/64/72 → 21/34/53/59 tok/s; locality workload 76-82 vs 59 (+30-40%) |
| 5060ti cluster | acceptance length 3.4-6.9 by content; depth 7 beats 5 by +20.5% on repetitive but −3.8% on mixed — adaptive mandatory |
| upstream acceptance estimator | one shared slope + per-position intercepts, cold-start ω=0.5/β=−0.2 transfers across 5+ model families |
| ampere | UVA zero-copy "much slower" than bulk copy for repeated reads; pin cap 50GB (NCCL failure precedent); expandable_segments dead end |
| EB+ (L40S) | +41.9% throughput from exclusive-vs-mixed batching phases on bandwidth-constrained GPUs |

## Phasing

**Phase A (days, independent)**: 01 suffix/ngram drafter skeleton + verify-parity harness (exl3-port 04 prerequisite); 05 zero-copy measurement on real expert-access pattern; 06 Windows arena/pinning discipline (quick audit).

**Phase B (week)**: 02 expert slot pager (merges strata 01-03 as the execution substrate); 03 adaptive controller; 07 kernel upgrades; 08 telemetry+phase separation.

**Phase C**: 04 fs-tier for prompt cache (huge TTFT lever for agentic workloads; converges with mlxlm-port 03).
