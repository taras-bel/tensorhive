# krasis study — the fifth production implementation, and the coverage→hit-rate curve

Source: `brontoguana/krasis` (530★, Rust+CUDA+Python, **SSPL-1.0** — no code copying), full-tree agent analysis verified against docs. The most model-diverse consumer-MoE engine found: DeepSeek-V4 304B, Qwen3-235B/397B, Step-3.7, Nemotron, GLM — all on single consumer GPUs (RTX 5090 32GB, A6000, PRO 6000). Serving hot path entirely Rust+CUDA (104k-line `gpu_decode.rs`); Python is launcher/HTTP only. Commercial backing; serious measurement culture (honest variance caveats in STATS files).

## 1. The coverage→hit-rate curve — first real data in the program

Measured across models and cards (CHANGELOG/BENCHMARKS):

| Residency | Hit rate | Model / card |
|---|---|---|
| 60.5% (6,660/11,008) | **94.6–95.3%** | DeepSeek-V4, PRO 6000 96GB |
| 12.9% (1,420/11,008) | 63.1% | DeepSeek-V4, RTX 5090 |
| 7.6% (2,320/30,720) | 41.9% | Ornith-397B, RTX 5090 |
| 66.6% (16,362/24,576) | ~88 tok/s decode | Qwen3-Coder-Next, 5090 |
| 23% | 247 hit + 87 cold/token, 674 MB/tok cold DMA | Step-3.7, 5090 — still 21–23 tok/s |

Reading: the curve is steep at low coverage and flattens — hits grow much faster than residency at the low end (7.6% residency buys 42% hits) because routing is skewed. But the curve is **model-specific** (compare rows 1–2: same model, hit rate scales with coverage). This validates both program decisions at once: (a) static frequency placement captures most of the value — their static heatmap prefix does the bulk of the work; (b) the exact curve shape must be measured per-model — replay on Mixtral traces is non-negotiable because 8-experts/layer routing has a different skew profile than 256–512-expert models.

## 2. CUDA-graph-compatible dynamic residency — THE mechanism we needed

Their solution to the graphs-vs-dynamic-memory conflict, the cleanest in the program: a **device-side pointer table** `d_expert_ptrs[L*E*4]` (u64 pointers, zero = cold). On load/evict, the host writes **32-byte `cuMemcpyHtoDAsync` updates** into the table — the captured CUDA graph reads pointers *indirectly* and therefore sees residency changes **without recapture**. Combined with:

- **`expert_classify_prepare`** — a single-thread device kernel that partitions routed experts hot/cold by reading the table; hits write pointers directly into the batch; misses append to a **mapped host-visible cold list** with `__threadfence_system` — no host sync on the hot path, the host spins on a volatile flag in pinned memory (the ninfer `cpu_plan_kernel` pattern, convergent invention #2)
- cold DMAs batched on a dedicated copy stream, one event covers the burst; `KRASIS_SPLIT_EXPERT_LAUNCH` launches hot-expert GEMV *before* the cold-DMA wait (arrival-order-ish overlap, again convergent)
- all-hot fast path skips host involvement entirely

For tensorhive: this is the reference design for keeping CUDA graphs in a dynamic-residency engine. Alternative (ninfer's VMM arena) keeps pointers stable by construction; krasis updates the pointers. Both work; krasis's is simpler.

## 3. Residency architecture — several novel mechanisms

1. **Exact-byte static placement**: greedy packing of heatmap-ranked whole experts under a byte-exact budget using real per-expert payload sizes (not counts). Then clipped to actual measured free VRAM minus margin. The frequency-placement implementation shape, concretely.
2. **Entropy-sized recency tail** (`measured_entropy_dynamic_tail_mask`): per-layer effective support `exp(H)` of the measured route distribution decides how many per-layer experts are protected; beyond `ceil(e^H)` the slots become the evictable recency tail. **Principled cache sizing from routing entropy** — no hand-tuned fractions. Our trace-replay harness can compute this directly.
3. **Soft-tier prefill eviction/reload**: the soft VRAM tier is evicted tail-first during prefill (scratch room) and batch-reloaded before decode — one VRAM budget serving both phases. Plus `soft_pressure_cap_chunks` remembers how far eviction was forced so reload doesn't re-overshoot. Simple, effective, transferable.
4. **Prompt-conditioned reload blend**: after each prefill, that prompt's *own* route counts are blended with the global heatmap for the reload ranking — residency retunes per request. Novel mechanism; a cheap approximation of adaptive placement without online policy complexity.
5. **Free promotion**: a cold expert demand-DMA'd anyway gets D2D-copied into a victim slot — future hits cost zero extra H2D. Admission is opportunistic rather than score-gated (contrast: ninfer's strict outrank-the-victim). Budgeted per-request. Simpler design point worth including in the replay comparison.
6. **Approved heatmaps as distributed artifacts**: pre-published checksum-verified heatmaps (router-signature-validated, disjoint from benchmark prompts) downloadable per model — placement-as-infrastructure. Also a quick-startup heatmap collected from held-out prompts at first run. Either way, **static placement needs routing data, and they solved distribution of it**.

## 4. Prefetch done carefully — and still off by default

APFL: previous-token route prediction into prefetch slots, one token ahead. The discipline is exemplary: **demand-gated** (prefetch bytes never compete with demand copies — GPU-wait on the demand event first), **consume-if-ready only** (`cuEventQuery`, unfinished → demand DMA fallback, never stall), byte budget from a measured H2D probe, depth 4 layers. And despite all this care: **off by default**, and the zero-copy mapped fallback (reading cold experts over PCIe in place) exists but is **disabled** in favor of staged DMA. Another data point in the weaver/binarius direction: even well-engineered prediction earns its keep marginally; staged copies are preferred to in-place zero-copy reads on this architecture (contrast ninfer-07's zero-copy-at-T=1 — the difference: ninfer's experts are 2.7MB, krasis's are bigger; zero-copy re-reads cost full bytes every time vs staged copies amortizing into residency).

## 5. rANS weight compression — nuance on the entropy question

`expert_codec`: bit-exact rANS compression of the transfer blob — 16-symbol nibble model for INT4 packed weights, 256-symbol for BF16 scale bytes, **~13.7% smaller corpus**. This does *not* contradict the squish negative result (zstd on Q2_K GGUF: 2.2%): the compressibility lives in Marlin-INT4 nibble distribution slack and BF16 scale bytes. For tensorhive the correct reading: Q2_K weight bits are entropy-dense (dead), but **scale/metadata bytes in any format are compressible**, and the codec only pays if decode-on-GPU is free-ish. Marginal for us — PCIe5 bandwidth is high; priority low, noted.

## 6. Measurement and quality infrastructure worth copying

- **Measured VRAM calibration**: startup probes prefill at several lengths, records transients, folds into a **monotonic envelope**, interpolates budgets = baseline_free − transient − 600MB margin. No hardcoded budgets anywhere. Runtime pressure monitor triggers graduated eviction and a hard exit before real OOM (their version of the memory guard).
- **Quality pricing per quant level published honestly**: HQQ4 attention +3–5% PPL, HQQ6 +0.8–1% on 35B-class; INT4 experts vs BF16 top-k drift measured. Validation = WikiText PPL vs own BF16 + llama-witness cross-engine top-10 containment. Compare: tensorhive runs the model's *native* Q2_K — the reference quantization, zero additional loss — a positioning advantage to state.
- KV: k6v6 (INT6+BF16 scale, 0.875 B/elem) / k4v4 with polar4 V-encoding (Hadamard + radius/angle codes). Exotic; validate only if KV becomes our bottleneck.
- Windows gap: native installer exists but **no WDDM spill protection** — our ninfer-01/06 knowledge is ahead of theirs here.

## 7. Banked deltas

1. Device-pointer-table + 32B updates = CUDA graphs + dynamic residency. Adopt as reference design.
2. exp(H) entropy tail sizing — compute in replay harness.
3. Soft-tier prefill eviction/reload with pressure cap memory.
4. Prompt-blended reload — cheap per-request adaptation; evaluate in replay.
5. Static placement validation #3 — program item 2 further confirmed.
6. Opportunistic promotion (krasis) vs score-gated (ninfer) — add both to replay comparison matrix.
7. Demand-gated consume-if-ready prefetch as the *only* acceptable prefetch discipline, if prefetch ever ships.
