# smolmaxxing study — flash-streaming craft and two levers found nowhere else

Source: `hyperionaidev/smolmaxxing` (1,263★, patched llama.cpp, C), docs/how-it-works.md + lessons.md (165 numbered experiments, measured on-device, negative results included) read in full. Targets: TV boxes/phones/tablets with 0.5–2 GB RAM — yet the MoE-flash-streaming problem shape is ours in miniature, and several findings transfer directly. Scan time ~45 minutes.

## 1. Cache-aware routing — a lever absent from the entire rest of the program

`GGML_MOE_BIAS`: add a small bonus to the router scores of experts already cache-resident, so the model *routes toward what we have*. Measured on-device: misses cut **13% → ~2%**; combined with prefetch turned 4.4 → 7.2 tok/s (+64%). Crucially, they priced it honestly:

- **The bias must scale to the router's score distribution**: Ling's sigmoid outputs (0–1 range) tolerate bias 0.25; Qwen's softmax over 256 experts leaves most experts under 0.05 — bias 0.02 costs **+7% perplexity**, bias 0.005 halves misses for **+0.7%** (E162/E163).
- This is a quality-for-traffic tradeoff dial with measured price tags — the first in the program. The ninfer/infernix culture forbids approximate execution categorically; smolmaxxing measures the cost of a bounded deviation instead. Not obviously wrong: a 2× miss reduction at +0.7% PPL is a legitimate engineering tradeoff *if the user chooses it*.
- For tensorhive: keep as an optional flag, gated behind the same KL-divergence validation harness as quantization decisions. Reference: arXiv 2412.00099. The correct implementation detail is calibration per-model of the bias scale against the router's own score histogram.

## 2. Pre-gated router prefetch — and the reconciliation with weaver's negative

Their prefetch: apply **layer L+2's actual router** to layer L's hidden state (with the model's own selection bias + cache bonus) and preload the predicted experts. Loads **~60% of misses before they're needed**. Weaver measured the transition-matrix oracle at 1.9% precision and catastrophic cost. Both measurements are real — the reconciliation:

1. **Different information**: smolmaxxing uses the *true router weights of a future layer* on the current hidden state — real information, degraded only by hidden-state drift across layers. Weaver used a transition matrix over routing history — pure popularity statistics. Router-on-current-state is strictly stronger informationally.
2. **Different cache coverage**: smolmaxxing's pool is 43/128 experts per layer (~34%); misses include many *popular, predictable* experts. Weaver's cache hit 90%; misses were the unpredictable tail. **Prefetch value is a function of coverage**: prediction helps when the cache is too small to hold the popular set; it is redundant exactly when the cache works.
3. **Different cost of a wrong guess**: flash reads at their scale are small and the verify-before-use design makes errors cost time only; weaver counted every speculative byte against saturated disk bandwidth.

For tensorhive: coverage will be high (67–89% in RAM), so the weaver regime dominates in steady state — but during warmup, cold start, or degraded-memory operation, router-on-current-state prefetch is a legitimate mechanism worth keeping in the design space. Implement the *interface* for it; enable by replay evidence.

## 3. The silent-corruption lesson specific to MoE — read this twice

Their routing hook defaulted to 8 experts/token; Qwen3-Next uses 10. Ranks 9–10 then **ran on empty pages — nothing failed, perplexity moved only 0.1%, only speed was wrong by 10%** (E166). An MoE engine can serve garbage experts and produce *plausible* output — the failure is invisible to perplexity and nearly invisible to users. Their verify mode (`GGML_STREAM_VERIFY` compares every streamed tensor against the file) caught two other silent-corruption bugs that "gave plausible speeds and wrong numbers".

Non-negotiables for tensorhive: (a) expert counts/indices always derived from the model, never hardcoded; (b) a verify mode that checks *all* experts the model asked for, not just the ones the engine loaded; (c) empty/never-filled expert memory must be poisoned or asserted-never-computed, not zero — zeros produce plausible wrong output; (d) cross-validation against llama.cpp reference outputs in the harness (ninfer-07's teacher-forced agreement standard).

## 4. Flash-bound speculation economics — measured in both directions

- On the flash-bound model, MTP verify of 2 tokens costs ≈ one weight pass whatever the width — **+69% decode**. On the same model in-RAM, speculation **lost** (E31). The regime-dependence of kt-05/mlc-01 measured in a single controlled pair: speculation pays exactly when weights-traffic-bound, loses when compute/bandwidth-bound. Tensorhive is traffic-bound → positive expectation confirmed again.
- Corollary they state: "**Batching is free when you're flash-bound**" — prompts and verification cost about one pass regardless of size.

## 5. Negative results banked

- **Expert pruning is dead**: keeping the 192/256 most-used experts covering **98.6%** of calibration-token uses cost **+34% perplexity** (E164). Frequency coverage ≠ quality coverage — the tail experts carry irreplaceable function. Nobody may propose static expert elimination again.
- **Vocabulary pruning breaks at scale**: a 60K-row head fine at 2B made a 35B model spell "palindrome" as "palinate" (E163). Not for us.
- **Kernel LRU is worst-case for cyclic scans bigger than cache** — fourth independent mmap/page-cache death notice, from the embedded side this time.
- **Sub-2.5-bit post-training quantization breaks normal models** (E22/23/35) — consistent with the quality floor; our Q2_K is native-trained-tolerant but the boundary is real.

## 6. Hardware-heterogeneity warning that transfers directly

**"On big.LITTLE, leave the little cores out"**: 2 threads on two A78s ran 12.0 tok/s; adding A55s *slowed* it (7.9 at 4t, 6.7 at 8t) because every barrier waits for the slowest core (E161). Our Core Ultra 9 285HX is **P-core/E-core heterogeneous** — the CPU expert lane must either pin to P-cores or use work-stealing fine enough that E-cores never hold the critical path. Barrier-per-tile designs are dangerous on heterogeneous cores. Also: their guided scheduling (each thread grabs `remaining/(2×threads)` rows — E63) is the cheap mitigation, +4-5% even on homogeneous cores.

## 7. Q2_K-class generation quality operations

"Perplexity can't see loops": the 2-bit model scored fine on PPL and still degenerated into loops in 12/13 long free-running answers; repeat penalty 1.15/256 tokens → 1/13 (E99/100). For tensorhive: quality validation must include **long free-running generation statistics** (`loop_stats.py`-style), not just perplexity/KL — especially since we are permanently at Q2_K. 2-bit experts specifically "break long-form coherence after ~250–300 words" — a known-behavioral-boundary to document for users, not a bug we can fix in the engine.

## 8. Small confirmations

Warm-start from most-used-expert lists (6th confirmation of expert-state persistence); hole-punching the original GGUF after repack — the convert-once cache pattern from the embedded side; op-level profiling env switches as the minimum telemetry bar; "check the clock before you tune" (power service capped cores at 1.3/2.4 GHz with nothing in the logs — cf. ninfer's thermal-throttle discard rule).

## Banked value

High for a 45-minute scan: one new lever (routing bias, with prices), one mechanism resurrected with scope conditions (router prefetch), one critical correctness lesson (empty-expert silence), one regime confirmation (speculation on traffic-bound), two permanent negative results (expert pruning, sub-2.5-bit), one direct hardware warning (P/E cores). No architecture changes.
