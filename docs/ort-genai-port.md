# onnxruntime-genai study — Microsoft's production elastic MoE offload for Windows consumer GPUs

Scope: fork scan (all 19 forks `identical` — pure PR-sync contributor forks, zero independent work, closed in one pass) + **the real finding: upstream itself** ships a production CUDA-graph MoE offload stack for Qwen3.8-Flash (`model.type "qwen4_graph"`), Microsoft-engineered, Windows-first, with measured consumer-GPU numbers. Deep analysis of `src/` verified against docs. MIT.

## 1. The ElasticKvMoeCoordinator — the missing arbiter design

Every tiered engine faces this problem and almost nobody documents the answer: **KV cache growth competes with expert cache for the same VRAM**. Microsoft's production solution (`src/cuda_vmm_paged_tensor.h:254-614`):

- KV memory lives in `VmmPagedTensor` — fixed virtual base (cuMemAddressReserve for the whole span) + physical pages mapped on demand in 2 MiB granularity. **CUDA graphs keep valid pointers** because the VA never moves — convergent with ninfer's VMM arena (proof #2 that this is the correct shape).
- Before mapping new KV pages: check free VRAM against a WDDM-tuned floor — **1,792 MiB on ≥20 GiB cards** ("~1.75 GiB headroom below WDDM's paging cliff", calibrated for 256K context); 416/192 MiB cold/warm on smaller cards. Deficit rounds up to 64 MiB and goes to the runtime as a **reclaim request** — the MoE offload evicts its coldest GPU expert slots.
- **Eviction is zero-copy**: source bytes stay in package files/host RAM, so eviction is just `slot = -1` — refill is re-reading. Fifth independent confirmation of read-in-place/drop-eviction (infernix's core rule).
- When KV drains, the reclaim floor drops back and evicted experts may return — **symmetric hysteresis**, plus shrink only after >64K turns to avoid thrash. A device-wide recursive lease spans free-check→reclaim→map→rollback so concurrent pools can't steal freshly reclaimed VRAM. Failure mode: a step is *deferred*, never OOMed.
- VMM failure discipline: driver refusal to unmap flips the tensor unhealthy (refuses future mapping); `ReleaseAll` *leaks the VA span deliberately* rather than risk faulting in-flight async writes. And: contiguous page runs allocated as one `cuMemCreate` **"to minimize WDDM residency handles"** — WDDM-specific accounting overhead we didn't know about.

## 2. CUDA graphs × adaptive speculation — a third answer

The program now has three distinct production answers to "graphs are static, speculation width is dynamic":

1. ninfer: capture per-width graphs (W∈[2,8]) — memory cost, simple
2. krasis: device pointer table updated by 32B host writes — for residency
3. **Microsoft: the graph is fixed; the width is a device-memory input.** Control word 14 in mapped memory carries active-verify-rows; the host writes the row budget there; `dflash_select` reads it *on device inside the captured graph* and trims the window. No recapture, no host round-trip, width adapts per cycle.

Plus the **folded decode cycle**: MTP head inside the verify graph — one graph launch per draft+verify cycle (v12 stack). And the acceptance feedback is priced: default per-row cost **120 milli-units offloaded vs 50 full-GPU** — verify rows cost 2.4× more when experts are offloaded, so the margin shrinks (default margin 2, GGUF packages ship 1). This is the first quantified interaction between offload state and speculation economics — our cost(k) model must be residency-dependent, exactly as kt-05 suspected.

## 3. WDDM operational knowledge (Microsoft-grade, measured)

- **Small copies as kernels, not cudaMemcpyAsync** — "on WDDM every switch between copy-engine operations serializes" (`kernels.h:106-117`). Third independent confirmation (ninfer SM-uploads, cfao doorbells).
- **CPU-expert thread priority `highest` → decode rounds 9% faster** on RTX 5090 (`package_io.py:834-836`). One-line operational detail for our CPU lane, measured by Microsoft.
- **Pinned host memory fractions**: pinned KV capped at **1/8 host RAM** (package) or **1/18** (auto, <48 GiB) explicitly "so cold MoE experts keep OS standby-cache headroom" — the OS page cache deliberately preserved as a tier, with ratios. Contrast infernix's bypass-page-cache purity — a real design fork to evaluate: page-cache tier is zero-management but uncontrolled; measured answers differ by workload. Our replay harness should include both.
- Consumer 16GB WDDM profiles cap chunk 4096/scheduled 4096/snapshots 0; P2P enable is a safe no-op under WDDM.
- cudaMemGetInfo spans local+shared — confirmed again (ninfer-01).

## 4. Measured consumer-GPU calibration points (Windows 11 WDDM, DFlash2)

- 1× RTX 5060 Ti 16GB, all-offload: **20–27 tok/s, CPU-tail bound 111–137 ms/cycle** — the CPU lane becomes the bottleneck exactly as our regime analysis predicts
- 2-GPU parallel: 34–81 tok/s; 3×16GB reaches 100% residency for 17.3 GiB experts
- Pipelined prefill 800–950 tok/s across 8K–64K contexts
- Runtime profiles shipped per tier: `consumer-gpu-12gb` (offload required, popularity file), `-24gb` (reserve 2.578 GiB, hot KV cache 16,448 tokens, 10 stream layers), `-32/48/64gb` (offload off). **The 24gb profile constants are directly relevant to our card** — a Microsoft-calibrated starting point.

## 5. Architecture confirmations (no longer novel — the count matters)

- Static popularity placement: `expert-profile.bin` STRP ranked pairs, Zipfian water-filling — confirmation #4 of program item 2
- Cold experts that fit nowhere execute on CPU (AVX-512 pool, Q8_0 activations) — confirmation #6 of the CPU lane
- Popularity-driven GPU slot budget `"auto"` = free VRAM minus reserve — measured budgeting again
- Prefill wave streaming + parallel multi-GPU expert slabs — out of our single-GPU scope, noted
- PLE table: mmap'd shards registered for zero-copy with fallback, host gather for wide calls, n-gram row cache, overlap during layer-0 — but notably **staged host-gather tables cannot be used inside CUDA graph capture** (host work doesn't replay) — a constraint on graph coverage we must design around

## 6. What we take

1. ElasticKvMoeCoordinator shape: VMM-paged KV + reclaim-pressure protocol + hysteresis + deferral-instead-of-OOM. Our KV and expert cache must be designed as one coordinated memory system from day one, not two independent ones.
2. Device-memory-input widths for speculation graphs — simplest of the three answers for our case; combine with krasis's pointer table for residency.
3. Verify-row pricing residency-dependent (120 vs 50) — input to cost(k) model.
4. Thread priority highest for CPU lane; small copies as kernels under WDDM; WDDM residency handles minimized by contiguous runs.
5. The 24gb consumer profile constants as calibration starting point; 1/8-vs-1/18 pinned fractions for the RAM budget.
6. Quality caveat the other way: their stack is ONNXRuntime-EP-coupled and Qwen4-only; nothing portable at code level, but the *protocols* are documented precisely enough to reimplement.
