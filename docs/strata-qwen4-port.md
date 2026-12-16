# Strata-Qwen4-35B downstream-tuning scan — compact report

Source: `xiaohj233/Strata-Qwen4-35B-...` (0★, one commit, MIT patches for upstream `Niko1221/Strata 0.1.77` — the engine from program study #1). Not a new architecture: a disciplined single-variable tuning repo with three 0-bit-verified patches and, more valuably, honest ablations including pruned experiments. Scan time ~30 minutes.

## Context: what their regime is (and isn't)

Qwen4-35B-A3B at GSQ-IQ3_XXS on RTX 4070 Laptop **8GB**: all 10,240 experts resident — 1,581 in VRAM slots, 8,659 in 9.54 GiB page-locked RAM — **zero disk reads**, experts stream RAM→VRAM over PCIe per use. Decode 65–93 tok/s, prefill up to 2,036 tok/s at 256K context.

The granularity gap versus tensorhive is decisive and must not be lost: their experts are **~1 MB** each (9.54 GiB / 8,659); ours are **~100 MB**. Their per-token PCIe traffic is a few hundred MB; Mixtral's full-coverage traffic is 11.2 GB/token. Their numbers validate the *mechanism* of RAM-tier PCIe streaming but their performance level does not transfer — our regime was already sized in the ninfer/kt studies.

## Transferable extractions

1. **The CPU-lane value is regime-dependent — measured negative** (their pruned experiment): a CPU-compute fallback for experts passed its 90-expert 0-bit oracle but gave **no E2E gain** — because with tiny 1 MB experts, PCIe streaming is already cheap, and VRAM slots absorbed the hot set (CPU fallback averaged only 1.24–1.31 tok/expert). This *refines* rather than contradicts the program's CPU-lane promotion: the lane's value is a miss-cost comparison. For disk misses (100 ms scale) CPU compute wins enormously; for RAM-resident streaming (2 ms scale at our 48 GB/s) it is roughly a wash. **Consequence for tensorhive: the CPU lane is specifically the disk-miss answer; RAM-tier misses should stream over PCIe.** The tier decision logic must compare actual costs per tier, not apply the CPU lane uniformly.
2. **VRAM allocation tradeoff knob — measured**: raising expert-cache slots 1,581→1,681 with freed VRAM gave *nothing*; reinvesting the same VRAM into bigger prefill super-chunks (`S=12,288`) cut 245K PCIe expert streaming 307→195 GB. At high cache coverage, marginal VRAM is worth more as **prefill batching width** than as cache capacity. Our allocation harness must treat this as a measured tradeoff, not a fixed split.
3. **0-bit oracle discipline at its best**: every patch gated on bit-exact equality across the full config matrix (36/36 attention geometries, 75,785 rows × 7 widths, 8,800 checks), occupancy asserted at init (`cudaOccupancyMaxActiveBlocksPerMultiprocessor` ≥3) with **refuse-and-fallback** — a kernel variant that can't verify its preconditions silently never runs. Adopt this gate shape for our kernel work wholesale.
4. **Indexed draft head** (for the future speculation implementation): the DFlash2 draft output head is a 75,785-row subset of the 248K vocab — instead of gathering rows into a separate 121.4 MiB weight copy, keep a 303 KiB `int32` index into the *existing* head weights (zero-copy) plus compact fp32 logits for top-k and global-id mapping. Same arithmetic, −120 MiB. Also a live data point that DFlash-style drafting ships in production here — tension with lmdeploy's rollback verdict noted; the difference is implementation maturity, not concept.
5. **Windows `NORMAL_PRIORITY_CLASS` fix — operational detail, banked**: their launcher enforces normal process priority because the default inherited `BelowNormal` cost **−28% CPU throughput** on this workload. One line in our launcher/checklist; the kind of thing that otherwise gets debugged for a week.
6. **Layer-local dequant arena** (64 MiB bump buffer covering all 110 dense projections per layer, cursor reset per layer, zero decode cost): the memory-pooling discipline echo of mlc-02 — scratch memory is arena'd per-layer, not allocated per-projection. Pattern already adopted; this is a third data point.

## Banked value

Moderate: no architecture changes, but two quantitative regime corrections (CPU-lane scope, VRAM tradeoff direction) that will matter during implementation, one operational Windows fix, and the strongest example yet of verification-gate hygiene. Total scan cost 30 minutes — proportionate.
