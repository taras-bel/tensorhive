# 07 — Host-lane hygiene + CPU pre-combine + small measured wins

## 7a. Host-lane hygiene (strataq, measured on RTX 3000 series)

Source: qwertie/strataq `ENGINE_NOTES_RTX_3000.md:35-88` — micro-costs that
silently eat host time per layer:

- HPET clock source made each `steady_clock::now()` a 1.6 µs syscall, ~20
  calls/layer → switched to coarse clock/TSC: 6.5 ns. **Check in Rust:**
  `Instant::now()` on Windows uses QueryPerformanceCounter — usually fast
  (~20-30 ns) but verify under our decode loop; the per-token trace itself
  adds cost — measure instrumentation overhead.
- `cudaGetDevice` per request ~8 µs → cache once per lane/thread.
- two-batches-per-layer → one batch: pool busy 81-89% → 97%.
- tree lookups starting from known page: 2.4 → 1.5 µs/expert-use.

For tensorhive: audit the per-layer host path for repeated syscalls —
memory queries (we call free-memory checks in pressure_evict — cache to
once per token, not per layer), HashMap lookups in hot paths (consider
fixed-size indexed arrays: 56 layers × 8 experts = 448 entries total —
tiny; a flat array beats HashMap decisively).

**Effort**: hours. Expected 1-3% + fewer jitter spikes.

## 7b. CPU pre-combine of miss experts (inkling)

Source: kuraneko1/inkling — CPU pool computes miss experts AND pre-combines
their outputs into ONE T×N vector on host before a single H2D upload:
8× fewer PCIe bytes than uploading separately and merging on GPU.
Measured: prefill 1506 tok/s (3.3×), decode 27.3 (2.27×) on RTX 4070 12GB.

For tensorhive decode: currently CPU-expert outputs merge into the GPU
residual — check how many H2D copies happen per layer today. If per-expert:
combining into one buffer before upload is nearly free and cuts PCIe
transactions. Most valuable when combined with 04 (PCIe zero-copy) — the
CPU-computed experts and GPU-zero-copy experts need a single merge point.

**Effort**: half a day.

## 7c. Deferred expert swap (haswell, +7% on slow interconnect)

Source: star1872/haswell PR#764 — on slow PCIe the expert-swap copy at
window start blocks decode → apply the swap ONE WINDOW LATER.
For us: promotion of a RAM expert into VRAM must never block the critical
path — defer to end-of-token or idle gaps. Audit current admission path
for synchronous copies (the async upload worker exists — verify misses
never wait on promotion copies).

**Effort**: hours — mostly verification + small reordering.

## 7d. Adapt knobs tuning (haswell/turbo, measured)

`--adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97` → CPU misses −30%
(haswell). Our GPU admission hysteresis (seen_count ≥ 6, coldest+3) was
designed conservatively. Sweep hysteresis parameters on real workloads —
the uniform routing means frequency signals are weak, possibly favoring
faster admission than designed. Env-expose the knobs first, then sweep.

**Effort**: hours + measurement time.

## 7e. NUMA/memory-zone placement lesson (haswell/ac922)

26.3 vs 16.6 GB/s dual/single-channel DIMM zones measured — expert bytes
landing in slow zones cost 20-30% decode. Our machine: Arrow Lake laptop,
dual-channel DDR5 — verify channel interleaving is uniform (usually is on
laptops) — one-time check, likely no action. ac922 fill-on-local-node
pattern: allocate AND fill buffers on the same thread pool that reads them
— first-touch policy matters even on UMA-ish laptops.

**Effort**: verification only.

## Validation

Each item measured independently with paired A/B; the bundle expected at
+5-15% cumulative decode. All bitwise-safe except 7d (cache behavior only,
no numerics change).
