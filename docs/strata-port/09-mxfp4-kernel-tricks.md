# 09 — MXFP4/VNNI kernel techniques (prefill-side, lower priority)

## Source

- mxfp4rdna: E2M1→E4M3 permute LUT (2-cycle v_perm), E2M1→int8×2 LUT for
  dpbusd paths; AVX-VNNI MXFP4 dot template `dot_mxfp4_q8_0_x4`
  (dot_avx512.cpp:613-668): 16-entry LUT value+12, dpbusd against Q8
  activations, bias 12·sum(q8) subtracted, E8M0 block scale
- upstream `ink_moe_fp4_sm120.cu` — native `mma.mxf4nvf4.block_scale` sm_120
  implementation (RTX 5090 supports this!)
- quantfork dead-end warning: AVX-512 multi-token kernels +2.5% isolated
  but ~0 end-to-end — CPU pool DRAM-bound. Mirror-check applies to us.

## Relevance assessment for tensorhive

Our prefill is 8.2 tok/s and machine-calibrated ceiling analysis showed
production ~450-520 GMAC/s vs 1162 pure-ALU — bottleneck is memory/driver,
not instructions. MXFP4 conversion of Mixtral Q2_K is a requantization
project (offline), and DRAM bandwidth does not improve. Hence: LOW priority
for decode/prefill of the current model. BUT:

1. The E2M1→int8 LUT trick generalizes: any low-bit weight format can be
   expanded to int8 pairs in-register for dpbusd — relevant if we ever
   support MXFP4-native GGUFs (upstream models are moving there).
2. sm_120 mxf4nvf4 MMA: the GPU prefill path could use it if we requantize
   — orthogonal large project, not now.
3. The quantfork warning validates our decision to stop kernel micro-opt
   at current production levels.

## What to actually do now (cheap subset)

- port nothing; record the LUT patterns here for the day MXFP4 GGUFs matter:

```
E2M1 values {0,.5,1,1.5,2,3,4,6} ×2 ∈ {-12..+12} fit signed int8
→ 256-byte LUT maps byte → two int8 → dpbusd with Q8 activations
bias correction: subtract 12·sum(q8) per block
E8M0 scale applied as float multiply at block epilogue
```

- keep upstream `ink_moe_fp4_sm120.cu` as the reference when GPU-side MXFP4
  becomes relevant: SF4 stores sequential nibbles (lo=even, hi=odd),
  contiguous ue4m3 scales per 16 weights — zero bit-reordering; activation
  FP4 slot 48 B per 64 values; kNT=256/kTR=64/kWR=128 CTA tiling;
  cp.async.bulk.prefetch.L2 for 256 B/row; ldmatrix + 48 B padded smem stride.

## Effort

Zero now — documentation only. Revisit when MXFP4 models or requantization
enter the roadmap.
