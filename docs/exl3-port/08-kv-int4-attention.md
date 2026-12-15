# 08 — int4 KV attention with Hadamard rotation (DEFERRED — reference only)

**Value: LOW now, HIGH for long-context future | Effort: HIGH | Deferred**

tensorhive's KV for Mixtral at 8k context ≈ 224MB — not a bottleneck. This doc exists so
the design is captured when long context (100k+) becomes a goal. Do not implement now.

## Sources

- echowarp `csrc/va4/va4c_kernel.cu`, `csrc/va/va_kernel.cu` — production int4/int8 KV
  attention on sm_120, measured: **1.82-1.88× capacity, +14-16% decode at 128k-190k context**;
  stock vLLM int4 attention 30-60× slower than theirs
- cosmicnag `cache/qsa_offload.py` — zero-copy host KV viable ONLY for sparse/top-k reads
  (0.75 vs 27.75 KiB/token PCIe traffic)

## The format (echowarp, portable)

Per token-head record, 264 bytes:
```
[K 128B nibbles | K scale f32 | V 128B | V scale f32]
```
Zero-point packed into the scale's low 4 mantissa bits. Per-token-head granularity
(not per-tensor) is what makes int4 accurate enough.

## Key techniques

1. **Hadamard-rotated int8 Q·K on tensor cores**: q pre-rotated by unnormalized H(Dq)/256
   then quantized int8; K nibbles dequantized in-register (byte_perm + fp16 subtract trick,
   exact); `m16n8k32` s8 MMA. fp16 QK measured ~107 TFLOPS = 5090 fp16 mma ceiling — int8
   doubles that.
2. **K smoothing**: subtract per-channel key means (calibrated on real traffic) before
   quantizing: int4 KL 0.0051→0.0044. Cheap table, big accuracy.
3. **Fused KV write** (KVW4): RHT + quantize + pack in one kernel.
4. **Lazy softmax rescale + FlashDecoding split** sized to SM count (42 segments = one wave
   on 170 SMs).
5. int4 ≈ int8 ≈ bf16 within error bars on their quality harness — the quantization is
   not the accuracy problem; bad kernels are.

## When to implement

Trigger condition: context length target > 32k OR multi-session KV residency. At 100k
context Mixtral KV ≈ 2.8GB fp16 — fits, but with Growth toward multiple sessions or
Flash-Next-scale models this becomes mandatory. The rotation/quantization math overlaps
heavily with TurboQuant KV (strata-port research, FORK_REPORT tier-A) — pick one design
when implementing; echowarp's is the more measured one on our exact GPU class.

## PCIe zero-copy KV — niche note (cosmicnag)

Host-resident KV read zero-copy works only when attention reads are sparse/top-k bounded
(constant PCIe traffic). Dense full-KV reads over PCIe at 48GB/s would cost
2.8GB/48GB/s ≈ 58ms/token at 100k — unacceptable. If long context + host KV: must pair
with sparse attention or page-in/out ring (masterlego's KV streaming, see doc 03 —
measured 19-21GB/s effective, sliding window decode cost = streamed_bytes/20GB/s per step).
