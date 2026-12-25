//! Capability registry (C02, first slice): operation x dtype x layout x
//! shape x backend, with per-combination status. The registry exists so that
//! dispatch decisions are data-driven and auditable instead of scattered
//! predicates: an unsupported combination is reported by name — never
//! silently substituted with "similar" semantics — and the first missing
//! operation of a model's operator plan is derivable before the first token.
//!
//! Statuses per the spec:
//! - `Unsupported`   — no implementation exists; must be reported, not faked
//! - `CpuReference`  — correct reference implementation, no speed claim
//! - `Accelerated`   — fast path exists (simd/dp4a/tensor-core/third-party)
//! - `DeviceVerified`— accelerated AND validated on a real device class
//!
//! Third-party backends (cuBLAS) are marked explicitly: their throughput is
//! never credited to the native engine, per the C02 spec.

/// Weight/activation dtype axis. K-quants are weight types; Q8K is the
/// activation quantization the dp4a kernels pair with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    /// Activation quantization (K-quant style blocks) feeding dot kernels;
    /// also the q8_K weight layout the float gemv family covers.
    Q8K,
    /// Signed int8 with scales — the tensor-core replica format.
    I8Rep,
    /// Ternary 1.58-bit weights (bitnet/loyal tier).
    TQ1_0,
    /// Brain-float16 — dflash draft projections and bf16-native quants.
    BF16,
}

/// Shape class axis: kernel support genuinely differs by width (decode GEMV
/// vs narrow tiled batch vs wide cuBLAS-regime GEMM) and by attention shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Shape {
    /// width-1 decode/verify-single
    Decode1,
    /// narrow batch (2..~16 rows): multi-row dot kernels
    NarrowBatch,
    /// wide batch (prefill chunks): tensor-core/cuBLAS regime
    WideBatch,
    /// shape-insensitive (elementwise, copies, small fixed work)
    Any,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    CpuScalar,
    /// SSE/AVX2 vectorized rows on the host.
    CpuSimd,
    /// AVX-VNNI dpbusd host kernels.
    CpuVnni,
    /// Hand-written dp4a PTX kernels (native engine).
    CudaDp4a,
    /// Hand-written CUDA kernels that are not integer tensor-core work
    /// (attention, norms, rope, kv, elementwise).
    CudaCustom,
    /// Integer tensor-core GEMM over q8 replicas (native kernel).
    CudaMmq,
    /// cuBLAS/cuBLASLt — third party, explicitly not native credit.
    CudaCublas,
    OpenCl,
    OpenVino,
}

/// Operation axis, kernel-duty granularity. Semantic variants (rope kind,
/// activation kind, bias presence) are model-level semantics covered by the
/// C07 compat scan; the registry records the mechanical operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    /// y = W·x matrix-vector product (the decode-critical operation).
    Matvec,
    /// Y = W·X multi-row product (prefill/verify).
    Matmul,
    RmsNorm,
    Rope,
    KvStore,
    KvGather,
    /// Full attention step for already-stored KV.
    Attention,
    /// Activation quantization f32 -> q8/q8k.
    QuantizeAct,
    /// Weight replica conversion (dequant to f16 or requant to int8).
    WeightReplica,
    /// Gated activation multiply (silu/gelu variants).
    ActMul,
    /// Elementwise add/axpy/bias.
    Elementwise,
    EmbedLookup,
    Sample,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Unsupported,
    CpuReference,
    Accelerated,
    DeviceVerified,
}

impl Status {
    pub fn rank(self) -> u8 {
        match self {
            Status::Unsupported => 0,
            Status::CpuReference => 1,
            Status::Accelerated => 2,
            Status::DeviceVerified => 3,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CapEntry {
    pub op: Op,
    pub dtype: DType,
    pub shape: Shape,
    pub backend: Backend,
    pub status: Status,
    /// Kernel symbol or implementation path; empty for unsupported rows.
    pub kernel: &'static str,
    /// Third-party implementation: speed must not be credited to the
    /// native engine, per the C02 spec.
    pub third_party: bool,
    pub note: &'static str,
}

const fn e(
    op: Op,
    dtype: DType,
    shape: Shape,
    backend: Backend,
    status: Status,
    kernel: &'static str,
    third_party: bool,
    note: &'static str,
) -> CapEntry {
    CapEntry { op, dtype, shape, backend, status, kernel, third_party, note }
}

use Backend::*;
use DType::*;
use Op::*;
use Shape::*;
use Status::*;

/// The registry table. Every kernel loaded by name in cuda.rs must appear
/// here — the `cuda_kernel_inventory_audited` test enforces that statically.
static ENTRIES: &[CapEntry] = &[
    // ---- decode-width matvec: dp4a warp-per-row kernels (native) ----
    e(Matvec, Q2K, Decode1, CudaDp4a, DeviceVerified, "gemv_q2_k_q8v2", false, "warp-per-row dp4a vs q8 activations; measured 470 GB/s class"),
    e(Matvec, Q3K, Decode1, CudaDp4a, DeviceVerified, "gemv_q3_k_q8v2", false, "hmask is 32 bytes; 16-bit assembly loads for row stride"),
    e(Matvec, Q4K, Decode1, CudaDp4a, DeviceVerified, "gemv_q4_k_q8v2", false, ""),
    e(Matvec, Q5K, Decode1, CudaDp4a, DeviceVerified, "gemv_q5_k_q8v2", false, ""),
    e(Matvec, Q6K, Decode1, CudaDp4a, DeviceVerified, "gemv_q6_k_q8v2", false, ""),
    e(Matvec, Q8_0, Decode1, CudaDp4a, DeviceVerified, "gemv_q8_0_q8", false, ""),
    e(Matvec, F16, Decode1, CudaCustom, CpuReference, "gemv_f16", false, "float-input split-K fallback; no dp4a kernel for f16 weights"),
    e(Matvec, F32, Decode1, CudaCustom, CpuReference, "gemv_f32", false, "float-input split-K fallback"),
    e(Matvec, Q4_0, Decode1, CudaCustom, CpuReference, "gemv_q4_0", false, "float-input split-K; no dp4a kernel exists for legacy quants"),
    e(Matvec, Q4_1, Decode1, CudaCustom, CpuReference, "gemv_q4_1", false, ""),
    e(Matvec, Q5_0, Decode1, CudaCustom, CpuReference, "gemv_q5_0", false, ""),
    e(Matvec, Q5_1, Decode1, CudaCustom, CpuReference, "gemv_q5_1", false, ""),
    e(Matvec, Q8K, Decode1, CudaCustom, CpuReference, "gemv_q8_k", false, ""),
    e(Matvec, Q2K, Decode1, CudaCustom, CpuReference, "gemv_q2_k", false, "float-input fallback superseded by dp4a v2"),
    e(Matvec, Q3K, Decode1, CudaCustom, CpuReference, "gemv_q3_k", false, "float-input fallback superseded by dp4a v2"),
    e(Matvec, Q4K, Decode1, CudaCustom, CpuReference, "gemv_q4_k", false, "float-input fallback superseded by dp4a v2"),
    e(Matvec, Q5K, Decode1, CudaCustom, CpuReference, "gemv_q5_k", false, "float-input fallback superseded by dp4a v2"),
    e(Matvec, Q6K, Decode1, CudaCustom, CpuReference, "gemv_q6_k", false, "float-input fallback superseded by dp4a v2"),
    e(Matvec, Q8_0, Decode1, CudaCustom, CpuReference, "gemv_q8_0", false, "float-input fallback for q8_0"),
    e(Matvec, Q8_0, Decode1, CudaCustom, DeviceVerified, "gemv_q8_0_v2", false, "warp-per-row float-input; v2bench-validated 1036-1286 GB/s on chain shapes, 2x splitk"),
    // legacy v1 gemv row kernels (kept loadable, superseded by v2)
    e(Matvec, Q4K, Decode1, CudaDp4a, Accelerated, "gemv_q4_k_q8", false, "v1 superseded by v2; retained for fallback"),
    e(Matvec, Q6K, Decode1, CudaDp4a, Accelerated, "gemv_q6_k_q8", false, "v1 superseded by v2; retained for fallback"),
    // ---- narrow-batch matvec: multi-row batch kernels ----
    // ---- multi-expert decode gemv: one launch per dtype-group covers all
    // selected experts (qwen4exp chained MoE path); numerics validated
    // bit-exact against the sequential per-expert chain on-device ----
    e(Matvec, Q4K, Decode1, CudaDp4a, DeviceVerified, "gemv_multi_q4k", false, "multi-expert grouped launch; per-expert q8 activation strides via table"),
    e(Matvec, Q4K, Decode1, CudaDp4a, DeviceVerified, "gemv_multi_q4k_tab", false, "table-driven variant: per-expert weight pointers passed via device array"),
    e(Matvec, TQ1_0, Decode1, CudaDp4a, Accelerated, "gemv_tq1_0_splitk", false, "ternary 1-bit splitk gemv; loyal/deepseek tier"),
    e(Matvec, TQ1_0, Decode1, CudaDp4a, DeviceVerified, "gemv_tq1_0_splitk_rb2", false, "rb2 variant, default in dispatcher"),
    e(Matvec, Q8_0, Decode1, CudaDp4a, DeviceVerified, "gemv_q8_0_xf32_multi_w", false, "multi-row q8 weights vs f32 activations, warp-per-row"),
    e(Matvec, Q8_0, Decode1, CudaDp4a, DeviceVerified, "gemv_q8_0_xf32_multi8_w", false, "8-row grouped variant of xf32 multi"),
    e(Matvec, BF16, Decode1, CudaCustom, DeviceVerified, "df_gemv_bf16", false, "bf16 weights gemv for dflash draft projections"),
    e(Matvec, BF16, Decode1, CudaCustom, DeviceVerified, "gemv_bf16", false, "bf16 weights gemv, generic engine path"),
    e(Rope, F32, Decode1, CudaCustom, DeviceVerified, "rope_partial_q35", false, "partial rotary for qwen35 head layout"),
    e(Matvec, Q4K, Decode1, CudaDp4a, DeviceVerified, "gemv_multi_q4k_w", false, "windowed multi-row expert gemv; weight row read once per window"),
    e(Matvec, Q6K, Decode1, CudaDp4a, DeviceVerified, "gemv_multi_q6k_w", false, "windowed multi-row q6k gemv (expert down); lane math mirrors gemv_multi_q6k"),
    e(Matvec, Q8_0, Decode1, CudaDp4a, DeviceVerified, "gemv_multi_q8_0_w", false, "windowed multi-row q8_0 gemv"),
    e(Matvec, Q4K, NarrowBatch, CudaDp4a, Accelerated, "gemv_multi_q4k_rb2", false, "two-row batch variant"),
    e(Matvec, Q5K, NarrowBatch, CudaDp4a, Accelerated, "gemv_multi_q5k_rb2", false, "two-row batch variant"),
    e(Matvec, Q6K, NarrowBatch, CudaDp4a, Accelerated, "gemv_multi_q6k_rb2", false, "two-row batch variant"),
    e(Matvec, Q8_0, NarrowBatch, CudaDp4a, Accelerated, "gemv_q8_0_v2_rb2", false, "two-row batch variant"),
    e(Matvec, Q8_0, Decode1, CudaDp4a, Accelerated, "gemv_q8_0_q8_combine", false, "split partial combine for q8 gemv"),
    e(Matvec, Q8_0, Decode1, CudaDp4a, Accelerated, "gemv_q8_0_q8_combine_win", false, "windowed split partial combine"),
    e(Elementwise, F32, Any, CudaCustom, DeviceVerified, "sigmoid_mul_batch", false, "batched attention output gate"),
    e(Matvec, Q5K, Decode1, CudaDp4a, DeviceVerified, "gemv_multi_q5k", false, "multi-expert grouped launch"),
    e(Matvec, Q6K, Decode1, CudaDp4a, DeviceVerified, "gemv_multi_q6k", false, "multi-expert grouped launch; 4-group nibble assembly identical to v2 single"),
    e(Matvec, Q8_0, Decode1, CudaDp4a, DeviceVerified, "gemv_multi_q8_0", false, "multi-expert grouped launch; shared-expert path"),
    e(Matmul, Q2K, NarrowBatch, CudaDp4a, DeviceVerified, "gemv_q2_k_batchv3", false, "token-grouped batch rows"),
    e(Matmul, Q3K, NarrowBatch, CudaDp4a, DeviceVerified, "gemv_q3_k_batchv3", false, ""),
    e(Matmul, Q4K, NarrowBatch, CudaDp4a, DeviceVerified, "gemv_q4_k_batchv3", false, ""),
    e(Matmul, Q5K, NarrowBatch, CudaDp4a, DeviceVerified, "gemv_q5_k_batchv3", false, ""),
    e(Matmul, Q6K, NarrowBatch, CudaDp4a, DeviceVerified, "gemv_q6_k_batchv3", false, ""),
    e(Matmul, Q8_0, NarrowBatch, CudaDp4a, Accelerated, "gemv_q8_0_batch", false, ""),
    e(Matmul, Q4K, NarrowBatch, CudaDp4a, Accelerated, "gemv_q4_k_batch", false, "v1 batch, superseded"),
    e(Matmul, Q6K, NarrowBatch, CudaDp4a, Accelerated, "gemv_q6_k_batch", false, "v1 batch, superseded"),
    e(Matmul, Q4K, NarrowBatch, CudaDp4a, Accelerated, "gemv_q4_k_batchv2", false, "v2 batch, superseded by v3"),
    e(Matmul, Q6K, NarrowBatch, CudaDp4a, Accelerated, "gemv_q6_k_batchv2", false, "v2 batch, superseded by v3"),
    // ---- wide-batch matmul: tensor-core replicas and cuBLAS ----
    e(Matmul, I8Rep, WideBatch, CudaMmq, DeviceVerified, "gemm_q8_batch", false, "int8 tensor core over q8 replicas; all-or-nothing replica gate"),
    e(Matmul, F16, WideBatch, CudaCublas, DeviceVerified, "cublas_gemm_f16", true, "THIRD PARTY: cuBLAS f16 over f16 replicas; not native-engine credit"),
    e(Matmul, F32, WideBatch, CudaCublas, Accelerated, "cublas_sgemm", true, "THIRD PARTY: cuBLAS f32 fallback"),
    // quantized wide shapes are composites: replica conversion + mmq/cublas
    e(Matmul, Q4K, WideBatch, CudaMmq, Accelerated, "gemm_q8_batch", false, "composite: weight replica conversion (dequant to q8) then int8 GEMM"),
    e(Matmul, Q2K, WideBatch, CudaMmq, Accelerated, "gemm_q8_batch", false, "composite via q8 replica"),
    e(Matmul, Q3K, WideBatch, CudaMmq, Accelerated, "gemm_q8_batch", false, "composite via q8 replica"),
    e(Matmul, Q5K, WideBatch, CudaMmq, Accelerated, "gemm_q8_batch", false, "composite via q8 replica"),
    e(Matmul, Q6K, WideBatch, CudaMmq, Accelerated, "gemm_q8_batch", false, "composite via q8 replica"),
    // ---- weight replica conversion kernels ----
    e(WeightReplica, Q4K, Any, CudaCustom, DeviceVerified, "dequant_q4_k_to_q8", false, ""),
    e(WeightReplica, Q6K, Any, CudaCustom, DeviceVerified, "dequant_q6_k_to_q8", false, ""),
    e(WeightReplica, Q8_0, Any, CudaCustom, DeviceVerified, "dequant_q8_0_to_q8", false, ""),
    e(WeightReplica, Q4K, Any, CudaCustom, Accelerated, "dequant_q4_k_f16", false, "f16 replica conversion for cuBLAS path"),
    e(WeightReplica, Q6K, Any, CudaCustom, Accelerated, "dequant_q6_k_f16", false, ""),
    e(WeightReplica, Q8_0, Any, CudaCustom, Accelerated, "dequant_q8_0_f16", false, ""),
    e(WeightReplica, F32, Any, CudaCustom, Accelerated, "f32_to_f16", false, ""),
    e(WeightReplica, Q2K, Any, CudaCustom, Unsupported, "", false, "no direct q2k->q8 kernel: conversion composed from generic dequant"),
    e(WeightReplica, Q3K, Any, CudaCustom, Unsupported, "", false, "same composite gap as q2k"),
    e(WeightReplica, Q5K, Any, CudaCustom, Unsupported, "", false, "same composite gap as q2k"),
    // ---- activation quantization ----
    e(QuantizeAct, Q8K, Decode1, CudaCustom, DeviceVerified, "quantize_q8", false, ""),
    e(QuantizeAct, Q8K, NarrowBatch, CudaCustom, DeviceVerified, "quantize_q8_batch", false, ""),
    // ---- normalization / rope / elementwise ----
    e(RmsNorm, F32, Decode1, CudaCustom, DeviceVerified, "rmsnorm", false, ""),
    e(RmsNorm, F32, NarrowBatch, CudaCustom, DeviceVerified, "rmsnorm_batch", false, ""),
    e(RmsNorm, F32, Decode1, CudaCustom, Accelerated, "rmsnorm_add", false, "fused residual-add variant"),
    e(RmsNorm, F32, Decode1, CudaCustom, Accelerated, "rmsnorm_heads", false, "per-head qk-norm variant"),
    e(Rope, F32, Decode1, CudaCustom, DeviceVerified, "rope", false, ""),
    e(Rope, F32, NarrowBatch, CudaCustom, DeviceVerified, "rope_batch", false, ""),
    e(Rope, F32, NarrowBatch, CudaCustom, Accelerated, "rope_batch_pos", false, "per-row position variant"),
    e(ActMul, F32, Decode1, CudaCustom, DeviceVerified, "silu_mul", false, ""),
    e(ActMul, F32, NarrowBatch, CudaCustom, DeviceVerified, "silu_mul_batch", false, ""),
    e(ActMul, F32, Decode1, CudaCustom, Accelerated, "gelu_mul", false, ""),
    e(ActMul, F32, NarrowBatch, CudaCustom, Accelerated, "gelu_mul_batch", false, ""),
    e(Elementwise, F32, Any, CudaCustom, Accelerated, "axpy_inplace", false, ""),
    e(Elementwise, F32, Any, CudaCustom, Accelerated, "add_inplace", false, ""),
    e(Elementwise, F32, Any, CudaCustom, Accelerated, "add_batch_inplace", false, ""),
    e(Elementwise, F32, Any, CudaCustom, Accelerated, "add_bias_batch", false, ""),
    e(Elementwise, F32, Any, CudaCustom, Accelerated, "scatter_axpy_f32", false, "expert-merge scatter accumulate"),
    e(Elementwise, F32, Any, CudaCustom, Accelerated, "fill_zero", false, ""),
    // ---- kv cache movement ----
    e(KvStore, F32, Decode1, CudaCustom, DeviceVerified, "kv_store", false, ""),
    e(KvStore, F32, NarrowBatch, CudaCustom, DeviceVerified, "kv_store_batch", false, ""),
    e(KvStore, F32, NarrowBatch, CudaCustom, DeviceVerified, "kv_store_paged_batch", false, ""),
    e(KvStore, Q8K, Decode1, CudaCustom, DeviceVerified, "kv_store_int8", false, "int8 kv mode"),
    e(KvStore, Q8K, NarrowBatch, CudaCustom, DeviceVerified, "kv_store_paged_int8_batch", false, ""),
    e(KvGather, F32, Any, CudaCustom, DeviceVerified, "kv_gather_paged", false, "B07: windowed base offset; compact scratch"),
    e(KvGather, Q8K, Any, CudaCustom, DeviceVerified, "kv_gather_int8", false, "int8 dequant gather, windowed"),
    // ---- attention ----
    e(Attention, F32, Decode1, CudaCustom, DeviceVerified, "attn", false, ""),
    e(Attention, F32, Decode1, CudaCustom, DeviceVerified, "qsa_attn_dense", false, "qwen4exp dense-regime causal attention with sigmoid output gate; exact while pos+1<=idx_top_k"),
    e(Rope, F32, Decode1, CudaCustom, DeviceVerified, "qsa_prep", false, "composite: per-head rmsnorm+partial-neox rope+kv append+gate split for qsa decode"),
    e(Elementwise, F32, Decode1, CudaCustom, DeviceVerified, "gdn_conv", false, "qwen4exp causal conv1d step + gate split for gated deltanet decode"),
    e(Elementwise, F32, Decode1, CudaCustom, DeviceVerified, "gdn_rec", false, "qwen4exp gated deltanet recurrence step, block-per-head"),
    e(Elementwise, F32, Decode1, CudaCustom, DeviceVerified, "gdn_rec2", false, "fused-pass float4 recurrence; rec2bench 57.8->9.0us in-graph, maxrel 5e-4 reassociation only"),
    e(Attention, Q8K, Decode1, CudaCustom, DeviceVerified, "attn_int8", false, ""),
    e(Attention, F32, NarrowBatch, CudaCustom, DeviceVerified, "attn_paged_batch", false, ""),
    e(Attention, F32, NarrowBatch, CudaCustom, DeviceVerified, "attn_paged_sk", false, "split-K flash-decode partials; exact vs attn_paged_batch in cuda tests"),
    e(Attention, F32, NarrowBatch, CudaCustom, DeviceVerified, "attn_paged_sk_comb", false, "split-K combine stage with flash rescaling"),
    e(Attention, Q8K, NarrowBatch, CudaCustom, DeviceVerified, "attn_paged_int8_batch", false, ""),
    e(Attention, F32, WideBatch, CudaCustom, DeviceVerified, "attn_batch", false, "B07: windowed rebasing inside"),
    e(Attention, F16, WideBatch, CudaCustom, Accelerated, "attn_flash", false, "HARD CONSTRAINT: head_dim==128 only — gemma hd256 never uses it"),
    e(Attention, F16, WideBatch, CudaCustom, Accelerated, "attn_softmax_f16", false, "softmax stage of the cublas attention path"),
    e(Attention, F16, WideBatch, CudaCublas, DeviceVerified, "cublas_attention", true, "THIRD PARTY: f16 KV conversion + two batched GEMMs; default wide path"),
    // ---- host paths ----
    e(Matvec, Q2K, Decode1, CpuVnni, DeviceVerified, "dot_q2k_q8k", false, "58.5 GMAC/s/core measured; rows4/x4 variants exist"),
    e(Matvec, Q3K, Decode1, CpuVnni, DeviceVerified, "dot_q3k_q8k", false, ""),
    e(Matvec, Q2K, NarrowBatch, CpuVnni, DeviceVerified, "dot_q2k_q8k_multi", false, "multi-row shared weight decode"),
    e(Matvec, Q3K, NarrowBatch, CpuVnni, DeviceVerified, "dot_q3k_q8k_multi", false, ""),
    e(Matvec, Q4K, Decode1, CpuVnni, Unsupported, "", false, "no vnni q4k dot: host falls to scalar/simd reference"),
    e(Matvec, Q4K, Decode1, CpuSimd, CpuReference, "dot_buf", false, "generic dequant-dot reference"),
    e(Matvec, Q5K, Decode1, CpuSimd, CpuReference, "dot_buf", false, ""),
    e(Matvec, Q6K, Decode1, CpuSimd, CpuReference, "dot_buf", false, ""),
    e(Matvec, Q8_0, Decode1, CpuSimd, CpuReference, "dot_q8", false, ""),
    e(Matvec, Q4_0, Decode1, CpuSimd, CpuReference, "dot_buf", false, "generic dequant-dot covers every ggml type"),
    e(Matvec, Q4_1, Decode1, CpuSimd, CpuReference, "dot_buf", false, ""),
    e(Matvec, Q5_0, Decode1, CpuSimd, CpuReference, "dot_buf", false, ""),
    e(Matvec, Q5_1, Decode1, CpuSimd, CpuReference, "dot_buf", false, ""),
    e(Matvec, Q2K, Decode1, CpuSimd, CpuReference, "dot_buf", false, "vnni path preferred when present"),
    e(Matvec, Q3K, Decode1, CpuSimd, CpuReference, "dot_buf", false, ""),
    e(Matvec, Q8K, Decode1, CpuSimd, CpuReference, "dot_buf", false, ""),
    e(Matvec, F32, Decode1, CpuSimd, CpuReference, "dot_buf", false, ""),
    e(Matvec, F16, Decode1, CpuSimd, CpuReference, "dot_buf", false, ""),
    // embedding/sampling are host duties in every configuration today
    e(EmbedLookup, F32, Any, CpuScalar, CpuReference, "embedding_row_copy", false, ""),
    e(Sample, F32, Any, CpuScalar, CpuReference, "sampler", false, "greedy/top-p/temp host sampling"),
];

pub fn entries() -> &'static [CapEntry] {
    ENTRIES
}

/// Best available status for a combination. `Shape::Any` entries match any
/// shape class as a fallback when no shape-specific row exists.
pub fn status(op: Op, dtype: DType, shape: Shape, backend: Backend) -> Status {
    let mut best = Status::Unsupported;
    for x in ENTRIES {
        if x.op == op
            && x.dtype == dtype
            && x.backend == backend
            && (x.shape == shape || x.shape == Shape::Any)
        {
            if x.status.rank() > best.rank() {
                best = x.status;
            }
        }
    }
    best
}

/// All entries for a combination, best first — the dispatch menu.
pub fn menu(op: Op, dtype: DType, shape: Shape) -> Vec<&'static CapEntry> {
    let mut v: Vec<&CapEntry> = ENTRIES
        .iter()
        .filter(|x| x.op == op && x.dtype == dtype && (x.shape == shape || x.shape == Shape::Any))
        .collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.status.rank()));
    v
}

/// The first operation of an operator plan that has no accelerated path on
/// the requested backend — the "report the first missing operation"
/// requirement of C02. Returns the (op, dtype, shape) triple and its status.
pub fn first_missing(
    plan: &[(Op, DType, Shape)],
    backend: Backend,
) -> Option<(Op, DType, Shape, Status)> {
    for &(op, dtype, shape) in plan {
        let st = status(op, dtype, shape, backend);
        if st.rank() < Status::Accelerated.rank() {
            return Some((op, dtype, shape, st));
        }
    }
    None
}

/// Best status across a family of backends — the engine's real dispatch
/// surface is a set (dp4a kernels + custom cuda + mmq + cuBLAS coexist).
pub fn status_any(op: Op, dtype: DType, shape: Shape, backends: &[Backend]) -> Status {
    let mut best = Status::Unsupported;
    for &b in backends {
        let st = status(op, dtype, shape, b);
        if st.rank() > best.rank() {
            best = st;
        }
    }
    best
}

/// first_missing over a backend family.
pub fn first_missing_any(
    plan: &[(Op, DType, Shape)],
    backends: &[Backend],
) -> Option<(Op, DType, Shape, Status)> {
    for &(op, dtype, shape) in plan {
        let st = status_any(op, dtype, shape, backends);
        if st.rank() < Status::Accelerated.rank() {
            return Some((op, dtype, shape, st));
        }
    }
    None
}

/// Compact text rendering of the accelerated-or-better surface — the data
/// behind the future per-model operator plan printout.
pub fn render_table() -> String {
    let mut out = String::new();
    for x in ENTRIES {
        if x.status.rank() >= Status::CpuReference.rank() && !x.kernel.is_empty() {
            out.push_str(&format!(
                "{:?}/{:?}/{:?} on {:?}: {:?} {}{}\n",
                x.op,
                x.dtype,
                x.shape,
                x.backend,
                x.status,
                x.kernel,
                if x.third_party { " [third-party]" } else { "" },
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_entry_consistent() {
        for x in ENTRIES {
            if x.status == Status::Unsupported {
                assert!(x.kernel.is_empty(), "unsupported row must not name a kernel: {:?}", x.op);
            } else {
                assert!(!x.kernel.is_empty(), "supported row must name its kernel: {:?}/{:?}", x.op, x.dtype);
            }
            if x.third_party {
                assert!(
                    matches!(x.backend, Backend::CudaCublas | Backend::OpenVino),
                    "third-party marking only on third-party backends"
                );
            }
        }
    }

    #[test]
    fn cuda_kernel_inventory_audited() {
        // Static completeness audit: every kernel loaded by name in cuda.rs
        // must appear in the registry. Reads the source file — deliberately,
        // so adding a kernel without registering it fails the build tests.
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/cuda.rs"))
            .expect("cuda.rs readable");
        let mut missing: Vec<String> = Vec::new();
        let bytes = src.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                if let Some(rel) = src[i + 1..].find('"') {
                    let name = &src[i + 1..i + 1 + rel];
                    let kernelish = name.len() > 3
                        && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                        && (name.starts_with("gemv_")
                            || name.starts_with("gemm_")
                            || name.starts_with("attn")
                            || name.starts_with("rmsnorm")
                            || name.starts_with("rope")
                            || name.starts_with("kv_")
                            || name.starts_with("dequant_")
                            || name.starts_with("quantize_")
                            || name.ends_with("_batch")
                            || matches!(
                                name,
                                "silu_mul" | "gelu_mul" | "axpy_inplace" | "add_inplace"
                                    | "fill_zero" | "scatter_axpy_f32" | "f32_to_f16"
                            ));
                    if kernelish && !ENTRIES.iter().any(|x| x.kernel == name) {
                        let s = name.to_string();
                        if !missing.contains(&s) {
                            missing.push(s);
                        }
                    }
                    i += rel + 1;
                }
            }
            i += 1;
        }
        assert!(missing.is_empty(), "cuda kernels missing from registry: {missing:?}");
    }

    #[test]
    fn first_missing_reports_by_name() {
        // a hypothetical model needing q4k wide matmul on the vnni host
        // backend must report the gap by name, not silently substitute
        let plan = [
            (Op::Matvec, DType::Q4K, Shape::Decode1),
            (Op::Matmul, DType::Q4K, Shape::WideBatch),
        ];
        let miss = first_missing(&plan, Backend::CpuVnni);
        assert!(miss.is_some(), "q4k wide on cpu vnni must be reported missing");
        let (op, _, _, st) = miss.unwrap();
        assert_eq!(op, Op::Matvec, "the FIRST missing op is reported, in plan order");
        assert!(st.rank() < Status::Accelerated.rank());
    }

    #[test]
    fn dense_decode_plan_full_on_cuda() {
        // the standard dense decode plan must be fully accelerated on cuda:
        // matvec q4k/q6k/q2k — the project's mainline
        for dt in [DType::Q2K, DType::Q4K, DType::Q6K] {
            let st = status(Op::Matvec, dt, Shape::Decode1, Backend::CudaDp4a);
            assert_eq!(st, Status::DeviceVerified, "{dt:?} decode matvec");
        }
    }

    #[test]
    fn third_party_not_credited() {
        // cuBLAS rows must carry the explicit third-party mark so reporting
        // never attributes their speed to the native engine
        let cublas: Vec<_> = ENTRIES.iter().filter(|x| x.backend == Backend::CudaCublas).collect();
        assert!(!cublas.is_empty());
        assert!(cublas.iter().all(|x| x.third_party));
    }
}
