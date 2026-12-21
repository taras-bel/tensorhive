// mmq-slim.cu — slim instantiation of vendored llama.cpp MMQ q2_K kernels for
// tensorhive's driver-API PTX pipeline, plus the activation quantization kernel
// (f32 -> q8_1_mmq D2S6) needed by the MoE batch integration.
//
// Only what production needs (see docs/mmq-port-design.md):
//   - mul_mat_q<Q2_K, J, fallback=false, PREC_Q8, fusion=false, force_tiling=true>
//     for J in {8, 16, 32} — the plain tiling path (stream-k deferred).
//   - quantize_mmq_d2s6 — exact replica of llama.cpp quantize.cu logic for q2_K.
//
// Compiled by build.rs to mmq.ptx; loaded as a separate module in cuda.rs.

#include "mmq/mmq.cuh"

// Explicit instantiation of the static template kernels. force_tiling=true
// selects the non-stream-k launch inside the kernel body at compile time.

#define INSTANTIATE_MMQ_Q2K(J) \
    template __global__ void mul_mat_q<GGML_TYPE_Q2_K, J, false, GGML_PREC_Q8, false, true, MMQ_ITER_ORDER_IWZJ>( \
        const char * __restrict__, const char * __restrict__, const int * __restrict__, const int32_t * __restrict__, \
        const ggml_cuda_mm_id_tile_spec * __restrict__, void * __restrict__, float * __restrict__, \
        const float * __restrict__, const ggml_glu_op, const float, \
        const float * __restrict__, const float * __restrict__, \
        const uint3, const int, const int, const int, const int, const int, \
        const uint3, const uint3, const int, const int, const int, \
        const uint3, const uint3, const int, const int, const int, \
        const uint3, const uint3, const ggml_type);

INSTANTIATE_MMQ_Q2K(8)
INSTANTIATE_MMQ_Q2K(16)
INSTANTIATE_MMQ_Q2K(32)

// q3_K: the MoE down-projection dtype. Same Ampere config table entries
// (256, 1, 128, J), same GGML_PREC_Q8 activations — but the consumer reads
// the D4 scale layout, so it pairs with quantize_mmq_d4 below.

#define INSTANTIATE_MMQ_Q3K(J) \
    template __global__ void mul_mat_q<GGML_TYPE_Q3_K, J, false, GGML_PREC_Q8, false, true, MMQ_ITER_ORDER_IWZJ>( \
        const char * __restrict__, const char * __restrict__, const int * __restrict__, const int32_t * __restrict__, \
        const ggml_cuda_mm_id_tile_spec * __restrict__, void * __restrict__, float * __restrict__, \
        const float * __restrict__, const ggml_glu_op, const float, \
        const float * __restrict__, const float * __restrict__, \
        const uint3, const int, const int, const int, const int, const int, \
        const uint3, const uint3, const int, const int, const int, \
        const uint3, const uint3, const int, const int, const int, \
        const uint3, const uint3, const ggml_type);

INSTANTIATE_MMQ_Q3K(8)
INSTANTIATE_MMQ_Q3K(16)
INSTANTIATE_MMQ_Q3K(32)

// q5_K: the dense attention-output projection dtype in this model family.
// SRAM_LAYOUT_Q8_1 (stride 76 ints), activations in DS4 layout -- half2
// (scale, sum) per 32 values, sums needed because q5_K dequant has min terms.

#define INSTANTIATE_MMQ_Q5K(J)     template __global__ void mul_mat_q<GGML_TYPE_Q5_K, J, false, GGML_PREC_Q8, false, true, MMQ_ITER_ORDER_IWZJ>(         const char * __restrict__, const char * __restrict__, const int * __restrict__, const int32_t * __restrict__,         const ggml_cuda_mm_id_tile_spec * __restrict__, void * __restrict__, float * __restrict__,         const float * __restrict__, const ggml_glu_op, const float,         const float * __restrict__, const float * __restrict__,         const uint3, const int, const int, const int, const int, const int,         const uint3, const uint3, const int, const int, const int,         const uint3, const uint3, const int, const int, const int,         const uint3, const uint3, const ggml_type);

INSTANTIATE_MMQ_Q5K(8)
INSTANTIATE_MMQ_Q5K(16)
INSTANTIATE_MMQ_Q5K(32)

// q4_K: Muse Glimmer transformer projections. Same Q8_1 tile layout and DS4
// activation quantization as q5_K; the upstream q4_K loader/dot arithmetic is
// already in the vendored template, only the kernel instances were missing.

#define INSTANTIATE_MMQ_Q4K(J) \
    template __global__ void mul_mat_q<GGML_TYPE_Q4_K, J, false, GGML_PREC_Q8, false, true, MMQ_ITER_ORDER_IWZJ>( \
        const char * __restrict__, const char * __restrict__, const int * __restrict__, const int32_t * __restrict__, \
        const ggml_cuda_mm_id_tile_spec * __restrict__, void * __restrict__, float * __restrict__, \
        const float * __restrict__, const ggml_glu_op, const float, \
        const float * __restrict__, const float * __restrict__, \
        const uint3, const int, const int, const int, const int, const int, \
        const uint3, const uint3, const int, const int, const int, \
        const uint3, const uint3, const int, const int, const int, \
        const uint3, const uint3, const ggml_type);

INSTANTIATE_MMQ_Q4K(8)
INSTANTIATE_MMQ_Q4K(16)
INSTANTIATE_MMQ_Q4K(32)

// q8_0: dense attn_k/attn_v projections. The batchv1 dp4a kernel re-reads
// weights per token (zero sharing) and measures 8.2ms per 3.2-GMAC gemm at
// prefill widths -- memory-bound catastrophe. q8_0 has no min terms, so the
// existing quantize_mmq_d4 activation path (fp32 scale per 32) is exactly
// what upstream prescribes; sram layout Q8_1 stride 76 like q5_K.

#define INSTANTIATE_MMQ_Q8A(J)     template __global__ void mul_mat_q<GGML_TYPE_Q8_0, J, false, GGML_PREC_Q8, false, true, MMQ_ITER_ORDER_IWZJ>(         const char * __restrict__, const char * __restrict__, const int * __restrict__, const int32_t * __restrict__,         const ggml_cuda_mm_id_tile_spec * __restrict__, void * __restrict__, float * __restrict__,         const float * __restrict__, const ggml_glu_op, const float,         const float * __restrict__, const float * __restrict__,         const uint3, const int, const int, const int, const int, const int,         const uint3, const uint3, const int, const int, const int,         const uint3, const uint3, const int, const int, const int,         const uint3, const uint3, const ggml_type);

INSTANTIATE_MMQ_Q8A(8)
INSTANTIATE_MMQ_Q8A(16)
INSTANTIATE_MMQ_Q8A(32)

// ---------------------------------------------------------------------------
// quantize_mmq_d2s6: f32 activations -> block_q8_1_mmq (D2S6 layout for q2_K)
//
// Exact replication of quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6> from
// llama.cpp quantize.cu (see docs/mmq-port-design.md for the layout):
//   - block-major transposed: block index ib = k_block*width + row
//   - qs[128] int8 natural order, scale per 64 values at d2s6[0]/d2s6[1],
//     sums of quantized values times scale per 16 values for first 96 values
//     at d2s6[2..7]
//
// One warp per (row, 128-value block) pair would be ideal but simplicity first:
// each thread handles 4 consecutive values exactly like upstream; the XOR-shuffle
// reductions span the right lanes automatically when threads are consecutive.
// Launch: block 128 threads; grid x = width, y = ceil(cols_padded / 512).
// ---------------------------------------------------------------------------

extern "C" __global__ void quantize_mmq_d2s6(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01,
        const int64_t ne0, const int ne1) {

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    // ids gather (MoE): output row i reads activation row ids[i]; dense when null.
    const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
    const int64_t base_idx = i01*s01;

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t k_block = i0 / QK8_1_MMQ;
    const int64_t iqs     = i0 % QK8_1_MMQ;

    // Load 4 floats per thread and calculate max. abs. value between them:
    float4 xi;
    if (i0 < ne00) {
        const float * src = x + base_idx + i0;
        xi.x = src[0]; xi.y = src[1]; xi.z = src[2]; xi.w = src[3];
    } else {
        xi.x = xi.y = xi.z = xi.w = 0.0f;
    }
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // D2S6: vals_per_scale 64, vals_per_sum 16 — reductions across
    // 64/4 = 16 lanes and 16/4 = 4 lanes respectively.
#pragma unroll
    for (int offset = 64/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, 32));
    }

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    int qx, qy, qz, qw;
    qx = (int)roundf(xi.x*d_inv);
    qy = (int)roundf(xi.y*d_inv);
    qz = (int)roundf(xi.z*d_inv);
    qw = (int)roundf(xi.w*d_inv);
    const float d = d_inv == 0.0f ? 0.0f : 1.0f / d_inv;

    int sum_q = qx + qy + qz + qw;
#pragma unroll
    for (int offset = 16/8; offset > 0; offset >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffff, sum_q, offset, 32);
    }
    const float sum = d * (float)sum_q;

    const int64_t ib = k_block*ne1 + blockIdx.x;

    // Write back 4 int8 values as a single 32 bit value:
    const int qpacked = (qx & 0xFF) | ((qy & 0xFF) << 8) | ((qz & 0xFF) << 16) | ((qw & 0xFF) << 24);
    memcpy(y[ib].qs + iqs, &qpacked, 4);

    if (iqs % 16 == 0 && iqs < 96) {
        y[ib].d2s6[2 + iqs/16] = __float2half(sum);
        if (iqs % 64 == 0) {
            y[ib].d2s6[iqs/64] = __float2half(d);
        }
    }
}

// ---------------------------------------------------------------------------
// quantize_mmq_d4: f32 activations -> block_q8_1_mmq (D4 layout for q3_K)
//
// Same block-major transposed layout as the D2S6 variant above, but scales
// are one float per 32 values and no partial sums are stored — q3_K weight
// dequantization has no min term, so the consumer never reads them.
// Exact replica of quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4> upstream logic.
// ---------------------------------------------------------------------------

extern "C" __global__ void quantize_mmq_d4(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01,
        const int64_t ne0, const int ne1) {

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
    const int64_t base_idx = i01*s01;

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t k_block = i0 / QK8_1_MMQ;
    const int64_t iqs     = i0 % QK8_1_MMQ;

    float4 xi;
    if (i0 < ne00) {
        const float * src = x + base_idx + i0;
        xi.x = src[0]; xi.y = src[1]; xi.z = src[2]; xi.w = src[3];
    } else {
        xi.x = xi.y = xi.z = xi.w = 0.0f;
    }
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // D4: vals_per_scale 32 — reduction across 32/4 = 8 lanes.
#pragma unroll
    for (int offset = 32/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, 32));
    }

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    int qx, qy, qz, qw;
    qx = (int)roundf(xi.x*d_inv);
    qy = (int)roundf(xi.y*d_inv);
    qz = (int)roundf(xi.z*d_inv);
    qw = (int)roundf(xi.w*d_inv);
    const float d = d_inv == 0.0f ? 0.0f : 1.0f / d_inv;

    const int64_t ib = k_block*ne1 + blockIdx.x;

    const int qpacked = (qx & 0xFF) | ((qy & 0xFF) << 8) | ((qz & 0xFF) << 16) | ((qw & 0xFF) << 24);
    memcpy(y[ib].qs + iqs, &qpacked, 4);

    if (iqs % 32 == 0) {
        y[ib].d4[iqs/32] = d;
    }
}

// ---------------------------------------------------------------------------
// quantize_mmq_ds4: f32 activations -> block_q8_1_mmq (DS4 layout for q5_K)
// One half2 (scale d, partial sum) per 32 values; the sum is the quantized
// values summed per 32-block times the scale — q4_K/q5_K consumers apply it
// as the min-term correction. vals_per_scale = vals_per_sum = 32.
// ---------------------------------------------------------------------------

extern "C" __global__ void quantize_mmq_ds4(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01,
        const int64_t ne0, const int ne1) {

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
    const int64_t base_idx = i01*s01;

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t k_block = i0 / QK8_1_MMQ;
    const int64_t iqs     = i0 % QK8_1_MMQ;

    float4 xi;
    if (i0 < ne00) {
        const float * src = x + base_idx + i0;
        xi.x = src[0]; xi.y = src[1]; xi.z = src[2]; xi.w = src[3];
    } else {
        xi.x = xi.y = xi.z = xi.w = 0.0f;
    }
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

#pragma unroll
    for (int offset = 32/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, 32));
    }

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    int qx, qy, qz, qw;
    qx = (int)roundf(xi.x*d_inv);
    qy = (int)roundf(xi.y*d_inv);
    qz = (int)roundf(xi.z*d_inv);
    qw = (int)roundf(xi.w*d_inv);
    const float d = d_inv == 0.0f ? 0.0f : 1.0f / d_inv;

    int sum_q = qx + qy + qz + qw;
#pragma unroll
    for (int offset = 32/8; offset > 0; offset >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffff, sum_q, offset, 32);
    }
    const float sum = d * (float)sum_q;

    const int64_t ib = k_block*ne1 + blockIdx.x;

    const int qpacked = (qx & 0xFF) | ((qy & 0xFF) << 8) | ((qz & 0xFF) << 16) | ((qw & 0xFF) << 24);
    memcpy(y[ib].qs + iqs, &qpacked, 4);

    if (iqs % 32 == 0) {
        y[ib].ds4[iqs/32] = make_half2(__float2half(d), __float2half(sum));
    }
}
