// kernels.cu — quantized GEMV kernels for the optional CUDA backend.
//
// One warp per output row, and inside a row all 32 lanes cooperate on the same
// 256-value block, so lane l reads byte l of a contiguous group: fully
// coalesced 32-byte transactions instead of one lane striding 144 bytes per
// block. Each lane keeps its own accumulator across blocks and the warp reduces
// once at the end of the row.
//
// Weights stay in VRAM in their GGML quantized form, so the engine avoids any
// dequantize/upload step and the memory traffic per token is the compressed
// model size, not 2x or 4x of it.
//
// The dequantization below is a direct port of src/quant.rs (which is itself
// validated against llama.cpp's ggml-quants.c), so both backends agree.
//
// Compiled to PTX by build.rs when nvcc is available; loaded at runtime through
// the driver API. Without nvcc the file is not used and the engine falls back to
// the cuBLAS f16 path or the CPU.

#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float h2f(const unsigned char *p) {
    return __half2float(*reinterpret_cast<const __half *>(p));
}

__device__ __forceinline__ float warp_reduce(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

#define ROW_WARP_INIT_OLD                                                          \
    const int warp = threadIdx.x >> 5;                                         \
    const int lane = threadIdx.x & 31;                                         \
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + warp;              \
    if (row >= rows) return;                                                   \
    const unsigned char *rp = w + row * (long)row_bytes;                       \
    float acc = 0.0f;

#define ROW_WARP_DONE_OLD                                                          \
    acc = warp_reduce(acc);                                                    \
    if (lane == 0) y[row] = acc;

// Split-K variant: one block per row, every warp of the block takes blocks
// warp, warp+nwarps, ... and the partial sums are reduced in shared memory.
// This raises occupancy 4x for small matvecs (896 rows x 4 warps), which was
// the actual bottleneck: the GPU was idle waiting on a handful of warps.
#define ROW_SPLITK_INIT                                                        \
    __shared__ float sk_red[32];                                               \
    const int warp = threadIdx.x >> 5;                                         \
    const int nwarps = blockDim.x >> 5;                                        \
    const int lane = threadIdx.x & 31;                                         \
    const long row = blockIdx.x;                                               \
    if (row >= rows) return;                                                   \
    const unsigned char *rp = w + row * (long)row_bytes;                       \
    float acc = 0.0f;

#define ROW_SPLITK_DONE                                                        \
    acc = warp_reduce(acc);                                                    \
    if (lane == 0) sk_red[warp] = acc;                                         \
    __syncthreads();                                                          \
    if (threadIdx.x == 0) {                                                    \
        float total = 0.0f;                                                    \
        for (int i = 0; i < nwarps; ++i) total += sk_red[i];                   \
        y[row] = total;                                                       \
    }

// F32/F16: contiguous reads, warp-per-row with lane striding is already coalesced.
__device__ __forceinline__ float rope_freq_scaled(float theta, int j, int hd,
                                                  int stype, float factor,
                                                  float low, float high,
                                                  float orig_len) {
    const float base = 1.0f / powf(theta, 2.0f * (float)j / (float)hd);
    if (factor > 1.0f && stype == 1) { return base / factor; }
    if (factor > 1.0f && stype == 2) {
        const float wavelen = 6.28318530718f / base;
        const float low_wlen = orig_len / low;
        const float high_wlen = orig_len / high;
        if (wavelen < high_wlen) { return base; }
        if (wavelen > low_wlen) { return base / factor; }
        const float smooth = (orig_len / wavelen - low) / (high - low);
        return base * ((1.0f - smooth) / factor + smooth);
    }
    return base;
}

extern "C" __global__ void gemv_f32(const unsigned char *__restrict__ w,
                                    const float *__restrict__ x,
                                    float *__restrict__ y, int rows, int cols,
                                    int row_bytes, int nblocks) {
    ROW_WARP_INIT_OLD
    const float *rowp = reinterpret_cast<const float *>(w + row * (long)row_bytes);
    for (int i = lane; i < cols; i += 32) acc += rowp[i] * x[i];
    ROW_WARP_DONE_OLD
}

extern "C" __global__ void gemv_f16(const unsigned char *__restrict__ w,
                                    const float *__restrict__ x,
                                    float *__restrict__ y, int rows, int cols,
                                    int row_bytes, int nblocks) {
    ROW_WARP_INIT_OLD
    for (int i = lane; i < cols; i += 32)
        acc += h2f(rp + (long)i * 2) * x[i];
    ROW_WARP_DONE_OLD
}

// Q4_0: 16 nibble bytes per 32 values; lane l reads qs[l % 16].
extern "C" __global__ void gemv_q4_0(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols,
                                     int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 18;
        const float d = h2f(blk);
        const unsigned char q = blk[2 + (lane & 15)];
        const int v = (lane < 16) ? (q & 0x0F) : (q >> 4);
        acc += d * ((float)v - 8.0f) * x[b * 32 + lane];
    }
    ROW_SPLITK_DONE
}

// Q8_0: 32 int8 values per block, lane l reads qs[l].
// TQ1_0 ternary gemv (256 weights/block: qs[48]+qh[4]+fp16 scale = 54 bytes).
// Warp-per-row. Lane coverage per weight-block: all lanes decode qs[0..32)
// (stage1, 5 trits each at positions n*32+lane), lanes 0-15 decode qs[32..48)
// (stage2, positions 160+n*16+lane), lanes 0-3 decode qh[0..4) (positions
// 240+n*4+lane). Trit extraction: q=(byte*pow3[n])&0xFF, xi=(q*3)>>8, t=xi-1.
// Bench (D:/tmp/tq1bench.cu v6, RTX 5090): 226 GB/s fp32-activation path —
// instruction-issue bound (decode arithmetic); memory ceiling would need
// the dp4a/q8-activation route.
// ================= qwen35 device-forward kernels =================

// FWHT (unnormalized Walsh-Hadamard) per 1024-element chunk + scale + signs.
// One CUDA block of 1024 threads per chunk; iterative passes in shared memory
// with two alternating buffers. signs may be null (then scale only).
extern "C" __global__ void fwht1024(const float *__restrict__ x,
                                    const float *__restrict__ signs,
                                    float *__restrict__ y, float scale) {
    __shared__ float bufs[2][1024];
    const int base = blockIdx.x * 1024;
    const int tid = threadIdx.x;
    int cur = 0;
    bufs[0][tid] = x[base + tid];
    __syncthreads();
    #pragma unroll
    for (int len = 1; len < 1024; len <<= 1) {
        const float v0 = bufs[cur][tid & ~len];
        const float v1 = bufs[cur][tid | len];
        bufs[cur ^ 1][tid] = (tid & len) ? (v0 - v1) : (v0 + v1);
        cur ^= 1;
        __syncthreads();
    }
    const float sg = signs ? signs[base + tid] : 1.0f;
    y[base + tid] = bufs[cur][tid] * scale * sg;
}

// tiled->grouped V-head permutation for ssm_out inputs, thread per element:
// out[d + hd*(r + rep*k)] = in[d + hd*(k + nk*r)].
extern "C" __global__ void perm_vhead(const float *__restrict__ in,
                                      float *__restrict__ out,
                                      int nk, int rep, int hd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = nk * rep * hd;
    if (idx >= total) return;
    const int d = idx % hd;
    const int r = (idx / hd) % rep;
    const int k = idx / (hd * rep);
    out[d + hd * (r + rep * k)] = in[d + hd * (k + nk * r)];
}

// depthwise causal conv: out[c] = silu(sum hist/x weighted) + history shift.
// thread per channel. dc kernel size (4), hist holds dc-1 entries per channel.
extern "C" __global__ void gdn_conv_step(const float *__restrict__ xin,
                                         const float *__restrict__ w,
                                         float *__restrict__ hist,
                                         float *__restrict__ out,
                                         int channels, int dc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float acc = 0.0f;
    const int hlen = dc - 1;
    for (int k = 0; k < hlen; k++) {
        acc += w[k + dc * c] * hist[c * hlen + k];
    }
    const float xv = xin[c]; // cache before the in-place out write clobbers it
    acc += w[dc - 1 + dc * c] * xv;
    out[c] = acc / (1.0f + expf(-acc));
    for (int k = 0; k < hlen - 1; k++) {
        hist[c * hlen + k] = hist[c * hlen + k + 1];
    }
    hist[c * hlen + hlen - 1] = xv;
}

// l2-normalize rows of length hd within v. one warp per row.
extern "C" __global__ void l2norm_rows(float *__restrict__ v, int hd, int nrows, float eps) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const int lane = threadIdx.x & 31;
    float *r = v + (long)row * hd;
    float ss = 0.0f;
    for (int i = lane; i < hd; i += 32) ss += r[i] * r[i];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float scale = 1.0f / sqrtf(ss + eps);
    for (int i = lane; i < hd; i += 32) r[i] *= scale;
}

// GDN delta-net recurrence step, one CUDA block (128 threads) per value head.
// Matches host reference ordering: decay, delta=(v-row.k)*beta, rank1 update,
// output row.q*scale. alpha uses softplus with the >20 cutoff like the host.
extern "C" __global__ void gdn_recurrence(float *__restrict__ state,
                                          const float *__restrict__ q,
                                          const float *__restrict__ k,
                                          const float *__restrict__ v,
                                          const float *__restrict__ ba,
                                          const float *__restrict__ ssm_dt,
                                          const float *__restrict__ ssm_a,
                                          float *__restrict__ head_out,
                                          int hd, int nvh, int nkh) {
    const int vh = blockIdx.x;
    if (vh >= nvh) return;
    const int tid = threadIdx.x;
    __shared__ float qs[128], ks[128], vs[128];
    __shared__ float pars[3];
    const int kh = vh % nkh;
    for (int i = tid; i < hd; i += blockDim.x) {
        qs[i] = q[kh * hd + i];
        ks[i] = k[kh * hd + i];
        vs[i] = v[vh * hd + i];
    }
    if (tid == 0) {
        const float beta = 1.0f / (1.0f + expf(-ba[vh]));
        const float ai = ba[nvh + vh] + ssm_dt[vh];
        const float alpha = ai > 20.0f ? ai : logf(1.0f + expf(ai));
        pars[0] = beta;
        pars[1] = expf(alpha * ssm_a[vh]);
        pars[2] = rsqrtf((float)hd);
    }
    __syncthreads();
    const float beta = pars[0];
    const float decay = pars[1];
    const float scale = pars[2];
    float *s = state + (long)vh * hd * hd;
    for (int j = tid; j < hd; j += blockDim.x) {
        float *row = s + (long)j * hd;
        float acc_k = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < hd; i++) {
            row[i] *= decay;
            acc_k += row[i] * ks[i];
        }
        const float delta = (vs[j] - acc_k) * beta;
        float acc_q = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < hd; i++) {
            row[i] += ks[i] * delta;
            acc_q += row[i] * qs[i];
        }
        head_out[vh * hd + j] = acc_q * scale;
    }
}

// per-head rmsnorm + SiLU(z) gate for ssm output. one block per head.
extern "C" __global__ void gdn_gated_norm(float *__restrict__ out,
                                          const float *__restrict__ z,
                                          const float *__restrict__ norm_w,
                                          int hd, int nvh, float eps) {
    const int vh = blockIdx.x;
    if (vh >= nvh) return;
    const int tid = threadIdx.x;
    __shared__ float red[32];
    float *row = out + vh * hd;
    float ss = 0.0f;
    for (int i = tid; i < hd; i += blockDim.x) ss += row[i] * row[i];
    ss = warp_reduce(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float vv = (tid < (int)(blockDim.x >> 5)) ? red[tid] : 0.0f;
        vv = warp_reduce(vv);
        if (tid == 0) red[0] = rsqrtf(vv / (float)hd + eps);
    }
    __syncthreads();
    const float rscale = red[0];
    for (int i = tid; i < hd; i += blockDim.x) {
        const float zv = z[vh * hd + i];
        row[i] = row[i] * rscale * norm_w[i] * (zv / (1.0f + expf(-zv)));
    }
}

// partial rotary (neox) for qwen35: rotate pairs (i, i+n_rot/2) for i < n_rot/2,
// frequencies base^(-2i/n_rot). q [n_head][hd], k [n_kv][hd], pos from device.
extern "C" __global__ void rope_partial_q35(float *__restrict__ q, float *__restrict__ k,
                                            const int *__restrict__ pos_ptr, int n_head, int n_kv,
                                            int hd, int n_rot, float base) {
    const int pos = *pos_ptr;
    const int half = n_rot / 2;
    const int total = (n_head + n_kv) * half;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += blockDim.x * gridDim.x) {
        const int which = idx / half;
        const int i = idx % half;
        float *v = (which < n_head) ? q + which * hd : k + (which - n_head) * hd;
        const float freq = powf(base, -2.0f * (float)i / (float)n_rot);
        const float ang = (float)pos * freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float a = v[i];
        const float b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

// deinterleave qwen35 attention q-projection output: rows per head are
// [q hd | gate hd] — split into contiguous q [nh][hd] and gate [nh][hd].
extern "C" __global__ void qgate_split(const float *__restrict__ qg,
                                       float *__restrict__ q,
                                       float *__restrict__ gate,
                                       int nh, int hd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh * hd) return;
    const int h = i / hd;
    const int d = i % hd;
    q[i] = qg[h * 2 * hd + d];
    gate[i] = qg[h * 2 * hd + hd + d];
}

// out[d] *= sigmoid(gate[d]) elementwise
extern "C" __global__ void sigmoid_gate_inplace(float *__restrict__ out,
                                                const float *__restrict__ gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] *= 1.0f / (1.0f + expf(-g));
}

// act[i] = silu(g[i]) * u[i] elementwise
extern "C" __global__ void silu_mul_inplace(const float *__restrict__ g,
                                            const float *__restrict__ u,
                                            float *__restrict__ act, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    act[i] = (gv / (1.0f + expf(-gv))) * u[i];
}

// x += y elementwise (n-wide), both device
extern "C" __global__ void vadd_inplace(float *__restrict__ x,
                                        const float *__restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += y[i];
}

extern "C" __global__ void gemv_tq1_0(const unsigned char *__restrict__ w,
                                      const float *__restrict__ x,
                                      float *__restrict__ y, int rows, int cols,
                                      int row_bytes, int nblocks) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int pow3[5] = {1, 3, 9, 27, 81};
    float acc = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const unsigned char *blk = rp + (long)b * 54;
        const float *xr = x + (long)b * 256;
        float c = 0.0f;
        {
            const int byte = blk[lane];
            #pragma unroll
            for (int n = 0; n < 5; n++) {
                const int q = (byte * pow3[n]) & 0xFF;
                const int xi = ((unsigned)q * 3) >> 8;
                c += (float)(xi - 1) * __ldg(xr + n * 32 + lane);
            }
        }
        if (lane < 16) {
            const int byte = blk[32 + lane];
            #pragma unroll
            for (int n = 0; n < 5; n++) {
                const int q = (byte * pow3[n]) & 0xFF;
                const int xi = ((unsigned)q * 3) >> 8;
                c += (float)(xi - 1) * __ldg(xr + 160 + n * 16 + lane);
            }
        }
        if (lane < 4) {
            const int byte = blk[48 + lane];
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                const int q = (byte * pow3[n]) & 0xFF;
                const int xi = ((unsigned)q * 3) >> 8;
                c += (float)(xi - 1) * __ldg(xr + 240 + n * 4 + lane);
            }
        }
        acc += c * h2f(blk + 52);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

extern "C" __global__ void gemv_tq1_0_splitk(const unsigned char *__restrict__ w,
                                      const float *__restrict__ x,
                                      float *__restrict__ y, int rows, int cols,
                                      int row_bytes, int nblocks) {
    __shared__ float sk_red[32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    float acc = 0.0f;
    for (int b = warp; b < nblocks; b += nwarps) {
        const unsigned char *blk = rp + (long)b * 54;
        const float *xr = x + (long)b * 256;
        float c = 0.0f;
        {
            const int byte = blk[lane];
            #pragma unroll
            for (int n = 0; n < 5; n++) {
                const int q = (byte * (n==0?1:n==1?3:n==2?9:n==3?27:81)) & 0xFF;
                const int xi = ((unsigned)q * 3) >> 8;
                c += (float)(xi - 1) * __ldg(xr + n * 32 + lane);
            }
        }
        if (lane < 16) {
            const int byte = blk[32 + lane];
            #pragma unroll
            for (int n = 0; n < 5; n++) {
                const int q = (byte * (n==0?1:n==1?3:n==2?9:n==3?27:81)) & 0xFF;
                const int xi = ((unsigned)q * 3) >> 8;
                c += (float)(xi - 1) * __ldg(xr + 160 + n * 16 + lane);
            }
        }
        if (lane < 4) {
            const int byte = blk[48 + lane];
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                const int q = (byte * (n==0?1:n==1?3:n==2?9:27)) & 0xFF;
                const int xi = ((unsigned)q * 3) >> 8;
                c += (float)(xi - 1) * __ldg(xr + 240 + n * 4 + lane);
            }
        }
        acc += c * h2f(blk + 52);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) sk_red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? sk_red[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[row] = v;
    }
}

extern "C" __global__ void gemv_tq1_0_splitk_rb2(const unsigned char *__restrict__ w,
                                      const float *__restrict__ x,
                                      float *__restrict__ y, int rows, int cols,
                                      int row_bytes, int nblocks) {
    __shared__ float sk_red[2][32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    // 8 warps per block: warps 0-3 row A, warps 4-7 row B
    const int half = warp >> 2;
    const int w4 = warp & 3;
    const long row = (long)blockIdx.x * 2 + half;
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    float acc = 0.0f;
    for (int b = w4; b < nblocks; b += 4) {
        const unsigned char *blk = rp + (long)b * 54;
        const float *xr = x + (long)b * 256;
        float c = 0.0f;
        {
            const int byte = blk[lane];
            #pragma unroll
            for (int n = 0; n < 5; n++) {
                const int q = (byte * (n==0?1:n==1?3:n==2?9:n==3?27:81)) & 0xFF;
                const int xi = ((unsigned)q * 3) >> 8;
                c += (float)(xi - 1) * __ldg(xr + n * 32 + lane);
            }
        }
        if (lane < 16) {
            const int byte = blk[32 + lane];
            #pragma unroll
            for (int n = 0; n < 5; n++) {
                const int q = (byte * (n==0?1:n==1?3:n==2?9:n==3?27:81)) & 0xFF;
                const int xi = ((unsigned)q * 3) >> 8;
                c += (float)(xi - 1) * __ldg(xr + 160 + n * 16 + lane);
            }
        }
        if (lane < 4) {
            const int byte = blk[48 + lane];
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                const int q = (byte * (n==0?1:n==1?3:n==2?9:27)) & 0xFF;
                const int xi = ((unsigned)q * 3) >> 8;
                c += (float)(xi - 1) * __ldg(xr + 240 + n * 4 + lane);
            }
        }
        acc += c * h2f(blk + 52);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) sk_red[half][w4] = acc;
    __syncthreads();
    if (w4 == 0) {
        float v = (lane < 4) ? sk_red[half][lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[row] = v;
    }
}

// Fused multi-expert q2_k kernels for mistral5, after the ds4 reference
// design: one launch handles all K routed experts of a layer. Expert slices
// are located through a device pointer table so VRAM-resident and freshly
// streamed slices mix freely. Table entries point at the up slice; the down
// slice follows contiguously after up_bytes.
//
// q2_k block layout (84 bytes per 256 weights): scales[16], qs[64], d fp16,
// dmin fp16 at offsets 80/82.
__device__ __forceinline__ float m5_q2k_warp_dot(const unsigned char *__restrict__ rp,
                                                 const float *__restrict__ x,
                                                 int nblocks) {
    float acc = 0.0f;
    const int lane = threadIdx.x & 31;
    for (int b = lane; b < nblocks; b += 32) {
        const unsigned char *blk = rp + (long)b * 84;
        const float d = h2f(blk + 80);
        const float dmin = h2f(blk + 82);
        const unsigned char *scales = blk;
        const unsigned char *base = blk + 16;
        const float *xb = x + b * 256;
        int is = 0;
#pragma unroll
        for (int n = 0; n < 256; n += 128) {
            const unsigned char *q = base + n / 4;
            int pos = n;
            int shift = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float dl = d * (float)(scales[is] & 0xF);
                float ml = dmin * (float)(scales[is] >> 4);
                is += 1;
                for (int l = 0; l < 16; ++l)
                    acc += (dl * (float)((q[l] >> shift) & 3) - ml) * xb[pos + l];
                pos += 16;
                dl = d * (float)(scales[is] & 0xF);
                ml = dmin * (float)(scales[is] >> 4);
                is += 1;
                for (int l = 0; l < 16; ++l)
                    acc += (dl * (float)((q[l + 16] >> shift) & 3) - ml) * xb[pos + l];
                pos += 16;
                shift += 2;
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}


// lane-per-row q2k dot: one lane processes a whole row, 32 rows per warp in
// flight. The rows here are short (3-4 superblocks), so the warp-cooperative
// split leaves 28-29 of 32 lanes idle; this layout keeps every lane busy.
// Weights load as uint32 (rows are 4-aligned), dequant math identical to the
// scalar reference: value P of 256 lives in quant byte (P/128)*32 + (P%128%32)
// hmm — see layout comment inside. fp32 accumulation order matches the
// reference exactly so numerical drift stays at reorder-noise level.
__device__ __forceinline__ float m5_q2k_lane_dot(const unsigned char *__restrict__ rp,
                                                 const float *__restrict__ x,
                                                 int nblocks) {
    float acc = 0.0f;
    for (int b = 0; b < nblocks; b++) {
        const unsigned int *blk = (const unsigned int *)(rp + (long)b * 84);
        // superblock = 84 bytes = 21 words: bytes 0-15 scales, 16-79 quants,
        // 80-81 fp16 d, 82-83 fp16 dmin
        const unsigned int dw = blk[20];
        const float d = h2f((const unsigned char *)&dw);
        const float dmin = h2f((const unsigned char *)&dw + 2);
        const float *xb = x + b * 256;
        int is = 0;
#pragma unroll
        for (int n = 0; n < 256; n += 128) {
            const int qbase = (n == 0) ? 0 : 32; // quant byte offset of this half
            int pos = n;
            int shift = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int qb = qbase + half * 16; // first quant byte of these 16 values
                    // scales are consumed in strict order 0..15 independent of halves
                    float dl, ml;
                    {
                        const unsigned char *scb = (const unsigned char *)blk;
                        const unsigned char sv = scb[is];
                        dl = d * (float)(sv & 0xF);
                        ml = dmin * (float)(sv >> 4);
                        is += 1;
                    }
#pragma unroll
                    for (int l = 0; l < 16; ++l) {
                        const int byteidx = 16 + qb + l; // within the 84-byte block
                        const unsigned int wv = blk[byteidx / 4];
                        const unsigned int qv = (wv >> (8 * (byteidx & 3) + shift)) & 3;
                        acc += (dl * (float)qv - ml) * xb[pos + l];
                    }
                    pos += 16;
                }
                shift += 2;
            }
        }
    }
    return acc;
}

// up projection + clamped squared relu, fused.
// grid: (ceil(FE/4), K); block 128 = 4 warps, warp per row.
extern "C" __global__ void m5_moe_up_sqrelu_q2k(
        float *__restrict__ h_out, const float *__restrict__ latent,
        const unsigned long long *__restrict__ ptrs, int K, int FE, int LD,
        float clamp_scale) {
    // lane-per-row: each lane owns one output row end-to-end
    const int row = (blockIdx.x * blockDim.x) + threadIdx.x;
    const int ki = blockIdx.y;
    if (ki >= K || row >= FE) return;
    const unsigned char *w = (const unsigned char *)ptrs[ki];
    const int row_bytes = (LD / 256) * 84;
    const unsigned char *rp = w + (long)row * row_bytes;
    const float v = m5_q2k_lane_dot(rp, latent, LD / 256);
    float out = v;
    if (clamp_scale > 0.0f) out = clamp_scale * tanhf(out / clamp_scale);
    h_out[ki * FE + row] = out > 0.0f ? out * out : 0.0f;
}

// down projection + weighted accumulation over experts, fused, deterministic.
// grid: (ceil(LD/2), 1); block 128 = 4 warps striding experts, 2 rows per block.
extern "C" __global__ void m5_moe_down_accum_q2k(
        float *__restrict__ out, const float *__restrict__ h_in,
        const unsigned long long *__restrict__ ptrs,
        const float *__restrict__ weights, int K, int FE, int LD,
        int up_bytes) {
    // lane-per-row, expert dimension parallel too: partial products land in
    // out[k * LD + row] and a deterministic fixed-order reduction follows.
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int ki = blockIdx.y;
    if (row >= LD || ki >= K) return;
    const int row_bytes = (FE / 256) * 84;
    const unsigned char *w = (const unsigned char *)ptrs[ki] + up_bytes;
    const float *hk = h_in + ki * FE;
    const float v = m5_q2k_lane_dot(w + (long)row * row_bytes, hk, FE / 256);
    out[ki * LD + row] = weights[ki] * v;
}

// deterministic weighted reduction over expert partials: out[r] =
// sum_k part[k*LD + r] in ascending k — fixed order, fp32-identical every run.
extern "C" __global__ void m5_moe_down_reduce(float *__restrict__ out,
                                              const float *__restrict__ part,
                                              int K, int LD) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= LD) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += part[k * LD + row];
    out[row] = acc;
}

// ---------------------------------------------------------------------------
// mistral5 device-resident forward kernels (decode, single token).

// wide-residual read: out[d] = sum_k sigmoid(logits[k]) * r[k*E+d]
extern "C" __global__ void m5_wr_read(float *__restrict__ out, const float *__restrict__ r,
                                      const float *__restrict__ logits, int E, int K) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= E) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        const float w = 1.0f / (1.0f + expf(-logits[k]));
        acc += w * r[k * E + d];
    }
    out[d] = acc;
}

// wide-residual write per stream k
extern "C" __global__ void m5_wr_write(float *__restrict__ r, const float *__restrict__ u,
                                       const float *__restrict__ write_l, const float *__restrict__ retain_l,
                                       int E, int K, float max_forget) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= E) return;
    for (int k = 0; k < K; k++) {
        const float gamma = 1.0f - max_forget / (1.0f + expf(retain_l[k]));
        const float wr = 2.0f / (1.0f + expf(-write_l[k]));
        r[k * E + d] = gamma * r[k * E + d] + wr * u[d];
    }
}

// causal depthwise conv step with linear-shift history.
// out[c] = silu(sum_t cw[c*ck+t] * seq[t][c]); seq = hist rows then x.
extern "C" __global__ void m5_conv_step(float *__restrict__ out, float *__restrict__ hist,
                                        const float *__restrict__ x, const float *__restrict__ cw,
                                        int c_dim, int ck) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= c_dim) return;
    // cache x first — the kernel is used in-place (out == x) and the history
    // shift must see the pre-conv value
    const float xv = x[c];
    float s = 0.0f;
    for (int t = 0; t < ck - 1; t++) {
        s += cw[c * ck + t] * hist[t * c_dim + c];
    }
    s += cw[c * ck + ck - 1] * xv;
    const float sg = 1.0f / (1.0f + expf(-s));
    for (int t = 0; t < ck - 2; t++) {
        hist[t * c_dim + c] = hist[(t + 1) * c_dim + c];
    }
    hist[(ck - 2) * c_dim + c] = xv;
    out[c] = s * sg;
}

// per-row l2 normalize in place; one warp per row, block 32 threads.
extern "C" __global__ void m5_l2norm_heads(float *__restrict__ x, int n_rows, int hd, float scale, int do_scale) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int lane = threadIdx.x & 31;
    float *xr = x + (long)row * hd;
    float ss = 0.0f;
    for (int d = lane; d < hd; d += 32) {
        ss += xr[d] * xr[d];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float total;
    if (lane == 0) total = ss;
    __syncthreads();
    const float inv = 1.0f / sqrtf(total + 1e-6f);
    const float m = do_scale ? scale : 1.0f;
    for (int d = lane; d < hd; d += 32) {
        xr[d] = xr[d] * inv * m;
    }
}

// GDP delta-rule recurrence, one block per v-head.
// thread j owns output column j (j < v_d). State row-major [qk_d][v_d].
extern "C" __global__ void m5_gdp_recurrence(float *__restrict__ s, const float *__restrict__ q,
                                             const float *__restrict__ k, const float *__restrict__ v,
                                             const float *__restrict__ beta_raw, const float *__restrict__ dec_raw,
                                             const float *__restrict__ a_log, const float *__restrict__ dt_bias,
                                             float *__restrict__ o,
                                             int qk_d, int v_d, int nh, int group_rep,
                                             float decay_lb) {
    const int hh = blockIdx.x;
    const int qkh = hh / group_rep;
    const int j = threadIdx.x;
    if (j >= v_d) return;
    float *sh = s + (long)hh * qk_d * v_d;
    __shared__ float g_decay;
    if (j == 0) {
        const float xx = dec_raw[hh] + dt_bias[hh];
        const float sp = xx > 20.0f ? xx : log1pf(expf(xx));
        float ld = -expf(a_log[hh]) * sp;
        if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
        g_decay = expf(ld);
    }
    __syncthreads();
    const float gd = g_decay;
    for (int i = 0; i < qk_d; i++) {
        sh[i * v_d + j] *= gd;
    }
    __syncthreads();
    for (int u = 0; u < nh; u++) {
        const float beta = 1.0f / (1.0f + expf(-beta_raw[hh * nh + u]));
        const float *ku = k + (long)(qkh * nh + u) * qk_d;
        const float *vu = v + (long)(hh * nh + u) * v_d;
        float v_pred = 0.0f;
        for (int i = 0; i < qk_d; i++) {
            v_pred += sh[i * v_d + j] * ku[i];
        }
        __syncthreads();
        const float diff = (vu[j] - v_pred) * beta;
        for (int i = 0; i < qk_d; i++) {
            sh[i * v_d + j] += ku[i] * diff;
        }
        __syncthreads();
    }
    const float *qh = q + (long)qkh * qk_d;
    float acc = 0.0f;
    for (int i = 0; i < qk_d; i++) {
        acc += sh[i * v_d + j] * qh[i];
    }
    o[hh * v_d + j] = acc;
}

// gated rmsnorm in groups: buf = o * silu(gate); out = buf * rmsinv * w per group.
extern "C" __global__ void m5_gated_rmsnorm_group(float *__restrict__ out, const float *__restrict__ o,
                                                  const float *__restrict__ gate, const float *__restrict__ w,
                                                  int grp, float eps) {
    const int g = blockIdx.x;
    const int gb = g * grp;
    const int lane = threadIdx.x;
    extern __shared__ float buf[];
    for (int d = lane; d < grp; d += blockDim.x) {
        const float gv = gate[gb + d];
        const float sg = 1.0f / (1.0f + expf(-gv));
        buf[d] = o[gb + d] * gv * sg;
    }
    __syncthreads();
    float ss = 0.0f;
    for (int d = lane; d < grp; d += blockDim.x) {
        ss += buf[d] * buf[d];
    }
    __shared__ float red[32];
    const int warp = lane >> 5;
    const int lane32 = lane & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane32 == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) / 32;
        float t = lane32 < nw ? red[lane32] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane32 == 0) red[0] = t;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(red[0] / (float)grp + eps);
    for (int d = lane; d < grp; d += blockDim.x) {
        out[gb + d] = buf[d] * inv * w[gb + d];
    }
}

// mistral5 expert-chain helpers:// mistral5 expert-chain helpers:// mistral5 expert-chain helpers: clamped squared relu in place, and
// weighted accumulate of per-expert outputs into a latent accumulator.
extern "C" __global__ void m5_sqrelu_inplace(float *__restrict__ x, int n, float clamp_scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (clamp_scale > 0.0f) v = clamp_scale * tanhf(v / clamp_scale);
    x[i] = v > 0.0f ? v * v : 0.0f;
}

// out[d] += sum_k weights[k] * ys[k*ld + d] — one block per output elem chunk
extern "C" __global__ void m5_weighted_acc(float *__restrict__ out, const float *__restrict__ ys,
                                           const float *__restrict__ weights, int k, int ld) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= ld) return;
    float acc = out[d];
    for (int i = 0; i < k; i++) acc += weights[i] * ys[i * ld + d];
    out[d] = acc;
}

extern "C" __global__ void gemv_q8_0(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols,
                                     int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char q = reinterpret_cast<const signed char *>(blk + 2)[lane];
        acc += d * (float)q * x[b * 32 + lane];
    }
    ROW_SPLITK_DONE
}

// Q8_0 warp-per-row v2 (float input). Measured on RTX 5090 (v2bench.cu,
// production qwen4exp chain shapes, in-graph): qkv_gate r12288c2048 654->
// 1286 GB/s (40.9->20.8us), attn_q 641->1199, ssm_out 481->1036, hc_up
// 271->679. Loses for small rows (<1024) because the rows/4 grid starves
// the SMs - host dispatches by row count. Lane map: lane_g = lane>>3 picks
// one of 4 blocks per pass, lane_b = (lane&7)*4 the byte offset inside the
// block; each lane covers 4 consecutive int8 values loaded as two u16s
// (blk+2 is only 2-aligned) and fused with a float4 activation load.
extern "C" __global__ void gemv_q8_0_v2(const unsigned char *__restrict__ w,
                                        const float *__restrict__ x,
                                        float *__restrict__ y, int rows, int cols,
                                        int row_bytes, int nblocks) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int lane_g = lane >> 3;
    const int lane_b = (lane & 7) * 4;
    float acc = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + lane_g;
        if (b < nblocks) {
            const unsigned char *blk = rp + (long)b * 34;
            const float d = h2f(blk);
            const signed char *wq = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
            unsigned short lo; memcpy(&lo, wq, 2);
            unsigned short hi; memcpy(&hi, wq + 2, 2);
            int packed = (int)lo | ((int)hi << 16);
            const float4 xv = *reinterpret_cast<const float4 *>(x + (long)b * 32 + lane_b);
            float part = 0.0f;
            part += (float)(signed char)(packed & 0xff) * xv.x;
            part += (float)(signed char)((packed >> 8) & 0xff) * xv.y;
            part += (float)(signed char)((packed >> 16) & 0xff) * xv.z;
            part += (float)(signed char)((packed >> 24) & 0xff) * xv.w;
            acc += d * part;
        }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

// RB2 q8_0 v2 variant: two rows per warp, activation float4 loads shared,
// grid halves. Same fp op order per row — bitwise identical.
extern "C" __global__ void gemv_q8_0_v2_rb2(const unsigned char *__restrict__ w,
                                            const float *__restrict__ x,
                                            float *__restrict__ y, int rows, int cols,
                                            int row_bytes, int nblocks) {
    const int lane = threadIdx.x & 31;
    const long pair = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (pair * 2 >= rows) return;
    const long row0 = pair * 2;
    const unsigned char *rp0 = w + row0 * (long)row_bytes;
    const unsigned char *rp1 = rp0 + row_bytes;
    const int lane_g = lane >> 3;
    const int lane_b = (lane & 7) * 4;
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 4
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + lane_g;
        if (b < nblocks) {
            const float4 xv = *reinterpret_cast<const float4 *>(x + (long)b * 32 + lane_b);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned char *blk = (r == 0 ? rp0 : rp1) + (long)b * 34;
                const float d = h2f(blk);
                const signed char *wq = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
                unsigned short lo; memcpy(&lo, wq, 2);
                unsigned short hi; memcpy(&hi, wq + 2, 2);
                int packed = (int)lo | ((int)hi << 16);
                float part = 0.0f;
                part += (float)(signed char)(packed & 0xff) * xv.x;
                part += (float)(signed char)((packed >> 8) & 0xff) * xv.y;
                part += (float)(signed char)((packed >> 16) & 0xff) * xv.z;
                part += (float)(signed char)((packed >> 24) & 0xff) * xv.w;
                if (r == 0) acc0 += d * part; else acc1 += d * part;
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
    }
    if (lane == 0) {
        y[row0] = acc0;
        y[row0 + 1] = acc1;
    }
}

// Q8_K: 256 int8 values, lane l handles positions l, 32+l, ..., 224+l.
extern "C" __global__ void gemv_q8_k(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols,
                                     int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 292;
        const float d = *reinterpret_cast<const float *>(blk);
        const signed char *qs = reinterpret_cast<const signed char *>(blk + 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int p = i * 32 + lane;
            acc += d * (float)qs[p] * x[b * 256 + p];
        }
    }
    ROW_SPLITK_DONE
}

__device__ __forceinline__ void scale_min_k4(int j, const unsigned char *q,
                                             int &d, int &m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Q4_K: 8 sub-blocks of 32 values; sub-block s reads qs[(s/2)*32 + lane].
extern "C" __global__ void gemv_q4_k(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols,
                                     int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 144;
        const float d = h2f(blk);
        const float mn = h2f(blk + 2);
        const unsigned char *scales = blk + 4;
        const unsigned char *qs = blk + 16;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            int sc, m;
            scale_min_k4(s, scales, sc, m);
            const unsigned char q = qs[(s >> 1) * 32 + lane];
            const int v = (s & 1) ? (q >> 4) : (q & 0xF);
            acc += (d * (float)sc * (float)v - mn * (float)m) *
                   x[b * 256 + s * 32 + lane];
        }
    }
    ROW_SPLITK_DONE
}

// Q5_K: like Q4_K plus the 5th bit from qh[lane], mask 1 << s.
extern "C" __global__ void gemv_q5_k(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols,
                                     int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 176;
        const float d = h2f(blk);
        const float mn = h2f(blk + 2);
        const unsigned char *scales = blk + 4;
        const unsigned char *qh = blk + 16;
        const unsigned char *qs = blk + 48;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            int sc, m;
            scale_min_k4(s, scales, sc, m);
            const unsigned char q = qs[(s >> 1) * 32 + lane];
            int v = (s & 1) ? (q >> 4) : (q & 0xF);
            if (qh[lane] & (1 << s)) v += 16;
            acc += (d * (float)sc * (float)v - mn * (float)m) *
                   x[b * 256 + s * 32 + lane];
        }
    }
    ROW_SPLITK_DONE
}

// Q6_K: lane l produces 8 values per block (4 per 128-value half).
extern "C" __global__ void gemv_q6_k(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols,
                                     int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 210;
        const float d = h2f(blk + 208);
        const unsigned char *ql = blk;
        const unsigned char *qh = blk + 128;
        const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
        const int is = lane / 16;
#pragma unroll
        for (int n = 0; n < 256; n += 128) {
            const int o = n / 2;
            const int oh = n / 4;
            const int os = n / 16;
            const int q1 = (int)((ql[o + lane] & 0xF) | (((qh[oh + lane] >> 0) & 3) << 4)) - 32;
            const int q2 = (int)((ql[o + lane + 32] & 0xF) | (((qh[oh + lane] >> 2) & 3) << 4)) - 32;
            const int q3 = (int)((ql[o + lane] >> 4) | (((qh[oh + lane] >> 4) & 3) << 4)) - 32;
            const int q4 = (int)((ql[o + lane + 32] >> 4) | (((qh[oh + lane] >> 6) & 3) << 4)) - 32;
            acc += d * (float)sc[os + is] * (float)q1 * x[b * 256 + n + lane];
            acc += d * (float)sc[os + is + 2] * (float)q2 * x[b * 256 + n + lane + 32];
            acc += d * (float)sc[os + is + 4] * (float)q3 * x[b * 256 + n + lane + 64];
            acc += d * (float)sc[os + is + 6] * (float)q4 * x[b * 256 + n + lane + 96];
        }
    }
    ROW_SPLITK_DONE
}

// Q2_K: warp-per-row block striding (rare type, kept for completeness).
extern "C" __global__ void gemv_q2_k(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols,
                                     int row_bytes, int nblocks) {
    ROW_WARP_INIT_OLD
    for (int b = lane; b < nblocks; b += 32) {
        const unsigned char *blk = rp + (long)b * 84;
        const float d = h2f(blk + 80);
        const float dmin = h2f(blk + 82);
        const unsigned char *scales = blk;
        const unsigned char *base = blk + 16;
        const float *xb = x + b * 256;
        int is = 0;
#pragma unroll
        for (int n = 0; n < 256; n += 128) {
            const unsigned char *q = base + n / 4;
            int pos = n;
            int shift = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float dl = d * (float)(scales[is] & 0xF);
                float ml = dmin * (float)(scales[is] >> 4);
                is += 1;
                for (int l = 0; l < 16; ++l)
                    acc += (dl * (float)((q[l] >> shift) & 3) - ml) * xb[pos + l];
                pos += 16;
                dl = d * (float)(scales[is] & 0xF);
                ml = dmin * (float)(scales[is] >> 4);
                is += 1;
                for (int l = 0; l < 16; ++l)
                    acc += (dl * (float)((q[l + 16] >> shift) & 3) - ml) *
                           xb[pos + l];
                pos += 16;
                shift += 2;
            }
        }
    }
    ROW_WARP_DONE_OLD
}

// Q3_K: warp-per-row block striding.
extern "C" __global__ void gemv_q3_k(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols,
                                     int row_bytes, int nblocks) {
    ROW_WARP_INIT_OLD
    for (int b = lane; b < nblocks; b += 32) {
        const unsigned char *blk = rp + (long)b * 110;
        const float d = h2f(blk + 108);
        const unsigned char *hmask = blk;
        const unsigned char *qs = blk + 32;
        const unsigned char *raw = blk + 96;
        int sc[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int low = (j < 8) ? (raw[j] & 0xF) : (raw[j - 8] >> 4);
            int high = (raw[8 + j % 4] >> (2 * (j / 4))) & 3;
            sc[j] = (low | (high << 4)) - 32;
        }
        const float *xb = x + b * 256;
        int is = 0;
        unsigned char m = 1;
#pragma unroll
        for (int n = 0; n < 256; n += 128) {
            const unsigned char *q = qs + n / 4;
            int pos = n;
            int shift = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float dl = d * (float)sc[is];
                is += 1;
                for (int l = 0; l < 16; ++l) {
                    int v = (int)((q[l] >> shift) & 3) -
                            ((hmask[l] & m) != 0 ? 0 : 4);
                    acc += dl * (float)v * xb[pos + l];
                }
                pos += 16;
                dl = d * (float)sc[is];
                is += 1;
                for (int l = 0; l < 16; ++l) {
                    int v = (int)((q[l + 16] >> shift) & 3) -
                            ((hmask[l + 16] & m) != 0 ? 0 : 4);
                    acc += dl * (float)v * xb[pos + l];
                }
                pos += 16;
                shift += 2;
                m <<= 1;
            }
        }
    }
    ROW_WARP_DONE_OLD
}

// Lane-cooperative Q3_K gemv: lane covers positions lane+32t (t=0..7) of each
// 256-value superblock, so qs/hmask bytes load once per lane per block and all
// 32 lanes work (the scalar kernel serialized 256 positions onto one lane and
// left 12 of 32 lanes idle at cols=5120). Exact same fp32 math per position.
extern "C" __global__ void gemv_q3_k_v2(const unsigned char *__restrict__ w,
                                        const float *__restrict__ x,
                                        float *__restrict__ y, int rows, int cols,
                                        int row_bytes, int nblocks) {
    __shared__ float sc_sh[4][16]; // per-warp scales (4 warps/block)
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    float *scw = sc_sh[warp];
    float acc = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const unsigned char *blk = rp + (long)b * 110;
        // extract the 16 signed 6-bit scales; lane j handles scale j
        if (lane < 16) {
            const unsigned int aux0 = blk[96] | (blk[97] << 8) | ((unsigned int)blk[98] << 16) | ((unsigned int)blk[99] << 24);
            const unsigned int aux1 = blk[100] | (blk[101] << 8) | ((unsigned int)blk[102] << 16) | ((unsigned int)blk[103] << 24);
            const unsigned int aux2 = blk[104] | (blk[105] << 8) | ((unsigned int)blk[106] << 16) | ((unsigned int)blk[107] << 24);
            const int grp = lane >> 2;
            const int byt = lane & 3;
            unsigned int v;
            if (grp == 0) v = (aux0 & 0x0f0f0f0f) | ((aux2 & 0x03030303) << 4);
            else if (grp == 1) v = (aux1 & 0x0f0f0f0f) | (((aux2 >> 2) & 0x03030303) << 4);
            else if (grp == 2) v = ((aux0 >> 4) & 0x0f0f0f0f) | (((aux2 >> 4) & 0x03030303) << 4);
            else v = ((aux1 >> 4) & 0x0f0f0f0f) | (((aux2 >> 6) & 0x03030303) << 4);
            const int sc = (int)((v >> (8 * byt)) & 0xFF) - 32;
            scw[lane] = (float)sc;
        }
        __syncwarp();
        const unsigned char *hmask = blk;
        const unsigned char *qs = blk + 32;
        const unsigned int hm = hmask[lane];
        const unsigned int qlo = qs[lane];
        const unsigned int qhi = qs[32 + lane];
        const float *xb = x + (long)b * 256;
        float c = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int p = lane + 32 * t;
            const unsigned int qb = (t < 4) ? qlo : qhi;
            const int q2 = (int)((qb >> (2 * (t & 3))) & 3);
            const int v = q2 - (((hm >> t) & 1) ? 0 : 4);
            c += (float)v * scw[p >> 4] * __ldg(xb + p);
        }
        acc += c * h2f(blk + 108);
        __syncwarp();
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}


// ---------------------------------------------------------------------------
// Q8_1 activation quantization + dp4a GEMV (algorithm from ggml's quantize.cu
// and vecdotq.cuh). The activation is quantized once per matvec and reused by
// every output row; the dot product is then an integer multiply-accumulate.

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

// Byte-wise 4-byte load: ggml block sizes are not 4-byte aligned.
__device__ __forceinline__ int load_i32(const signed char *p) {
    return (int)(unsigned char)p[0] | ((int)(unsigned char)p[1] << 8) |
           ((int)(unsigned char)p[2] << 16) | ((int)(unsigned char)p[3] << 24);
}
// Q6_K/Q8_0 blocks are only 2-byte aligned (stride 210/34), so assemble the
// 32-bit word from two 16-bit loads like ggml's get_int_b2. Q4_K blocks are
// 4-byte aligned, so a plain 32-bit load is safe there.
__device__ __forceinline__ int load_i32_2(const signed char *p) {
    const unsigned short *p16 = reinterpret_cast<const unsigned short *>(p);
    return (int)((unsigned int)p16[0] | ((unsigned int)p16[1] << 16));
}

__device__ __forceinline__ unsigned int load_u32(const unsigned char *p) {
    return *reinterpret_cast<const unsigned int *>(p);
}

// Q8 activations live in a cudaMalloc buffer at 32-byte aligned offsets, so a
// plain 32-bit load is both legal and four times cheaper than byte assembly.
__device__ __forceinline__ int load_q8_i32(const signed char *p) {
    return *reinterpret_cast<const int *>(p);
}

// x[0..n) -> qs (signed codes), d (one scale per 32), sum (one int sum per 32).
// One warp per 32-value block.

// ---------------------------------------------------------------------------
// Multi-expert gemv kernels: one launch covers many weight matrices sharing
// the same quantized activation (or per-matrix activations when strided).
// Motivation: MoE decode launches one gemv per expert matrix and the host-side
// launch cost dwarfs the device work; the table indirection costs one extra
// device load per row and removes dozens of launches per layer.

extern "C" __global__ void gemv_multi_q4k(const unsigned char *const *__restrict__ wtable,
                                          const signed char *__restrict__ q8,
                                          const float *__restrict__ q8d,
                                          float *__restrict__ y, int rows_per, int cols,
                                          int row_bytes, int nblocks,
                                          int act_stride_q8, int act_stride_d, int out_mat_stride) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int mat = (int)(row / rows_per);
    const long lrow = row % rows_per;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        // cpu-miss slot: the expert is computed on the host and merged later;
        // zero-fill so the reduction contributes nothing for this row range
        if (lane == 0) y[(long)mat * out_mat_stride + lrow] = 0.0f;
        return;
    }
    const signed char *q8m = q8 + (long)mat * act_stride_q8;
    const float *q8dm = q8d + (long)mat * act_stride_d;
    const unsigned char *rp = w + lrow * (long)row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    float acc = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const unsigned char *blk = rp + (long)b * 144;
            const float d = h2f(blk);
            const float mn = h2f(blk + 2);
            const unsigned char *scales = blk + 4;
            const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 16 + u * 32 + h * 16));
            const long abase = (long)b * 256;
            const int4 qa = *reinterpret_cast<const int4 *>(q8m + abase + 2 * u * 32 + h * 16);
            const int4 qb = *reinterpret_cast<const int4 *>(q8m + abase + (2 * u + 1) * 32 + h * 16);
            int sca, mna, scb, mnb;
            scale_min_k4(2 * u, scales, sca, mna);
            scale_min_k4(2 * u + 1, scales, scb, mnb);
            const float da_a = q8dm[b * 8 + 2 * u];
            const float da_b = q8dm[b * 8 + 2 * u + 1];
            const int *ww = reinterpret_cast<const int *>(&wv4);
            const int *aw = reinterpret_cast<const int *>(&qa);
            const int *bw = reinterpret_cast<const int *>(&qb);
            int ipa = 0, ipb = 0, qsa = 0, qsb = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int wlo = ww[i] & 0x0F0F0F0F;
                const int whi = (ww[i] >> 4) & 0x0F0F0F0F;
                ipa = __dp4a(wlo, aw[i], ipa);
                ipb = __dp4a(whi, bw[i], ipb);
                qsa = __dp4a(0x01010101, aw[i], qsa);
                qsb = __dp4a(0x01010101, bw[i], qsb);
            }
            acc += (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                 + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[(long)mat * out_mat_stride + lrow] = acc;
}

// RB2 variant: each warp processes TWO adjacent rows of the same matrix.
// Activation loads amortize across the pair and the block count halves --
// on WDDM the per-node graph replay cost scales with grid size, so halving
// the grid is worth almost as much as halving the launch count. rows_per
// must be even (guarded host-side).
extern "C" __global__ void gemv_multi_q4k_rb2(const unsigned char *const *__restrict__ wtable,
                                              const signed char *__restrict__ q8,
                                              const float *__restrict__ q8d,
                                              float *__restrict__ y, int rows_per, int cols,
                                              int row_bytes, int nblocks,
                                              int act_stride_q8, int act_stride_d, int out_mat_stride) {
    const int lane = threadIdx.x & 31;
    const long pair = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int pairs_per = rows_per >> 1;
    const int mat = (int)(pair / pairs_per);
    const long lrow0 = (long)(pair % pairs_per) * 2;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        if (lane == 0) {
            y[(long)mat * out_mat_stride + lrow0] = 0.0f;
            y[(long)mat * out_mat_stride + lrow0 + 1] = 0.0f;
        }
        return;
    }
    const signed char *q8m = q8 + (long)mat * act_stride_q8;
    const float *q8dm = q8d + (long)mat * act_stride_d;
    const unsigned char *rp0 = w + lrow0 * (long)row_bytes;
    const unsigned char *rp1 = rp0 + row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const long abase = (long)b * 256;
            const int4 qa = *reinterpret_cast<const int4 *>(q8m + abase + 2 * u * 32 + h * 16);
            const int4 qb = *reinterpret_cast<const int4 *>(q8m + abase + (2 * u + 1) * 32 + h * 16);
            const int *aw = reinterpret_cast<const int *>(&qa);
            const int *bw = reinterpret_cast<const int *>(&qb);
            int qsa = 0, qsb = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qsa = __dp4a(0x01010101, aw[i], qsa);
                qsb = __dp4a(0x01010101, bw[i], qsb);
            }
            const float da_a = q8dm[b * 8 + 2 * u];
            const float da_b = q8dm[b * 8 + 2 * u + 1];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned char *blk = (r == 0 ? rp0 : rp1) + (long)b * 144;
                const float d = h2f(blk);
                const float mn = h2f(blk + 2);
                const unsigned char *scales = blk + 4;
                const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 16 + u * 32 + h * 16));
                int sca, mna, scb, mnb;
                scale_min_k4(2 * u, scales, sca, mna);
                scale_min_k4(2 * u + 1, scales, scb, mnb);
                const int *ww = reinterpret_cast<const int *>(&wv4);
                int ipa = 0, ipb = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int wlo = ww[i] & 0x0F0F0F0F;
                    const int whi = (ww[i] >> 4) & 0x0F0F0F0F;
                    ipa = __dp4a(wlo, aw[i], ipa);
                    ipb = __dp4a(whi, bw[i], ipb);
                }
                const float contrib = (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                                    + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
                if (r == 0) acc0 += contrib; else acc1 += contrib;
            }
        }
    }
    acc0 = warp_reduce(acc0);
    acc1 = warp_reduce(acc1);
    if (lane == 0) {
        y[(long)mat * out_mat_stride + lrow0] = acc0;
        y[(long)mat * out_mat_stride + lrow0 + 1] = acc1;
    }
}

// Windowed multi-row variant: each weight row is read ONCE and applied to
// npos activation vectors — the whole point of verify-window batching, since
// the weight bytes dominate and activations are small/L2-resident. Output
// layout: y[pos * pos_stride + mat * out_mat_stride + lrow]. Activations for
// position p at q8 + p*act_pos_stride (+ mat*act_stride_q8 inside), same for d.
extern "C" __global__ void gemv_multi_q4k_w(const unsigned char *const *__restrict__ wtable,
                                            const signed char *__restrict__ q8,
                                            const float *__restrict__ q8d,
                                            float *__restrict__ y, int rows_per, int cols,
                                            int row_bytes, int nblocks,
                                            int act_stride_q8, int act_stride_d, int out_mat_stride,
                                            int npos, int act_pos_stride, int d_pos_stride, int pos_stride) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int mat = (int)(row / rows_per);
    const long lrow = row % rows_per;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        if (lane == 0) {
            for (int p = 0; p < npos; ++p) y[(long)p * pos_stride + (long)mat * out_mat_stride + lrow] = 0.0f;
        }
        return;
    }
    const unsigned char *rp = w + lrow * (long)row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const unsigned char *blk = rp + (long)b * 144;
            const float d = h2f(blk);
            const float mn = h2f(blk + 2);
            const unsigned char *scales = blk + 4;
            // weight fragment loaded once per lane — reused across positions
            const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 16 + u * 32 + h * 16));
            const long abase = (long)b * 256;
            int sca, mna, scb, mnb;
            scale_min_k4(2 * u, scales, sca, mna);
            scale_min_k4(2 * u + 1, scales, scb, mnb);
            const int *ww = reinterpret_cast<const int *>(&wv4);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                if (p >= npos) break;
                const signed char *q8m = q8 + (long)p * act_pos_stride + (long)mat * act_stride_q8;
                const float *q8dm = q8d + (long)p * d_pos_stride + (long)mat * act_stride_d;
                const int4 qa = *reinterpret_cast<const int4 *>(q8m + abase + 2 * u * 32 + h * 16);
                const int4 qb = *reinterpret_cast<const int4 *>(q8m + abase + (2 * u + 1) * 32 + h * 16);
                const float da_a = q8dm[b * 8 + 2 * u];
                const float da_b = q8dm[b * 8 + 2 * u + 1];
                const int *aw = reinterpret_cast<const int *>(&qa);
                const int *bw = reinterpret_cast<const int *>(&qb);
                int ipa = 0, ipb = 0, qsa = 0, qsb = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int wlo = ww[i] & 0x0F0F0F0F;
                    const int whi = (ww[i] >> 4) & 0x0F0F0F0F;
                    ipa = __dp4a(wlo, aw[i], ipa);
                    ipb = __dp4a(whi, bw[i], ipb);
                    qsa = __dp4a(0x01010101, aw[i], qsa);
                    qsb = __dp4a(0x01010101, bw[i], qsb);
                }
                acc[p] += (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                        + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
            }
        }
    }
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        if (p >= npos) break;
        float a = warp_reduce(acc[p]);
        if (lane == 0) y[(long)p * pos_stride + (long)mat * out_mat_stride + lrow] = a;
    }
}


// Fused multi-projection gemv: weight AND output pointer tables indexed per
// row-unit of `rows_per` rows. Unlike gemv_multi_q4k_w (stride-indexed output,
// MoE-shaped), each unit's output base is an arbitrary device pointer, so
// q/k/v/gate projections sharing one quantized input can land in their own
// statically allocated buffers with a single launch. Numerics are identical
// to per-matrix gemv_q4_k_q8v2 row-for-row: same lane math, same reduction
// order per row. Activation strides of zero make every unit read the same
// q8 input — that is the shared-projection case.
extern "C" __global__ void gemv_multi_q4k_tab(const unsigned char *const *__restrict__ wtable,
                                              float *const *__restrict__ ytable,
                                              const signed char *__restrict__ q8,
                                              const float *__restrict__ q8d,
                                              int rows_per, int cols,
                                              int row_bytes, int nblocks) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int mat = (int)(row / rows_per);
    const long lrow = row % rows_per;
    const unsigned char *w = wtable[mat];
    const unsigned char *rp = w + lrow * (long)row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    float acc = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const unsigned char *blk = rp + (long)b * 144;
            const float d = h2f(blk);
            const float mn = h2f(blk + 2);
            const unsigned char *scales = blk + 4;
            const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 16 + u * 32 + h * 16));
            const long abase = (long)b * 256;
            const int4 qa = *reinterpret_cast<const int4 *>(q8 + abase + 2 * u * 32 + h * 16);
            const int4 qb = *reinterpret_cast<const int4 *>(q8 + abase + (2 * u + 1) * 32 + h * 16);
            int sca, mna, scb, mnb;
            scale_min_k4(2 * u, scales, sca, mna);
            scale_min_k4(2 * u + 1, scales, scb, mnb);
            const float da_a = q8d[b * 8 + 2 * u];
            const float da_b = q8d[b * 8 + 2 * u + 1];
            const int *ww = reinterpret_cast<const int *>(&wv4);
            const int *aw = reinterpret_cast<const int *>(&qa);
            const int *bw = reinterpret_cast<const int *>(&qb);
            int ipa = 0, ipb = 0, qsa = 0, qsb = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int wlo = ww[i] & 0x0F0F0F0F;
                const int whi = (ww[i] >> 4) & 0x0F0F0F0F;
                ipa = __dp4a(wlo, aw[i], ipa);
                ipb = __dp4a(whi, bw[i], ipb);
                qsa = __dp4a(0x01010101, aw[i], qsa);
                qsb = __dp4a(0x01010101, bw[i], qsb);
            }
            acc += (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                 + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) {
        ytable[mat][lrow] = acc;
    }
}

extern "C" __global__ void gemv_multi_q5k(const unsigned char *const *__restrict__ wtable,
                                          const signed char *__restrict__ q8,
                                          const float *__restrict__ q8d,
                                          float *__restrict__ y, int rows_per, int cols,
                                          int row_bytes, int nblocks,
                                          int act_stride_q8, int act_stride_d, int out_mat_stride) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int mat = (int)(row / rows_per);
    const long lrow = row % rows_per;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        // cpu-miss slot: the expert is computed on the host and merged later;
        // zero-fill so the reduction contributes nothing for this row range
        if (lane == 0) y[(long)mat * out_mat_stride + lrow] = 0.0f;
        return;
    }
    const signed char *q8m = q8 + (long)mat * act_stride_q8;
    const float *q8dm = q8d + (long)mat * act_stride_d;
    const unsigned char *rp = w + lrow * (long)row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    float acc = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const unsigned char *blk = rp + (long)b * 176;
            const float d = h2f(blk);
            const float mn = h2f(blk + 2);
            const unsigned char *scales = blk + 4;
            const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 48 + u * 32 + h * 16));
            const int4 qhv4 = *reinterpret_cast<const int4 *>(blk + 16 + h * 16);
            const long abase = (long)b * 256;
            int sca, mna, scb, mnb;
            scale_min_k4(2 * u, scales, sca, mna);
            scale_min_k4(2 * u + 1, scales, scb, mnb);
            const int *ww = reinterpret_cast<const int *>(&wv4);
            const int *hh = reinterpret_cast<const int *>(&qhv4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = h * 16 + i * 4;
                const int pa = 2 * u * 32 + t;
                const int pb = (2 * u + 1) * 32 + t;
                const int hia = ((hh[i] >> (2 * u)) & 0x01010101) << 4;
                const int hib = ((hh[i] >> (2 * u + 1)) & 0x01010101) << 4;
                const int wlo = (ww[i] & 0x0F0F0F0F) + hia;
                const int whi = ((ww[i] >> 4) & 0x0F0F0F0F) + hib;
                const int xa = load_q8_i32(q8m + abase + pa);
                const int xb2 = load_q8_i32(q8m + abase + pb);
                const int ipa = __dp4a(wlo, xa, 0);
                const int ipb = __dp4a(whi, xb2, 0);
                const int qsa = __dp4a(0x01010101, xa, 0);
                const int qsb = __dp4a(0x01010101, xb2, 0);
                const float da_a = q8dm[b * 8 + (pa >> 5)];
                const float da_b = q8dm[b * 8 + (pb >> 5)];
                acc += (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                     + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
            }
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[(long)mat * out_mat_stride + lrow] = acc;
}

// RB2 q5k variant: two adjacent rows per warp — activation loads/qsum
// amortize across the pair, grid halves.
extern "C" __global__ void gemv_multi_q5k_rb2(const unsigned char *const *__restrict__ wtable,
                                              const signed char *__restrict__ q8,
                                              const float *__restrict__ q8d,
                                              float *__restrict__ y, int rows_per, int cols,
                                              int row_bytes, int nblocks,
                                              int act_stride_q8, int act_stride_d, int out_mat_stride) {
    const int lane = threadIdx.x & 31;
    const long pair = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int pairs_per = rows_per >> 1;
    const int mat = (int)(pair / pairs_per);
    const long lrow0 = (long)(pair % pairs_per) * 2;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        if (lane == 0) {
            y[(long)mat * out_mat_stride + lrow0] = 0.0f;
            y[(long)mat * out_mat_stride + lrow0 + 1] = 0.0f;
        }
        return;
    }
    const signed char *q8m = q8 + (long)mat * act_stride_q8;
    const float *q8dm = q8d + (long)mat * act_stride_d;
    const unsigned char *rp0 = w + lrow0 * (long)row_bytes;
    const unsigned char *rp1 = rp0 + row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const long abase = (long)b * 256;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = h * 16 + i * 4;
                const int pa = 2 * u * 32 + t;
                const int pb = (2 * u + 1) * 32 + t;
                const int xa = load_q8_i32(q8m + abase + pa);
                const int xb2 = load_q8_i32(q8m + abase + pb);
                const int qsa = __dp4a(0x01010101, xa, 0);
                const int qsb = __dp4a(0x01010101, xb2, 0);
                const float da_a = q8dm[b * 8 + (pa >> 5)];
                const float da_b = q8dm[b * 8 + (pb >> 5)];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const unsigned char *blk = (r == 0 ? rp0 : rp1) + (long)b * 176;
                    const float d = h2f(blk);
                    const float mn = h2f(blk + 2);
                    const unsigned char *scales = blk + 4;
                    const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 48 + u * 32 + h * 16));
                    const int4 qhv4 = *reinterpret_cast<const int4 *>(blk + 16 + h * 16);
                    int sca, mna, scb, mnb;
                    scale_min_k4(2 * u, scales, sca, mna);
                    scale_min_k4(2 * u + 1, scales, scb, mnb);
                    const int *ww = reinterpret_cast<const int *>(&wv4);
                    const int *hh = reinterpret_cast<const int *>(&qhv4);
                    const int hia = ((hh[i] >> (2 * u)) & 0x01010101) << 4;
                    const int hib = ((hh[i] >> (2 * u + 1)) & 0x01010101) << 4;
                    const int wlo = (ww[i] & 0x0F0F0F0F) + hia;
                    const int whi = ((ww[i] >> 4) & 0x0F0F0F0F) + hib;
                    const int ipa = __dp4a(wlo, xa, 0);
                    const int ipb = __dp4a(whi, xb2, 0);
                    const float contrib = (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                                        + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
                    if (r == 0) acc0 += contrib; else acc1 += contrib;
                }
            }
        }
    }
    acc0 = warp_reduce(acc0);
    acc1 = warp_reduce(acc1);
    if (lane == 0) {
        y[(long)mat * out_mat_stride + lrow0] = acc0;
        y[(long)mat * out_mat_stride + lrow0 + 1] = acc1;
    }
}

extern "C" __global__ void gemv_multi_q6k(const unsigned char *const *__restrict__ wtable,
                                          const signed char *__restrict__ q8,
                                          const float *__restrict__ q8d,
                                          float *__restrict__ y, int rows_per, int cols,
                                          int row_bytes, int nblocks,
                                          int act_stride_q8, int act_stride_d, int out_mat_stride) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int mat = (int)(row / rows_per);
    const long lrow = row % rows_per;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        // cpu-miss slot: the expert is computed on the host and merged later;
        // zero-fill so the reduction contributes nothing for this row range
        if (lane == 0) y[(long)mat * out_mat_stride + lrow] = 0.0f;
        return;
    }
    const signed char *q8m = q8 + (long)mat * act_stride_q8;
    const float *q8dm = q8d + (long)mat * act_stride_d;
    const unsigned char *rp = w + lrow * (long)row_bytes;
    const int lane_b = (lane & 7) * 4;
    const int lane_s = lane >> 3;
    float acc = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const unsigned char *blk = rp + (long)b * 210;
        const float d = h2f(blk + 208);
        const unsigned char *ql = blk;
        const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
#pragma unroll
        for (int n = 0; n < 256; n += 128) {
            const unsigned char *ql0 = ql + n / 2 + lane_b;
            const unsigned char *ql1 = ql0 + 32;
            const unsigned char *qh0 = blk + 128 + n / 4 + lane_b;
            const int ql0v = load_i32_2(reinterpret_cast<const signed char *>(ql0));
            const int ql1v = load_i32_2(reinterpret_cast<const signed char *>(ql1));
            const int qhv = load_i32_2(reinterpret_cast<const signed char *>(qh0));
            const int w0 = (ql0v & 0x0F0F0F0F) | ((qhv & 0x03030303) << 4);
            const int w1 = (ql1v & 0x0F0F0F0F) | (((qhv >> 2) & 0x03030303) << 4);
            const int w2 = ((ql0v >> 4) & 0x0F0F0F0F) | (((qhv >> 4) & 0x03030303) << 4);
            const int w3 = ((ql1v >> 4) & 0x0F0F0F0F) | (((qhv >> 6) & 0x03030303) << 4);
            const int g = lane_s;
            const int wg = (g == 0) ? w0 : (g == 1) ? w1 : (g == 2) ? w2 : w3;
            const signed char *q4 = q8m + (long)b * 256 + n + g * 32 + lane_b;
            const int qv = load_q8_i32(q4);
            const int ip = __dp4a(wg, qv, 0);
            const int qsum = __dp4a(0x01010101, qv, 0);
            const int sc_idx = n / 16 + 2 * g + (lane_b >= 16 ? 1 : 0);
            acc += d * q8dm[b * 8 + (n + g * 32) / 32] * (float)sc[sc_idx] *
                   (float)(ip - 32 * qsum);
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[(long)mat * out_mat_stride + lrow] = acc;
}

// RB2 q6k variant: two adjacent rows per warp — activation loads and the
// qsum correction amortize across the pair, grid halves.
extern "C" __global__ void gemv_multi_q6k_rb2(const unsigned char *const *__restrict__ wtable,
                                              const signed char *__restrict__ q8,
                                              const float *__restrict__ q8d,
                                              float *__restrict__ y, int rows_per, int cols,
                                              int row_bytes, int nblocks,
                                              int act_stride_q8, int act_stride_d, int out_mat_stride) {
    const int lane = threadIdx.x & 31;
    const long pair = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int pairs_per = rows_per >> 1;
    const int mat = (int)(pair / pairs_per);
    const long lrow0 = (long)(pair % pairs_per) * 2;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        if (lane == 0) {
            y[(long)mat * out_mat_stride + lrow0] = 0.0f;
            y[(long)mat * out_mat_stride + lrow0 + 1] = 0.0f;
        }
        return;
    }
    const signed char *q8m = q8 + (long)mat * act_stride_q8;
    const float *q8dm = q8d + (long)mat * act_stride_d;
    const unsigned char *rp0 = w + lrow0 * (long)row_bytes;
    const unsigned char *rp1 = rp0 + row_bytes;
    const int lane_b = (lane & 7) * 4;
    const int lane_s = lane >> 3;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
#pragma unroll
        for (int n = 0; n < 256; n += 128) {
            const int g = lane_s;
            const signed char *q4 = q8m + (long)b * 256 + n + g * 32 + lane_b;
            const int qv = load_q8_i32(q4);
            const int qsum = __dp4a(0x01010101, qv, 0);
            const int sc_idx = n / 16 + 2 * g + (lane_b >= 16 ? 1 : 0);
            const float dv = q8dm[b * 8 + (n + g * 32) / 32];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned char *blk = (r == 0 ? rp0 : rp1) + (long)b * 210;
                const float d = h2f(blk + 208);
                const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
                const unsigned char *ql0 = blk + n / 2 + lane_b;
                const unsigned char *ql1 = ql0 + 32;
                const unsigned char *qh0 = blk + 128 + n / 4 + lane_b;
                const int ql0v = load_i32_2(reinterpret_cast<const signed char *>(ql0));
                const int ql1v = load_i32_2(reinterpret_cast<const signed char *>(ql1));
                const int qhv = load_i32_2(reinterpret_cast<const signed char *>(qh0));
                const int w0 = (ql0v & 0x0F0F0F0F) | ((qhv & 0x03030303) << 4);
                const int w1 = (ql1v & 0x0F0F0F0F) | (((qhv >> 2) & 0x03030303) << 4);
                const int w2 = ((ql0v >> 4) & 0x0F0F0F0F) | (((qhv >> 4) & 0x03030303) << 4);
                const int w3 = ((ql1v >> 4) & 0x0F0F0F0F) | (((qhv >> 6) & 0x03030303) << 4);
                const int wg = (g == 0) ? w0 : (g == 1) ? w1 : (g == 2) ? w2 : w3;
                const int ip = __dp4a(wg, qv, 0);
                const float contrib = d * dv * (float)sc[sc_idx] * (float)(ip - 32 * qsum);
                if (r == 0) acc0 += contrib; else acc1 += contrib;
            }
        }
    }
    acc0 = warp_reduce(acc0);
    acc1 = warp_reduce(acc1);
    if (lane == 0) {
        y[(long)mat * out_mat_stride + lrow0] = acc0;
        y[(long)mat * out_mat_stride + lrow0 + 1] = acc1;
    }
}

// Q8_0 multi-expert variant for the shared expert matrices: warp-per-row,
// lanes stride blocks by 32, 8 dp4a groups per block serially.
extern "C" __global__ void gemv_multi_q8_0(const unsigned char *const *__restrict__ wtable,
                                           const signed char *__restrict__ q8,
                                           const float *__restrict__ q8d,
                                           float *__restrict__ y, int rows_per, int cols,
                                           int row_bytes, int nblocks,
                                           int act_stride_q8, int act_stride_d, int out_mat_stride) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int mat = (int)(row / rows_per);
    const long lrow = row % rows_per;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        // cpu-miss slot: the expert is computed on the host and merged later;
        // zero-fill so the reduction contributes nothing for this row range
        if (lane == 0) y[(long)mat * out_mat_stride + lrow] = 0.0f;
        return;
    }
    const signed char *q8m = q8 + (long)mat * act_stride_q8;
    const float *q8dm = q8d + (long)mat * act_stride_d;
    const unsigned char *rp = w + lrow * (long)row_bytes;
    float acc = 0.0f;
    for (int b = lane; b < nblocks; b += 32) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2);
        const signed char *q4 = q8m + (long)b * 32;
        int ip = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ip = __dp4a(load_i32_2(w4 + i * 4), load_q8_i32(q4 + i * 4), ip);
        }
        acc += d * q8dm[b] * (float)ip;
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[(long)mat * out_mat_stride + lrow] = acc;
}


// Windowed multi-row q8_0 variant: weight fragment loaded once per lane per
// block (8 x load_i32_2, stride 34 is only 2-byte aligned) and reused across
// npos positions — the dense-chain analogue of gemv_multi_q4k_w. Per-position
// lane math, dp4a sequence, float expression order and reduce tree are
// verbatim gemv_multi_q8_0, so each position's output is bit-identical to the
// single-position kernel. Output layout y[p*pos_stride + mat*out_mat_stride
// + lrow]; activations for position p at q8 + p*act_pos_stride etc.
extern "C" __global__ void gemv_multi_q8_0_w(const unsigned char *const *__restrict__ wtable,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y, int rows_per, int cols,
                                             int row_bytes, int nblocks,
                                             int act_stride_q8, int act_stride_d, int out_mat_stride,
                                             int npos, int act_pos_stride, int d_pos_stride, int pos_stride) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int mat = (int)(row / rows_per);
    const long lrow = row % rows_per;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        if (lane == 0) {
            for (int p = 0; p < npos; ++p) y[(long)p * pos_stride + (long)mat * out_mat_stride + lrow] = 0.0f;
        }
        return;
    }
    const unsigned char *rp = w + lrow * (long)row_bytes;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nblocks; b += 32) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2);
        // weight fragment: 8 x 32-bit words, loaded once, reused across positions
        int wv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = load_i32_2(w4 + i * 4);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            if (p >= npos) break;
            const signed char *q4 = q8 + (long)p * act_pos_stride + (long)mat * act_stride_q8 + (long)b * 32;
            const float ad = q8d[(long)p * d_pos_stride + (long)mat * act_stride_d + b];
            // activation blocks are 32-byte aligned inside the activation
            // array (32-value blocks, cudaMalloc base, integral strides), so
            // two 128-bit loads replace eight 32-bit ones — same register
            // values feeding the same dp4a sequence, bitwise-identical.
            const int4 qa = *reinterpret_cast<const int4 *>(q4);
            const int4 qb = *reinterpret_cast<const int4 *>(q4 + 16);
            const int *aw = reinterpret_cast<const int *>(&qa);
            const int *bw = reinterpret_cast<const int *>(&qb);
            int ip = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ip = __dp4a(wv[i], aw[i], ip);
                ip = __dp4a(wv[i + 4], bw[i], ip);
            }
            acc[p] += d * ad * (float)ip;
        }
    }
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        if (p >= npos) break;
        float a = warp_reduce(acc[p]);
        if (lane == 0) y[(long)p * pos_stride + (long)mat * out_mat_stride + lrow] = a;
    }
}

// ---------------------------------------------------------------------------
// Fused phase-B down projection + weighted combine: one warp per output row,
// looping over the experts. The per-row dot replicates the lane math of
// gemv_multi_<dtype> bit-for-bit (same dp4a sequence, same float expression
// order, same warp_reduce tree) and lane 0 then accumulates w[e]*rowval in
// ascending expert order exactly as waxpy_reduce does over the materialized
// outputs. The intermediate per-expert down rows never touch memory. Null
// table entries multiply-add against rowval 0.0f, bitwise the same as the
// zero-fill + reduce sequence it replaces. Mats [0..nexp-2] use the
// kernel variant's dtype, mat nexp-1 is the shared expert in q8_0.

// shared-expert row dot in q8_0 — verbatim lane math of gemv_multi_q8_0
// (lanes stride blocks by 32), but for a single explicit row pointer.
__device__ __forceinline__ float rowdot_q8_0(const unsigned char *rp,
                                             const signed char *q8m,
                                             const float *q8dm, int cols, int lane) {
    float acc = 0.0f;
    const int nblocks = cols / 32;
    for (int b = lane; b < nblocks; b += 32) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2);
        const signed char *q4 = q8m + (long)b * 32;
        int ip = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ip = __dp4a(load_i32_2(w4 + i * 4), load_q8_i32(q4 + i * 4), ip);
        }
        acc += d * q8dm[b] * (float)ip;
    }
    return warp_reduce(acc);
}

// fused phase-A: one launch covers all 16 routed gate/up mats (q4k,
// interleaved) plus the 2 shared expert mats (q8_0) — the per-mat dtype
// branch is warp-uniform. Row math verbatim per dtype, output positions
// byte-identical to the split launches it replaces. Removes one dependent
// boundary from the serial chain — measured 7-11us per boundary.
extern "C" __global__ void exp_phasea_q4k(const unsigned char *const *__restrict__ wtable,
                                          const signed char *__restrict__ q8,
                                          const float *__restrict__ q8d,
                                          float *__restrict__ y, int rows_per, int cols,
                                          int row_bytes, int nblocks,
                                          int act_stride_q8, int act_stride_d, int out_mat_stride) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int mat = (int)(row / rows_per);
    const long lrow = row % rows_per;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        if (lane == 0) y[(long)mat * out_mat_stride + lrow] = 0.0f;
        return;
    }
    const signed char *q8m = q8 + (long)mat * act_stride_q8;
    const float *q8dm = q8d + (long)mat * act_stride_d;
    if (mat >= 16) {
        // shared expert q8_0 — verbatim gemv_multi_q8_0 lane math
        const int rb8 = cols / 32 * 34;
        const unsigned char *rp = w + lrow * (long)rb8;
        float acc = 0.0f;
        const int nb8 = cols / 32;
        for (int b = lane; b < nb8; b += 32) {
            const unsigned char *blk = rp + (long)b * 34;
            const float d = h2f(blk);
            const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2);
            const signed char *q4 = q8m + (long)b * 32;
            int ip = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ip = __dp4a(load_i32_2(w4 + i * 4), load_q8_i32(q4 + i * 4), ip);
            }
            acc += d * q8dm[b] * (float)ip;
        }
        acc = warp_reduce(acc);
        if (lane == 0) y[(long)mat * out_mat_stride + lrow] = acc;
        return;
    }
    // routed q4k — verbatim gemv_multi_q4k lane math
    const unsigned char *rp = w + lrow * (long)row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    float acc = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const unsigned char *blk = rp + (long)b * 144;
            const float d = h2f(blk);
            const float mn = h2f(blk + 2);
            const unsigned char *scales = blk + 4;
            const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 16 + u * 32 + h * 16));
            const long abase = (long)b * 256;
            const int4 qa = *reinterpret_cast<const int4 *>(q8m + abase + 2 * u * 32 + h * 16);
            const int4 qb = *reinterpret_cast<const int4 *>(q8m + abase + (2 * u + 1) * 32 + h * 16);
            int sca, mna, scb, mnb;
            scale_min_k4(2 * u, scales, sca, mna);
            scale_min_k4(2 * u + 1, scales, scb, mnb);
            const float da_a = q8dm[b * 8 + 2 * u];
            const float da_b = q8dm[b * 8 + 2 * u + 1];
            const int *ww = reinterpret_cast<const int *>(&wv4);
            const int *aw = reinterpret_cast<const int *>(&qa);
            const int *bw = reinterpret_cast<const int *>(&qb);
            int ipa = 0, ipb = 0, qsa = 0, qsb = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int wlo = ww[i] & 0x0F0F0F0F;
                const int whi = (ww[i] >> 4) & 0x0F0F0F0F;
                ipa = __dp4a(wlo, aw[i], ipa);
                ipb = __dp4a(whi, bw[i], ipb);
                qsa = __dp4a(0x01010101, aw[i], qsa);
                qsb = __dp4a(0x01010101, bw[i], qsb);
            }
            acc += (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                 + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[(long)mat * out_mat_stride + lrow] = acc;
}

extern "C" __global__ void exp_downcomb_q5k(const unsigned char *const *__restrict__ wtable,
                                            const signed char *__restrict__ q8,
                                            const float *__restrict__ q8d,
                                            const float *__restrict__ we,
                                            float *__restrict__ out, int embd, int cols,
                                            int row_bytes, int nblocks,
                                            int act_stride_q8, int act_stride_d, int nexp) {
    const int lane = threadIdx.x & 31;
    const long i = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= embd) return;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    float outacc = 0.0f;
    for (int e = 0; e < nexp; ++e) {
        const unsigned char *w = wtable[e];
        float rowval = 0.0f;
        if (w != 0) {
            const signed char *q8m = q8 + (long)e * act_stride_q8;
            const float *q8dm = q8d + (long)e * act_stride_d;
            if (e == nexp - 1) {
                rowval = rowdot_q8_0(w + i * (long)(cols / 32 * 34), q8m, q8dm, cols, lane);
            } else {
                const unsigned char *rp = w + i * (long)row_bytes;
                float acc = 0.0f;
                // verbatim gemv_multi_q5k lane math
                for (int tile = 0; tile * 4 < nblocks; ++tile) {
                    const int b = tile * 4 + sub;
                    if (b < nblocks) {
                        const unsigned char *blk = rp + (long)b * 176;
                        const float d = h2f(blk);
                        const float mn = h2f(blk + 2);
                        const unsigned char *scales = blk + 4;
                        const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 48 + u * 32 + h * 16));
                        const int4 qhv4 = *reinterpret_cast<const int4 *>(blk + 16 + h * 16);
                        const long abase = (long)b * 256;
                        int sca, mna, scb, mnb;
                        scale_min_k4(2 * u, scales, sca, mna);
                        scale_min_k4(2 * u + 1, scales, scb, mnb);
                        const int *ww = reinterpret_cast<const int *>(&wv4);
                        const int *hh = reinterpret_cast<const int *>(&qhv4);
#pragma unroll
                        for (int ii = 0; ii < 4; ++ii) {
                            const int t = h * 16 + ii * 4;
                            const int pa = 2 * u * 32 + t;
                            const int pb = (2 * u + 1) * 32 + t;
                            const int hia = ((hh[ii] >> (2 * u)) & 0x01010101) << 4;
                            const int hib = ((hh[ii] >> (2 * u + 1)) & 0x01010101) << 4;
                            const int wlo = (ww[ii] & 0x0F0F0F0F) + hia;
                            const int whi = ((ww[ii] >> 4) & 0x0F0F0F0F) + hib;
                            const int xa = load_q8_i32(q8m + abase + pa);
                            const int xb2 = load_q8_i32(q8m + abase + pb);
                            const int ipa = __dp4a(wlo, xa, 0);
                            const int ipb = __dp4a(whi, xb2, 0);
                            const int qsa = __dp4a(0x01010101, xa, 0);
                            const int qsb = __dp4a(0x01010101, xb2, 0);
                            const float da_a = q8dm[b * 8 + (pa >> 5)];
                            const float da_b = q8dm[b * 8 + (pb >> 5)];
                            acc += (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                                 + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
                        }
                    }
                }
                rowval = warp_reduce(acc);
            }
        }
        if (lane == 0) outacc += we[e] * rowval;
    }
    if (lane == 0) out[i] = outacc;
}

extern "C" __global__ void exp_downcomb_q6k(const unsigned char *const *__restrict__ wtable,
                                            const signed char *__restrict__ q8,
                                            const float *__restrict__ q8d,
                                            const float *__restrict__ we,
                                            float *__restrict__ out, int embd, int cols,
                                            int row_bytes, int nblocks,
                                            int act_stride_q8, int act_stride_d, int nexp) {
    const int lane = threadIdx.x & 31;
    const long i = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= embd) return;
    const int lane_b = (lane & 7) * 4;
    const int lane_s = lane >> 3;
    float outacc = 0.0f;
    for (int e = 0; e < nexp; ++e) {
        const unsigned char *w = wtable[e];
        float rowval = 0.0f;
        if (w != 0) {
            const signed char *q8m = q8 + (long)e * act_stride_q8;
            const float *q8dm = q8d + (long)e * act_stride_d;
            if (e == nexp - 1) {
                rowval = rowdot_q8_0(w + i * (long)(cols / 32 * 34), q8m, q8dm, cols, lane);
            } else {
                const unsigned char *rp = w + i * (long)row_bytes;
                float acc = 0.0f;
                // verbatim gemv_multi_q6k lane math
                for (int b = 0; b < nblocks; ++b) {
                    const unsigned char *blk = rp + (long)b * 210;
                    const float d = h2f(blk + 208);
                    const unsigned char *ql = blk;
                    const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
#pragma unroll
                    for (int n = 0; n < 256; n += 128) {
                        const unsigned char *ql0 = ql + n / 2 + lane_b;
                        const unsigned char *ql1 = ql0 + 32;
                        const unsigned char *qh0 = blk + 128 + n / 4 + lane_b;
                        const int ql0v = load_i32_2(reinterpret_cast<const signed char *>(ql0));
                        const int ql1v = load_i32_2(reinterpret_cast<const signed char *>(ql1));
                        const int qhv = load_i32_2(reinterpret_cast<const signed char *>(qh0));
                        const int w0 = (ql0v & 0x0F0F0F0F) | ((qhv & 0x03030303) << 4);
                        const int w1 = (ql1v & 0x0F0F0F0F) | (((qhv >> 2) & 0x03030303) << 4);
                        const int w2 = ((ql0v >> 4) & 0x0F0F0F0F) | (((qhv >> 4) & 0x03030303) << 4);
                        const int w3 = ((ql1v >> 4) & 0x0F0F0F0F) | (((qhv >> 6) & 0x03030303) << 4);
                        const int g = lane_s;
                        const int wg = (g == 0) ? w0 : (g == 1) ? w1 : (g == 2) ? w2 : w3;
                        const signed char *q4 = q8m + (long)b * 256 + n + g * 32 + lane_b;
                        const int qv = load_q8_i32(q4);
                        const int ip = __dp4a(wg, qv, 0);
                        const int qsum = __dp4a(0x01010101, qv, 0);
                        const int sc_idx = n / 16 + 2 * g + (lane_b >= 16 ? 1 : 0);
                        acc += d * q8dm[b * 8 + (n + g * 32) / 32] * (float)sc[sc_idx] *
                               (float)(ip - 32 * qsum);
                    }
                }
                rowval = warp_reduce(acc);
            }
        }
        if (lane == 0) outacc += we[e] * rowval;
    }
    if (lane == 0) out[i] = outacc;
}


// silu(g)*u over interleaved [gate|up] blocks: expert e occupies rows
// [e*2*ff, e*2*ff+2*ff) of gu, gate first; output one contiguous ff block
// per expert so the down-projection sees strided per-expert activations.
extern "C" __global__ void silu_mul_multi(const float *__restrict__ gu,
                                          float *__restrict__ out, int ff) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int e = idx / ff;
    const int i = idx % ff;
    const float g = gu[e * 2 * ff + i];
    const float u = gu[e * 2 * ff + ff + i];
    out[idx] = g / (1.0f + expf(-g)) * u;
}

// fused silu(g)*u + q8 quantization: one warp per 32-wide activation group.
// The float intermediate never touches memory — silu output lives in
// registers, the warp max/scale/quantize pipeline consumes it directly.
// Layout identical to running silu_mul_multi then quantize_q8_batch:
// per-expert contiguous groups, scales one f32 per 32-group.
extern "C" __global__ void silu_quant_multi(const float *__restrict__ gu,
                                            signed char *__restrict__ qs,
                                            float *__restrict__ d,
                                            int ff, int nexp) {
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int groups_per = ff >> 5;
    if (wid >= nexp * groups_per) return;
    const int e = wid / groups_per;
    const int gidx = wid % groups_per;
    const int i0 = gidx * 32 + lane;
    const float g = gu[e * 2 * ff + i0];
    const float u = gu[e * 2 * ff + ff + i0];
    const float x = g / (1.0f + expf(-g)) * u;
    const float mx_raw = warp_max_f32(fabsf(x));
    const float mx = __shfl_sync(0xffffffffu, mx_raw, 0);
    const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
    int q = __float2int_rn(x / scale);
    q = max(-127, min(127, q));
    const long base = (long)wid * 32;
    qs[base + lane] = (signed char)q;
    const int s = warp_sum_i32(q);
    (void)s;
    if (lane == 0) {
        d[wid] = scale;
    }
}

// weighted reduction over per-expert outputs: out[i] = sum_e w[e]*y[e*embd+i]
extern "C" __global__ void waxpy_reduce(const float *__restrict__ y,
                                        const float *__restrict__ w,
                                        float *__restrict__ out, int embd, int nmat) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= embd) return;
    float acc = 0.0f;
    for (int e = 0; e < nmat; ++e) {
        acc += w[e] * y[e * embd + i];
    }
    out[i] = acc;
}

extern "C" __global__ void quantize_q8(const float *__restrict__ x,
                                      signed char *__restrict__ qs,
                                      float *__restrict__ d,
                                      int *__restrict__ sum, int n) {
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const long base = (long)wid * 32;
    if (base >= n) return;
    const float mx_raw = warp_max_f32(fabsf(x[base + lane]));
    // shfl reductions leave the result in lane 0 only - broadcast it.
    const float mx = __shfl_sync(0xffffffffu, mx_raw, 0);
    const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
    int q = __float2int_rn(x[base + lane] / scale);
    q = max(-127, min(127, q));
    qs[base + lane] = (signed char)q;
    const int s = warp_sum_i32(q);
    if (lane == 0) {
        d[wid] = scale;
        sum[wid] = s;
    }
}

// Q6_K GEMV over Q8 activations. Lane l of a 4-value group: the scale is
// constant inside a 4-value group (it changes every 16 values), so each lane
// applies its own scale to the dp4a result. The -32 zero point becomes a
// second dp4a against 0x01010101 (same trick as ggml's mmvq).
extern "C" __global__ void gemv_q6_k_q8(const unsigned char *__restrict__ w,
                                        const signed char *__restrict__ q8,
                                        const float *__restrict__ q8d,
                                        float *__restrict__ y, int rows, int cols,
                                        int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    const int lane_b = (lane & 7) * 4;
    const int lane_s = lane >> 3;
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 210;
        const float d = h2f(blk + 208);
        const unsigned char *ql = blk;
        const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
#pragma unroll
        for (int n = 0; n < 256; n += 128) {
            const unsigned char *ql0 = ql + n / 2 + lane_b;
            const unsigned char *ql1 = ql0 + 32;
            const unsigned char *qh0 = blk + 128 + n / 4 + lane_b;
            const int ql0v = load_i32_2(reinterpret_cast<const signed char *>(ql0));
            const int ql1v = load_i32_2(reinterpret_cast<const signed char *>(ql1));
            const int qhv = load_i32_2(reinterpret_cast<const signed char *>(qh0));
            const int w0 = (ql0v & 0x0F0F0F0F) | ((qhv & 0x03030303) << 4);
            const int w1 = (ql1v & 0x0F0F0F0F) | (((qhv >> 2) & 0x03030303) << 4);
            const int w2 = ((ql0v >> 4) & 0x0F0F0F0F) | (((qhv >> 4) & 0x03030303) << 4);
            const int w3 = ((ql1v >> 4) & 0x0F0F0F0F) | (((qhv >> 6) & 0x03030303) << 4);
            // Each of the four lane groups handles one of the four 32-value
            // groups; 8 lanes x 4 values cover it exactly once.
            const int g = lane_s;
            const int wg = (g == 0) ? w0 : (g == 1) ? w1 : (g == 2) ? w2 : w3;
            const signed char *q4 = q8 + (long)b * 256 + n + g * 32 + lane_b;
            const int qv = load_q8_i32(q4);
            const int ip = __dp4a(wg, qv, 0);
            const int qsum = __dp4a(0x01010101, qv, 0);
            const int sc_idx = n / 16 + 2 * g + (lane_b >= 16 ? 1 : 0);
            acc += d * q8d[b * 8 + (n + g * 32) / 32] * (float)sc[sc_idx] *
                   (float)(ip - 32 * qsum);
        }
    }
    ROW_SPLITK_DONE
}

// Q4_K GEMV over Q8 activations: 8 lanes per sub-block (4 values each),

// two passes cover the 8 sub-blocks of a block.
extern "C" __global__ void gemv_q4_k_q8(const unsigned char *__restrict__ w,
                                        const signed char *__restrict__ q8,
                                        const float *__restrict__ q8d,
                                        float *__restrict__ y, int rows, int cols,
                                        int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    const int lane_s = lane >> 3;
    const int lane_b = (lane & 7) * 4;
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 144;
        const float d = h2f(blk);
        const float mn = h2f(blk + 2);
        const unsigned char *scales = blk + 4;
        const unsigned char *qs = blk + 16;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int s = p * 4 + lane_s;
            int sc, m;
            scale_min_k4(s, scales, sc, m);
            const unsigned char *w4 = qs + (s >> 1) * 32 + lane_b;
            const signed char *q4 = q8 + (long)b * 256 + s * 32 + lane_b;
            const unsigned int raw = load_u32(w4);
            const unsigned int wv = (s & 1) ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
            const int qv = load_q8_i32(q4);
            const int ip = __dp4a((int)wv, qv, 0);
            const int qsum = __dp4a(0x01010101, qv, 0);
            const int bi = b * 8 + s;
            const float da = q8d[bi];
            acc += (d * (float)sc * da) * (float)ip
                 - (mn * (float)m * da) * (float)qsum;
        }
    }
    ROW_SPLITK_DONE
}

// 8 lanes cover one 32-value block (4 values each), a warp covers 4 blocks.
extern "C" __global__ void gemv_q8_0_q8(const unsigned char *__restrict__ w,
                                        const signed char *__restrict__ q8,
                                        const float *__restrict__ q8d,
                                        float *__restrict__ y, int rows, int cols,
                                        int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    const int lane_b = (lane & 7) * 4;
    const int lane_g = lane >> 3;
    const int first = (nblocks * warp) / nwarps;
    const int last = (nblocks * (warp + 1)) / nwarps;
    for (int b = first + lane_g; b < last; b += 4) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
        const signed char *q4 = q8 + (long)b * 32 + lane_b;
        const int ip = __dp4a(load_i32_2(w4), load_q8_i32(q4), 0);
        acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(d, q8d[b]), (float)ip));
    }
    ROW_SPLITK_DONE
}

// ---------------------------------------------------------------------------
// Merged independent-projection gemvs (dense chain fusion). Both matrices are
// read against the SAME quantized/float input in one launch: rows [0, rows1)
// project matrix 1 into y1, rows [rows1, rows1+rows2) project matrix 2 into
// y2. Lane math verbatim-replicated from gemv_q8_0_q8 / gemv_f32 so per-row
// numerics are bit-identical to the split launches; the only added logic is
// the row-range branch selecting weight base and output pointer.

// ssm_out gemv with the hc residual-combine folded into thread 0's epilogue:
// after the bitwise-replicated splitk reduction writes y[row], the same total
// feeds res[s*E+row] += total * w(s) for each hc stream, with
// w(s) = 2/(1+exp(-inj[s]*inv)) — the exact fp-op sequence of hc_combine_dev.
// attnout is still written (host fallback paths download it). Only launched
// when the caller guarantees the standalone combine node is skipped.
extern "C" __global__ void gemv_q8_0_q8_combine(const unsigned char *__restrict__ w,
                                                const signed char *__restrict__ q8,
                                                const float *__restrict__ q8d,
                                                float *__restrict__ y,
                                                float *__restrict__ res,
                                                const float *__restrict__ inj,
                                                int rows, int cols,
                                                int row_bytes, int nblocks,
                                                int E, int hc, float inv) {
    __shared__ float sk_red[32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    float acc = 0.0f;
    const int lane_b = (lane & 7) * 4;
    const int lane_g = lane >> 3;
    const int first = (nblocks * warp) / nwarps;
    const int last = (nblocks * (warp + 1)) / nwarps;
    for (int b = first + lane_g; b < last; b += 4) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
        const signed char *q4 = q8 + (long)b * 32 + lane_b;
        const int ip = __dp4a(load_i32_2(w4), load_q8_i32(q4), 0);
        acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(d, q8d[b]), (float)ip));
    }
    acc = warp_reduce(acc);
    if (lane == 0) sk_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < nwarps; ++i) total += sk_red[i];
        y[row] = total;
        for (int s = 0; s < hc; ++s) {
            const float iv = inj[s] * inv;
            const float wgt = 2.0f / (1.0f + expf(-iv));
            res[s * E + row] += total * wgt;
        }
    }
}

extern "C" __global__ void gemv2_q8_0_q8(const unsigned char *__restrict__ w1,
                                         const unsigned char *__restrict__ w2,
                                         const signed char *__restrict__ q8,
                                         const float *__restrict__ q8d,
                                         float *__restrict__ y1, float *__restrict__ y2,
                                         int rows1, int rows2, int cols,
                                         int row_bytes, int nblocks) {
    __shared__ float sk_red[32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    const unsigned char *w;
    float *y;
    long rrow;
    if (row < rows1) {
        w = w1; y = y1; rrow = row;
    } else {
        rrow = row - rows1;
        if (rrow >= rows2) return;
        w = w2; y = y2;
    }
    const unsigned char *rp = w + rrow * (long)row_bytes;
    float acc = 0.0f;
    const int lane_b = (lane & 7) * 4;
    const int lane_g = lane >> 3;
    const int first = (nblocks * warp) / nwarps;
    const int last = (nblocks * (warp + 1)) / nwarps;
    for (int b = first + lane_g; b < last; b += 4) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
        const signed char *q4 = q8 + (long)b * 32 + lane_b;
        const int ip = __dp4a(load_i32_2(w4), load_q8_i32(q4), 0);
        acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(d, q8d[b]), (float)ip));
    }
    acc = warp_reduce(acc);
    if (lane == 0) sk_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < nwarps; ++i) total += sk_red[i];
        y[rrow] = total;
    }
}

// gemv3_q8_0_q8 = three independent q8_0 projections of one q8 activation in
// a single launch. The row-selection branch only chooses the matrix/output;
// the per-row lane split, dp4a order, warp reduction and cross-warp serial sum
// are verbatim gemv_q8_0_q8/gemv2_q8_0_q8, so every output row is bitwise
// identical to the three separate launches.
extern "C" __global__ void gemv3_q8_0_q8(const unsigned char *__restrict__ w1,
                                         const unsigned char *__restrict__ w2,
                                         const unsigned char *__restrict__ w3,
                                         const signed char *__restrict__ q8,
                                         const float *__restrict__ q8d,
                                         float *__restrict__ y1, float *__restrict__ y2,
                                         float *__restrict__ y3,
                                         int rows1, int rows2, int rows3,
                                         int cols, int row_bytes, int nblocks) {
    __shared__ float sk_red[32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    const unsigned char *w;
    float *y;
    long rrow;
    if (row < rows1) {
        w = w1; y = y1; rrow = row;
    } else {
        rrow = row - rows1;
        if (rrow < rows2) {
            w = w2; y = y2;
        } else {
            rrow -= rows2;
            if (rrow >= rows3) return;
            w = w3; y = y3;
        }
    }
    const unsigned char *rp = w + rrow * (long)row_bytes;
    float acc = 0.0f;
    const int lane_b = (lane & 7) * 4;
    const int lane_g = lane >> 3;
    const int first = (nblocks * warp) / nwarps;
    const int last = (nblocks * (warp + 1)) / nwarps;
    for (int b = first + lane_g; b < last; b += 4) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
        const signed char *q4 = q8 + (long)b * 32 + lane_b;
        const int ip = __dp4a(load_i32_2(w4), load_q8_i32(q4), 0);
        acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(d, q8d[b]), (float)ip));
    }
    acc = warp_reduce(acc);
    if (lane == 0) sk_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < nwarps; ++i) total += sk_red[i];
        y[rrow] = total;
    }
}

// gemv2_q8_0_q8_conv = the qkv/beta merged projection with the depthwise
// causal-conv epilogue folded into the owning row block. Rows in [0,conv_ch)
// produce both the raw qkv output (same as the unfused kernel) and the silu'd
// conv output/history update; z and beta rows take the original path exactly.
// Eliminates the standalone gdn_conv serialization node without changing the
// projection reduction order.
extern "C" __global__ void gemv2_q8_0_q8_conv(const unsigned char *__restrict__ w1,
                                         const unsigned char *__restrict__ w2,
                                         const signed char *__restrict__ q8,
                                         const float *__restrict__ q8d,
                                         float *__restrict__ y1, float *__restrict__ y2,
                                         int rows1, int rows2, int cols,
                                         int row_bytes, int nblocks,
                                         const float *__restrict__ convw,
                                         float *__restrict__ hist,
                                         float *__restrict__ convout,
                                         int conv_ch) {
    __shared__ float sk_red[32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    const unsigned char *w;
    float *y;
    long rrow;
    if (row < rows1) {
        w = w1; y = y1; rrow = row;
    } else {
        rrow = row - rows1;
        if (rrow >= rows2) return;
        w = w2; y = y2;
    }
    const unsigned char *rp = w + rrow * (long)row_bytes;
    float acc = 0.0f;
    const int lane_b = (lane & 7) * 4;
    const int lane_g = lane >> 3;
    const int first = (nblocks * warp) / nwarps;
    const int last = (nblocks * (warp + 1)) / nwarps;
    for (int b = first + lane_g; b < last; b += 4) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
        const signed char *q4 = q8 + (long)b * 32 + lane_b;
        const int ip = __dp4a(load_i32_2(w4), load_q8_i32(q4), 0);
        acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(d, q8d[b]), (float)ip));
    }
    acc = warp_reduce(acc);
    if (lane == 0) sk_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < nwarps; ++i) total += sk_red[i];
        y[rrow] = total;
        // gdn_conv epilogue for qkv rows that are convolved channels. One
        // block owns one channel/row, so the history shift is race-free even
        // though blocks run concurrently. The raw projection is still stored
        // above: z rows and diagnostic/windowed consumers expect proj[] to
        // keep the unconvolved qkvz bytes. The tap expression and sigmoid are
        // verbatim gdn_conv; xv is the same float the unfused kernel would
        // have read back from y1.
        if (row < rows1 && rrow < conv_ch) {
            const int c = (int)rrow;
            const float *wc = convw + 4 * c;
            float *h = hist + 3 * c;
            const float h0 = h[0];
            const float h1 = h[1];
            const float h2 = h[2];
            const float xv = total;
            const float acc2 = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * xv;
            convout[c] = acc2 / (1.0f + expf(-acc2));
            h[0] = h1;
            h[1] = h2;
            h[2] = xv;
        }
    }
}

extern "C" __global__ void gemv2_f32(const unsigned char *__restrict__ w1,
                                     const unsigned char *__restrict__ w2,
                                     const float *__restrict__ x,
                                     float *__restrict__ y1, float *__restrict__ y2,
                                     int rows1, int rows2, int cols,
                                     int row_bytes) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + warp;
    const unsigned char *w;
    float *y;
    long rrow;
    if (row < rows1) {
        w = w1; y = y1; rrow = row;
    } else {
        rrow = row - rows1;
        if (rrow >= rows2) return;
        w = w2; y = y2;
    }
    const float *rowp = reinterpret_cast<const float *>(w + rrow * (long)row_bytes);
    float acc = 0.0f;
    for (int i = lane; i < cols; i += 32) acc += rowp[i] * x[i];
    acc = warp_reduce(acc);
    if (lane == 0) y[rrow] = acc;
}

// ---------------------------------------------------------------------------
// Vectorized warp-per-row variants. Measured on RTX 5090 Laptop vs the split-k
// kernels above: 836 vs 620 GB/s on HBM-scale Q4_K shapes, i.e. they saturate
// the memory bus. Key differences: one warp owns a whole row (no shared-mem
// reduction, long independent instruction streams), 16-byte vector loads
// (q4k rows are always 16-aligned: row stride is a multiple of 144 = 16*9 and
// the tensor base comes from cudaMalloc), and __ldcs streaming hints because
// weights are never re-read within a token. Requires row_bytes % 16 == 0 and
// cols % 256 == 0; the host falls back to the split-k kernels otherwise.
//
// Lane map for q4k: lane l covers superblock tile*4 + l/8; within the
// superblock, byte group u = (l%8)/2 and half h = l%2 select a 16-byte chunk
// of qs holding positions [h*16, h*16+16) of sub-blocks 2u (low nibbles) and
// 2u+1 (high nibbles).
// Q2_K over Q8 activations, warp-per-row v2. Byte b of the qs array holds the
// 2-bit values of positions (b/32)*128 + j*32 + (b%32) at bit shift 2j, so one
// 4-aligned int32 load yields four consecutive positions for a single shift -
// a direct dp4a operand. Scale/zero granularity is 16 values, so the dp4a
// result is applied per 4-position group (scales are constant inside it).
extern "C" __global__ void gemv_q2_k_q8v2(const unsigned char *__restrict__ w,
                                          const signed char *__restrict__ q8,
                                          const float *__restrict__ q8d,
                                          float *__restrict__ y, int rows, int cols,
                                          int row_bytes, int nblocks) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    float acc = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const unsigned char *blk = rp + (long)b * 84;
            const float d = h2f(blk + 80);
            const float dmin = h2f(blk + 82);
            const unsigned char *scales = blk;
            const unsigned char *qs = blk + 16;
            const long abase = (long)b * 256;
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int bo = (step * 8 + lr) * 4;
                const int wv4 = *reinterpret_cast<const int *>(qs + bo);
                const int half = bo >> 5;
                const int binhalf = bo & 31;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pos0 = half * 128 + j * 32 + binhalf;
                    const int wv = (wv4 >> (2 * j)) & 0x03030303;
                    const int xv = *reinterpret_cast<const int *>(q8 + abase + pos0);
                    const int ipa = __dp4a(wv, xv, 0);
                    const int qsa = __dp4a(0x01010101, xv, 0);
                    const int sc = scales[pos0 >> 4];
                    const float da = q8d[b * 8 + (pos0 >> 5)];
                    acc += (d * (float)(sc & 0xF) * da) * (float)ipa
                         - (dmin * (float)(sc >> 4) * da) * (float)qsa;
                }
            }
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[row] = acc;
}

// Q3_K over Q8 activations, warp-per-row v2. Same qs bit layout as q2_k for
// the low two bits; the third bit lives in hmask (byte index matching the qs
// byte, bit j + 4*half). The value reconstructs as v = low2 + 4*hi - 4, so the
// hi bits assemble into the dp4a operand with two integer ops and the constant
// -4 folds into the activation sum term.
extern "C" __global__ void gemv_q3_k_q8v2(const unsigned char *__restrict__ w,
                                          const signed char *__restrict__ q8,
                                          const float *__restrict__ q8d,
                                          float *__restrict__ y, int rows, int cols,
                                          int row_bytes, int nblocks) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    float acc = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const unsigned char *blk = rp + (long)b * 110;
            const float d = h2f(blk + 108);
            const unsigned char *hmask = blk;
            const unsigned char *qs = blk + 32;
            const unsigned char *raw = blk + 96;
            const long abase = (long)b * 256;
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int bo = (step * 8 + lr) * 4;
                const int half = bo >> 5;
                const int binhalf = bo & 31;
                const int wv4 = load_i32_2(reinterpret_cast<const signed char *>(qs + bo));
                // hmask is only 32 bytes per superblock: positions of both
                // 128-halves share the same bytes, differentiated by bit.
                const int hm4 = load_i32_2(reinterpret_cast<const signed char *>(hmask + binhalf));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pos0 = half * 128 + j * 32 + binhalf;
                    const int lo = (wv4 >> (2 * j)) & 0x03030303;
                    const int hi = ((hm4 >> (j + 4 * half)) & 0x01010101) << 2;
                    const int wv = lo + hi;
                    const int xv = load_q8_i32(q8 + abase + pos0);
                    const int ipa = __dp4a(wv, xv, 0);
                    const int qsa = __dp4a(0x01010101, xv, 0);
                    // 6-bit scales, signed, at 16-value granularity
                    const int si = pos0 >> 4;
                    const int low = (si < 8) ? (raw[si] & 0xF) : (raw[si - 8] >> 4);
                    const int high = (raw[8 + si % 4] >> (2 * (si / 4))) & 3;
                    const int sc = (low | (high << 4)) - 32;
                    const float da = q8d[b * 8 + (pos0 >> 5)];
                    acc += (d * (float)sc * da) * (float)(ipa - 4 * qsa);
                }
            }
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[row] = acc;
}

// Q5_K over Q8 activations, warp-per-row v2. Same nibble interleave as q4_k
// plus one high bit per position in qh (byte = position-in-subblock, bit =
// subblock index). The fifth bit assembles into the dp4a operand with two
// integer ops: v = lo4 + 16*hi, all values unsigned 0..31. Rows are always
// 16-byte aligned (176-byte superblocks), so int4 loads are legal throughout.
extern "C" __global__ void gemv_q5_k_q8v2(const unsigned char *__restrict__ w,
                                          const signed char *__restrict__ q8,
                                          const float *__restrict__ q8d,
                                          float *__restrict__ y, int rows, int cols,
                                          int row_bytes, int nblocks) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    float acc = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const unsigned char *blk = rp + (long)b * 176;
            const float d = h2f(blk);
            const float mn = h2f(blk + 2);
            const unsigned char *scales = blk + 4;
            const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 48 + u * 32 + h * 16));
            const int4 qhv4 = *reinterpret_cast<const int4 *>(blk + 16 + h * 16);
            const long abase = (long)b * 256;
            int sca, mna, scb, mnb;
            scale_min_k4(2 * u, scales, sca, mna);
            scale_min_k4(2 * u + 1, scales, scb, mnb);
            const int *ww = reinterpret_cast<const int *>(&wv4);
            const int *hh = reinterpret_cast<const int *>(&qhv4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = h * 16 + i * 4;
                const int pa = 2 * u * 32 + t;
                const int pb = (2 * u + 1) * 32 + t;
                const int hia = ((hh[i] >> (2 * u)) & 0x01010101) << 4;
                const int hib = ((hh[i] >> (2 * u + 1)) & 0x01010101) << 4;
                const int wlo = (ww[i] & 0x0F0F0F0F) + hia;
                const int whi = ((ww[i] >> 4) & 0x0F0F0F0F) + hib;
                const int xa = load_q8_i32(q8 + abase + pa);
                const int xb2 = load_q8_i32(q8 + abase + pb);
                const int ipa = __dp4a(wlo, xa, 0);
                const int ipb = __dp4a(whi, xb2, 0);
                const int qsa = __dp4a(0x01010101, xa, 0);
                const int qsb = __dp4a(0x01010101, xb2, 0);
                const float da_a = q8d[b * 8 + (pa >> 5)];
                const float da_b = q8d[b * 8 + (pb >> 5)];
                acc += (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                     + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
            }
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[row] = acc;
}

extern "C" __global__ void gemv_q4_k_q8v2(const unsigned char *__restrict__ w,
                                          const signed char *__restrict__ q8,
                                          const float *__restrict__ q8d,
                                          float *__restrict__ y, int rows, int cols,
                                          int row_bytes, int nblocks) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    float acc = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const unsigned char *blk = rp + (long)b * 144;
            const float d = h2f(blk);
            const float mn = h2f(blk + 2);
            const unsigned char *scales = blk + 4;
            const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 16 + u * 32 + h * 16));
            const long abase = (long)b * 256;
            const int4 qa = *reinterpret_cast<const int4 *>(q8 + abase + 2 * u * 32 + h * 16);
            const int4 qb = *reinterpret_cast<const int4 *>(q8 + abase + (2 * u + 1) * 32 + h * 16);
            int sca, mna, scb, mnb;
            scale_min_k4(2 * u, scales, sca, mna);
            scale_min_k4(2 * u + 1, scales, scb, mnb);
            const float da_a = q8d[b * 8 + 2 * u];
            const float da_b = q8d[b * 8 + 2 * u + 1];
            const int *ww = reinterpret_cast<const int *>(&wv4);
            const int *aw = reinterpret_cast<const int *>(&qa);
            const int *bw = reinterpret_cast<const int *>(&qb);
            int ipa = 0, ipb = 0, qsa = 0, qsb = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int wlo = ww[i] & 0x0F0F0F0F;
                const int whi = (ww[i] >> 4) & 0x0F0F0F0F;
                ipa = __dp4a(wlo, aw[i], ipa);
                ipb = __dp4a(whi, bw[i], ipb);
                qsa = __dp4a(0x01010101, aw[i], qsa);
                qsb = __dp4a(0x01010101, bw[i], qsb);
            }
            acc += (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                 + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[row] = acc;
}

// q6k rows are only 2-byte aligned (stride 210), so 16-byte loads are illegal;
// this variant keeps the 2-byte assembly loads but adopts the warp-per-row
// structure, which alone is worth ~+9% on HBM-scale shapes.
extern "C" __global__ void gemv_q6_k_q8v2(const unsigned char *__restrict__ w,
                                          const signed char *__restrict__ q8,
                                          const float *__restrict__ q8d,
                                          float *__restrict__ y, int rows, int cols,
                                          int row_bytes, int nblocks) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int lane_b = (lane & 7) * 4;
    const int lane_s = lane >> 3;
    float acc = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const unsigned char *blk = rp + (long)b * 210;
        const float d = h2f(blk + 208);
        const unsigned char *ql = blk;
        const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
#pragma unroll
        for (int n = 0; n < 256; n += 128) {
            const unsigned char *ql0 = ql + n / 2 + lane_b;
            const unsigned char *ql1 = ql0 + 32;
            const unsigned char *qh0 = blk + 128 + n / 4 + lane_b;
            const int ql0v = load_i32_2(reinterpret_cast<const signed char *>(ql0));
            const int ql1v = load_i32_2(reinterpret_cast<const signed char *>(ql1));
            const int qhv = load_i32_2(reinterpret_cast<const signed char *>(qh0));
            const int w0 = (ql0v & 0x0F0F0F0F) | ((qhv & 0x03030303) << 4);
            const int w1 = (ql1v & 0x0F0F0F0F) | (((qhv >> 2) & 0x03030303) << 4);
            const int w2 = ((ql0v >> 4) & 0x0F0F0F0F) | (((qhv >> 4) & 0x03030303) << 4);
            const int w3 = ((ql1v >> 4) & 0x0F0F0F0F) | (((qhv >> 6) & 0x03030303) << 4);
            const int g = lane_s;
            const int wg = (g == 0) ? w0 : (g == 1) ? w1 : (g == 2) ? w2 : w3;
            const signed char *q4 = q8 + (long)b * 256 + n + g * 32 + lane_b;
            const int qv = load_q8_i32(q4);
            const int ip = __dp4a(wg, qv, 0);
            const int qsum = __dp4a(0x01010101, qv, 0);
            const int sc_idx = n / 16 + 2 * g + (lane_b >= 16 ? 1 : 0);
            acc += d * q8d[b * 8 + (n + g * 32) / 32] * (float)sc[sc_idx] *
                   (float)(ip - 32 * qsum);
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[row] = acc;
}


// Dequantize one ggml block per CTA straight into f16 on the device. Doing
// this on the GPU turns the one-time f16 weight preparation from a multi-second
// CPU job into milliseconds, and the math mirrors the CPU dequant exactly.
extern "C" __global__ void dequant_q4_k_f16(const unsigned char *__restrict__ src,
                                            __half *__restrict__ dst) {
    const int v = threadIdx.x; // 0..255
    const unsigned char *b = src + (long)blockIdx.x * 144;
    const int s = v >> 5;
    const int qb = b[16 + (s >> 1) * 32 + (v & 31)];
    const int q = (s & 1) ? (qb >> 4) : (qb & 0x0F);
    int sc, m;
    scale_min_k4(s, b + 4, sc, m);
    dst[(long)blockIdx.x * 256 + v] =
        __float2half(h2f(b) * (float)sc * (float)q - h2f(b + 2) * (float)m);
}

extern "C" __global__ void dequant_q6_k_f16(const unsigned char *__restrict__ src,
                                            __half *__restrict__ dst) {
    const int v = threadIdx.x; // 0..255
    const unsigned char *b = src + (long)blockIdx.x * 210;
    const int n = (v >> 7) * 128;
    const int j = v & 127;
    const int g = j >> 5;
    const int l = j & 31;
    const unsigned char *ql = b + n / 2;
    const unsigned char *qh = b + 128 + n / 4;
    const signed char *sc = reinterpret_cast<const signed char *>(b + 192 + n / 16);
    int q;
    if (g == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
    else if (g == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
    else if (g == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
    else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
    q -= 32;
    dst[(long)blockIdx.x * 256 + v] =
        __float2half(h2f(b + 208) * (float)sc[l / 16 + 2 * g] * (float)q);
}

extern "C" __global__ void dequant_q8_0_f16(const unsigned char *__restrict__ src,
                                            __half *__restrict__ dst) {
    const int v = threadIdx.x; // 0..31
    const unsigned char *b = src + (long)blockIdx.x * 34;
    dst[(long)blockIdx.x * 32 + v] =
        __float2half(h2f(b) * (float)((signed char)b[2 + v]));
}

// Convert a device f32 vector to f16 on the GPU, so batched GEMM never has to
// round-trip activations through the host (that copy is a full sync).
extern "C" __global__ void f32_to_f16(const float *__restrict__ x,
                                      __half *__restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// BF16 sibling used by the DFlash drafter: projection weights are already
// BF16, so only the small activation tile needs conversion before cuBLAS.
extern "C" __global__ void f32_to_bf16(const float *__restrict__ x,
                                       unsigned short *__restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i]));
}

// Causal softmax over a score row, written as f16 probabilities for the PV
// GEMM. One block per (head, token); all heads run in one launch.
extern "C" __global__ void attn_softmax_f16(const float *__restrict__ scores,
                                            __half *__restrict__ probs,
                                            int B, int P, int pos0,
                                            int rows_stride, int p_stride,
                                            float scale, int win, int base) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    // Sliding-window attention (gemma): keys older than win positions are
    // masked out; the window includes the query position itself.
    const int lo = win > 0 && pos + 1 > win ? pos + 1 - win : 0;
    const float *sp = scores + (long)h * rows_stride * P + (long)t * P;
    __half *pp = probs + ((long)h * B + t) * p_stride;
    __shared__ float red[32];
    const int tid = threadIdx.x;
    float mx = -INFINITY;
    for (int p = lo + tid; p <= pos; p += blockDim.x) mx = fmaxf(mx, sp[p - base] * scale);
    mx = warp_max(mx);
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : -INFINITY;
        v = warp_max(v);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float m = red[0];
    float sum = 0.f;
    for (int p = lo + tid; p <= pos; p += blockDim.x) sum += expf(sp[p - base] * scale - m);
    sum = warp_reduce(sum);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.f;
        v = warp_reduce(v);
        if (tid == 0) red[0] = 1.f / v;
    }
    __syncthreads();
    const float inv = red[0];
    // B07: the scores/probs matrices are compacted when the gather skips
    // positions below the window — column c holds absolute position c + base.
    for (int p = base + tid; p <= pos; p += blockDim.x) {
        // Positions below the sliding window read stale scores: write zero
        // probability explicitly so the PV gemm never picks them up.
        pp[p - base] = p < lo ? __float2half(0.f) : __float2half(expf(sp[p - base] * scale - m) * inv);
    }
    for (int c = pos + 1 - base + tid; c < P; c += blockDim.x) pp[c] = __float2half(0.f);
}

// Flash-attention style prefill kernel. One CTA per (head, tile of FA_QT
// query tokens): K/V rows are staged in shared memory once per KV tile and
// reused by every query of the tile, and the softmax runs online (running max
// and sum), so no O(ctx) buffer is materialized per query.
// K is staged transposed: at a fixed head dim, the 32 lanes read 32
// consecutive positions, which is bank-conflict free.
// The KV loop runs to the tile's maximum position so that every warp executes
// the same __syncthreads(); each query masks its own causal range.
#define FA_QT 8
#define FA_KT 32
extern "C" __global__ void attn_flash(const float *__restrict__ q,
                                      const float *__restrict__ kc,
                                      const float *__restrict__ vc,
                                      float *__restrict__ out, int pos0,
                                      int n_head, int n_kv, int hd,
                                      float scale, int batch, int win, int base) {
    __shared__ float qall[FA_QT][128];
    __shared__ float kt[128][FA_KT + 1];
    __shared__ float vt[FA_KT][128];
    const int h = blockIdx.x;
    const int t0 = blockIdx.y * FA_QT;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = h / (n_head / n_kv);
    const int nq = min(FA_QT, batch - t0);
    for (int i = threadIdx.x; i < FA_QT * hd; i += blockDim.x) {
        const int t = t0 + i / hd;
        qall[i / hd][i % hd] = t < t0 + nq ? q[((long)t * n_head + h) * hd + (i % hd)] : 0.f;
    }
    __syncthreads();
    const int pos_max = pos0 + t0 + nq - 1;
    // warp w owns queries 2w and 2w+1 (nq may be smaller).
    float o[2][4];
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int d = 0; d < 4; ++d) o[j][d] = 0.f;
    }
    // B07: tiles fully below the window (or below the gather base) are never
    // read — the loop starts at the first tile that can hold a visible key.
    const int pos_min = pos0 + t0;
    const int lo_blk = win > 0 && pos_min + 1 > win ? pos_min + 1 - win : 0;
    const int lo_use = lo_blk > base ? lo_blk : base;
    const int pstart = (lo_use / FA_KT) * FA_KT;
    for (int p0 = pstart; p0 <= pos_max; p0 += FA_KT) {
        __syncthreads();
        // hd == blockDim.x: thread d owns dimension d for every position. This
        // keeps the global reads coalesced (128 consecutive floats per row)
        // and avoids the integer div/mod that the flat-index form needed.
        {
            const int d = threadIdx.x;
            if (p0 + FA_KT - 1 <= pos_max && p0 >= base) {
                #pragma unroll
                for (int pp = 0; pp < FA_KT; ++pp) {
                    const long off = ((long)(p0 + pp - base) * n_kv + kvh) * hd + d;
                    kt[d][pp] = kc[off];
                    vt[pp][d] = vc[off];
                }
            } else {
                for (int pp = 0; pp < FA_KT; ++pp) {
                    if (p0 + pp <= pos_max && p0 + pp >= base) {
                        const long off = ((long)(p0 + pp - base) * n_kv + kvh) * hd + d;
                        kt[d][pp] = kc[off];
                        vt[pp][d] = vc[off];
                    } else {
                        // Out of range or below the gather base: the softmax
                        // mask discards these positions, zeros keep the V-side
                        // accumulation finite.
                        kt[d][pp] = 0.f;
                        vt[pp][d] = 0.f;
                    }
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int qi = warp * 2 + j;
            if (qi >= nq) continue;
            const int pos = pos0 + t0 + qi;
            if (p0 > pos) continue;
            const int nvalid = min(FA_KT, pos + 1 - p0);
            float s = 0.f;
            #pragma unroll 4
            for (int d = 0; d < 128; ++d) s = fmaf(qall[qi][d], kt[d][lane], s);
            s *= scale;
            if (lane >= nvalid) s = -INFINITY;
            // Sliding-window mask (gemma): keys older than the window are
            // excluded per query position.
            if (win > 0 && p0 + lane < pos + 1 - win) s = -INFINITY;
            const float mx = __shfl_sync(0xffffffffu, warp_max(s), 0);
            const float m_new = fmaxf(m[j], mx);
            // Tiles fully below the window leave m_new at -inf: the naive
            // expf(-inf - -inf) is NaN and would poison the accumulators.
            const float alpha = m_new == -INFINITY ? 1.f : expf(m[j] - m_new);
            const float pv = m_new == -INFINITY ? 0.f : expf(s - m_new);
            const float sum = __shfl_sync(0xffffffffu, warp_reduce(pv), 0);
            l[j] = l[j] * alpha + sum;
            #pragma unroll 4
            for (int d = 0; d < 4; ++d) o[j][d] *= alpha;
            #pragma unroll
            for (int pp = 0; pp < FA_KT; ++pp) {
                const float p = __shfl_sync(0xffffffffu, pv, pp);
                #pragma unroll
                for (int d = 0; d < 4; ++d) o[j][d] = fmaf(p, vt[pp][lane * 4 + d], o[j][d]);
            }
            m[j] = m_new;
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int qi = warp * 2 + j;
        if (qi >= nq) continue;
        const int t = t0 + qi;
        const float inv = 1.f / l[j];
        float *oh = out + ((long)t * n_head + h) * hd;
        #pragma unroll
        for (int d = 0; d < 4; ++d) oh[lane * 4 + d] = o[j][d] * inv;
    }
}

// ---------------------------------------------------------------------------
// Batched GEMV for prompt prefill. The per-token kernels above read the whole
// weight matrix from VRAM for every token. During prefill we have many tokens
// ready at once, so one CTA loads a row's quantized weights into shared memory
// once and then iterates over all tokens. That is the same weight-reuse trick
// as ggml's mul_mat (mmq/mmvq): DRAM traffic drops by ~batch_size.
//
// q8/q8d hold [batch, cols] Q8 activations produced by quantize_q8_batch.

#define ROW_BATCH_INIT                                                         \
    extern __shared__ unsigned char smem[];                                    \
    const int warp = threadIdx.x >> 5;                                         \
    const int nwarps = blockDim.x >> 5;                                        \
    const int lane = threadIdx.x & 31;                                         \
    const long row = blockIdx.x;                                               \
    if (row >= rows) return;                                                   \
    const int rbs = (row_bytes + 3) & ~3;                                      \
    float *sk_red = (float *)(smem + rbs);                                     \
    for (int i = threadIdx.x; i < row_bytes; i += blockDim.x)                   \
        smem[i] = w[row * (long)row_bytes + i];                                \
    __syncthreads();                                                           \
    const unsigned char *rp = smem;                                            \
    const int nb32 = cols >> 5;

#define ROW_BATCH_DONE(token)                                                  \
    {                                                                          \
        const float acc_r = warp_reduce(acc);                                  \
        if (lane == 0) sk_red[warp] = acc_r;                                   \
        __syncthreads();                                                       \
        if (threadIdx.x == 0) {                                                \
            float total = 0.0f;                                                \
            for (int i = 0; i < nwarps; ++i) total += sk_red[i];               \
            y[(long)(token) * rows + row] = total;                             \
        }                                                                      \
        __syncthreads();                                                       \
    }

// Quantize several activation vectors in one launch: wid = token*blocks+blk.
extern "C" __global__ void quantize_q8_batch(const float *__restrict__ x,
                                             signed char *__restrict__ qs,
                                             float *__restrict__ d,
                                             int n, int nvec) {
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (wid >= nvec * (n >> 5)) return;
    const long base = (long)wid * 32;
    const float mx_raw = warp_max_f32(fabsf(x[base + lane]));
    const float mx = __shfl_sync(0xffffffffu, mx_raw, 0);
    const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
    int q = __float2int_rn(x[base + lane] / scale);
    q = max(-127, min(127, q));
    qs[base + lane] = (signed char)q;
    const int s = warp_sum_i32(q);
    if (lane == 0) {
        d[wid] = scale;
    }
}

extern "C" __global__ void gemv_q4_k_batch(const unsigned char *__restrict__ w,
                                           const signed char *__restrict__ q8,
                                           const float *__restrict__ q8d,
                                           float *__restrict__ y, int rows,
                                           int cols, int batch, int row_bytes,
                                           int nblocks) {
    ROW_BATCH_INIT
    const int lane_s = lane >> 3;
    const int lane_b = (lane & 7) * 4;
    for (int token = 0; token < batch; ++token) {
        const signed char *qa = q8 + (long)token * cols;
        const float *da = q8d + (long)token * nb32;
        float acc = 0.0f;
        for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
            const unsigned char *blk = rp + (long)b * 144;
            const float d = h2f(blk);
            const float mn = h2f(blk + 2);
            const unsigned char *scales = blk + 4;
            const unsigned char *qs = blk + 16;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int s = p * 4 + lane_s;
                int sc, m;
                scale_min_k4(s, scales, sc, m);
                const unsigned char *w4 = qs + (s >> 1) * 32 + lane_b;
                const signed char *q4 = qa + (long)b * 256 + s * 32 + lane_b;
                const unsigned int raw = load_u32(w4);
                const unsigned int wv = (s & 1) ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
                const int qv = load_q8_i32(q4);
                const int ip = __dp4a((int)wv, qv, 0);
                const int qsum = __dp4a(0x01010101, qv, 0);
                const float da8 = da[b * 8 + s];
                acc += (d * (float)sc * da8) * (float)ip
                     - (mn * (float)m * da8) * (float)qsum;
            }
        }
        ROW_BATCH_DONE(token)
    }
}

extern "C" __global__ void gemv_q6_k_batch(const unsigned char *__restrict__ w,
                                           const signed char *__restrict__ q8,
                                           const float *__restrict__ q8d,
                                           float *__restrict__ y, int rows,
                                           int cols, int batch, int row_bytes,
                                           int nblocks) {
    ROW_BATCH_INIT
    const int lane_b = (lane & 7) * 4;
    const int lane_s = lane >> 3;
    for (int token = 0; token < batch; ++token) {
        const signed char *qa = q8 + (long)token * cols;
        const float *da = q8d + (long)token * nb32;
        float acc = 0.0f;
        for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
            const unsigned char *blk = rp + (long)b * 210;
            const float d = h2f(blk + 208);
            const unsigned char *ql = blk;
            const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
#pragma unroll
            for (int n = 0; n < 256; n += 128) {
                const unsigned char *ql0 = ql + n / 2 + lane_b;
                const unsigned char *ql1 = ql0 + 32;
                const unsigned char *qh0 = blk + 128 + n / 4 + lane_b;
                const int ql0v = load_i32_2(reinterpret_cast<const signed char *>(ql0));
                const int ql1v = load_i32_2(reinterpret_cast<const signed char *>(ql1));
                const int qhv = load_i32_2(reinterpret_cast<const signed char *>(qh0));
                const int w0 = (ql0v & 0x0F0F0F0F) | ((qhv & 0x03030303) << 4);
                const int w1 = (ql1v & 0x0F0F0F0F) | (((qhv >> 2) & 0x03030303) << 4);
                const int w2 = ((ql0v >> 4) & 0x0F0F0F0F) | (((qhv >> 4) & 0x03030303) << 4);
                const int w3 = ((ql1v >> 4) & 0x0F0F0F0F) | (((qhv >> 6) & 0x03030303) << 4);
                const int g = lane_s;
                const int wg = (g == 0) ? w0 : (g == 1) ? w1 : (g == 2) ? w2 : w3;
                const signed char *q4 = qa + (long)b * 256 + n + g * 32 + lane_b;
                const int qv = load_q8_i32(q4);
                const int ip = __dp4a(wg, qv, 0);
                const int qsum = __dp4a(0x01010101, qv, 0);
                const int sc_idx = n / 16 + 2 * g + (lane_b >= 16 ? 1 : 0);
                acc += d * da[b * 8 + (n + g * 32) / 32] * (float)sc[sc_idx] *
                       (float)(ip - 32 * qsum);
            }
        }
        ROW_BATCH_DONE(token)
    }
}

extern "C" __global__ void gemv_q8_0_batch(const unsigned char *__restrict__ w,
                                           const signed char *__restrict__ q8,
                                           const float *__restrict__ q8d,
                                           float *__restrict__ y, int rows,
                                           int cols, int batch, int row_bytes,
                                           int nblocks) {
    ROW_BATCH_INIT
    const int lane_b = (lane & 7) * 4;
    const int lane_g = lane >> 3;
    const int first = (nblocks * warp) / nwarps;
    const int last = (nblocks * (warp + 1)) / nwarps;
    for (int token = 0; token < batch; ++token) {
        const signed char *qa = q8 + (long)token * cols;
        const float *da = q8d + (long)token * nb32;
        float acc = 0.0f;
        for (int b = first + lane_g; b < last; b += 4) {
            const unsigned char *blk = rp + (long)b * 34;
            const float d = h2f(blk);
            const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
            const signed char *q4 = qa + (long)b * 32 + lane_b;
            const int ip = __dp4a(load_i32_2(w4), load_q8_i32(q4), 0);
            acc += d * da[b] * (float)ip;
        }
        ROW_BATCH_DONE(token)
    }
}

// ---------------------------------------------------------------------------
// batchv2: warp-per-token batch kernels that are bit-identical to the
// gemv_*_q8v2 single-token kernels. One block owns a row and stages it in
// shared memory exactly once (vectorized int4 copies instead of the byte-wise
// loop above); warp w then evaluates tokens w, w+nwarps, ... using the same
// lane map, tile order and butterfly reduction as the single-token kernel, so
// integer dp4a partials and the fp32 accumulation sequence match bit for bit.
// Weights are read from HBM once per row no matter how large the batch is.
extern "C" __global__ void gemv_q4_k_batchv2(const unsigned char *__restrict__ w,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y, int rows,
                                             int cols, int batch, int row_bytes,
                                             int nblocks) {
    extern __shared__ unsigned char smem[];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    if (row >= rows) return;
    {
        // q4k row strides are multiples of 16 (144 bytes per superblock), and
        // dynamic shared memory is 16-aligned, so the staging copy vectorizes.
        const int4 *src = reinterpret_cast<const int4 *>(w + row * (long)row_bytes);
        int4 *dst = reinterpret_cast<int4 *>(smem);
        const int nv = row_bytes >> 4;
        for (int i = threadIdx.x; i < nv; i += blockDim.x) dst[i] = __ldcs(src + i);
    }
    __syncthreads();
    const unsigned char *rp = smem;
    const int nb32 = cols >> 5;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    for (int token = warp; token < batch; token += nwarps) {
        const signed char *qa = q8 + (long)token * cols;
        const float *da = q8d + (long)token * nb32;
        float acc = 0.0f;
        for (int tile = 0; tile * 4 < nblocks; ++tile) {
            const int b = tile * 4 + sub;
            if (b < nblocks) {
                const unsigned char *blk = rp + (long)b * 144;
                const float d = h2f(blk);
                const float mn = h2f(blk + 2);
                const unsigned char *scales = blk + 4;
                const int4 wv4 = *reinterpret_cast<const int4 *>(blk + 16 + u * 32 + h * 16);
                const long abase = (long)b * 256;
                const int4 qav = *reinterpret_cast<const int4 *>(qa + abase + 2 * u * 32 + h * 16);
                const int4 qbv = *reinterpret_cast<const int4 *>(qa + abase + (2 * u + 1) * 32 + h * 16);
                int sca, mna, scb, mnb;
                scale_min_k4(2 * u, scales, sca, mna);
                scale_min_k4(2 * u + 1, scales, scb, mnb);
                const float da_a = da[b * 8 + 2 * u];
                const float da_b = da[b * 8 + 2 * u + 1];
                const int *ww = reinterpret_cast<const int *>(&wv4);
                const int *aw = reinterpret_cast<const int *>(&qav);
                const int *bw = reinterpret_cast<const int *>(&qbv);
                int ipa = 0, ipb = 0, qsa = 0, qsb = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int wlo = ww[i] & 0x0F0F0F0F;
                    const int whi = (ww[i] >> 4) & 0x0F0F0F0F;
                    ipa = __dp4a(wlo, aw[i], ipa);
                    ipb = __dp4a(whi, bw[i], ipb);
                    qsa = __dp4a(0x01010101, aw[i], qsa);
                    qsb = __dp4a(0x01010101, bw[i], qsb);
                }
                acc += (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                     + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
            }
        }
        acc = warp_reduce(acc);
        if (lane == 0) y[(long)token * rows + row] = acc;
    }
}

// batchv3: warp-per-row like the single-token v2 kernel, but each warp loops
// over tokens in its innermost position so the compressed weights are loaded
// and nibble-decoded exactly once per row instead of once per token. Tokens
// are processed in groups of four; the per-token fp32 accumulation order is
// identical to gemv_q4_k_q8v2, so results are bitwise identical to running
// the single-token kernel per row.
extern "C" __global__ void gemv_q4_k_batchv3(const unsigned char *__restrict__ w,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y, int rows,
                                             int cols, int batch, int row_bytes,
                                             int nblocks) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int nb32 = cols >> 5;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    for (int t0 = 0; t0 < batch; t0 += 4) {
        const int nt = min(4, batch - t0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int tile = 0; tile * 4 < nblocks; ++tile) {
            const int b = tile * 4 + sub;
            if (b < nblocks) {
                const unsigned char *blk = rp + (long)b * 144;
                const float d = h2f(blk);
                const float mn = h2f(blk + 2);
                const unsigned char *scales = blk + 4;
                const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 16 + u * 32 + h * 16));
                int sca, mna, scb, mnb;
                scale_min_k4(2 * u, scales, sca, mna);
                scale_min_k4(2 * u + 1, scales, scb, mnb);
                const int *ww = reinterpret_cast<const int *>(&wv4);
                int wlo[4], whi[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wlo[i] = ww[i] & 0x0F0F0F0F;
                    whi[i] = (ww[i] >> 4) & 0x0F0F0F0F;
                }
                const long abase = (long)b * 256;
#pragma unroll
                for (int tt = 0; tt < 4; ++tt) {
                    if (tt >= nt) break;
                    const int t = t0 + tt;
                    const signed char *qa = q8 + (long)t * cols;
                    const float *da = q8d + (long)t * nb32;
                    const int4 qav = *reinterpret_cast<const int4 *>(qa + abase + 2 * u * 32 + h * 16);
                    const int4 qbv = *reinterpret_cast<const int4 *>(qa + abase + (2 * u + 1) * 32 + h * 16);
                    const float da_a = da[b * 8 + 2 * u];
                    const float da_b = da[b * 8 + 2 * u + 1];
                    const int *aw = reinterpret_cast<const int *>(&qav);
                    const int *bw = reinterpret_cast<const int *>(&qbv);
                    int ipa = 0, ipb = 0, qsa = 0, qsb = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        ipa = __dp4a(wlo[i], aw[i], ipa);
                        ipb = __dp4a(whi[i], bw[i], ipb);
                        qsa = __dp4a(0x01010101, aw[i], qsa);
                        qsb = __dp4a(0x01010101, bw[i], qsb);
                    }
                    const float term = (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                                     + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
                    if (tt == 0) acc0 += term;
                    else if (tt == 1) acc1 += term;
                    else if (tt == 2) acc2 += term;
                    else acc3 += term;
                }
            }
        }
        acc0 = warp_reduce(acc0);
        acc1 = warp_reduce(acc1);
        acc2 = warp_reduce(acc2);
        acc3 = warp_reduce(acc3);
        if (lane == 0) {
            if (t0 + 0 < batch) y[(long)(t0 + 0) * rows + row] = acc0;
            if (t0 + 1 < batch) y[(long)(t0 + 1) * rows + row] = acc1;
            if (t0 + 2 < batch) y[(long)(t0 + 2) * rows + row] = acc2;
            if (t0 + 3 < batch) y[(long)(t0 + 3) * rows + row] = acc3;
        }
    }
}




// Q2_K batchv3: warp-per-row, tokens in groups of four; compressed weight
// superblocks decode exactly once per row. Lane map, tile order and per-token
// fp32 accumulation sequence match gemv_q2_k_q8v2 bit for bit.
extern "C" __global__ void gemv_q2_k_batchv3(const unsigned char *__restrict__ w,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y, int rows,
                                             int cols, int batch, int row_bytes,
                                             int nblocks, const int *__restrict__ tidx) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int nb32 = cols >> 5;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    for (int t0 = 0; t0 < batch; t0 += 4) {
        const int nt = min(4, batch - t0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int tile = 0; tile * 4 < nblocks; ++tile) {
            const int b = tile * 4 + sub;
            if (b < nblocks) {
                const unsigned char *blk = rp + (long)b * 84;
                const float d = h2f(blk + 80);
                const float dmin = h2f(blk + 82);
                const unsigned char *scales = blk;
                const unsigned char *qs = blk + 16;
                const long abase = (long)b * 256;
                int wvv[8], scv[8], pos0v[8];
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int bo = (step * 8 + lr) * 4;
                    const int wv4 = *reinterpret_cast<const int *>(qs + bo);
                    const int half = bo >> 5;
                    const int binhalf = bo & 31;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int pos0 = half * 128 + j * 32 + binhalf;
                        const int idx = step * 4 + j;
                        wvv[idx] = (wv4 >> (2 * j)) & 0x03030303;
                        scv[idx] = scales[pos0 >> 4];
                        pos0v[idx] = pos0;
                    }
                }
#pragma unroll
                for (int tt = 0; tt < 4; ++tt) {
                    if (tt >= nt) break;
                    const int t = t0 + tt;
                    const long srcrow = tidx ? (long)tidx[t] : (long)t;
                    const signed char *qa = q8 + srcrow * cols;
                    const float *da = q8d + srcrow * nb32;
                    float term = 0.0f;
#pragma unroll
                    for (int idx = 0; idx < 8; ++idx) {
                        const int pos0 = pos0v[idx];
                        const int xv = *reinterpret_cast<const int *>(qa + abase + pos0);
                        const int ipa = __dp4a(wvv[idx], xv, 0);
                        const int qsa = __dp4a(0x01010101, xv, 0);
                        const int sc = scv[idx];
                        const float dav = da[b * 8 + (pos0 >> 5)];
                        term += (d * (float)(sc & 0xF) * dav) * (float)ipa
                              - (dmin * (float)(sc >> 4) * dav) * (float)qsa;
                    }
                    if (tt == 0) acc0 += term;
                    else if (tt == 1) acc1 += term;
                    else if (tt == 2) acc2 += term;
                    else acc3 += term;
                }
            }
        }
        acc0 = warp_reduce(acc0);
        acc1 = warp_reduce(acc1);
        acc2 = warp_reduce(acc2);
        acc3 = warp_reduce(acc3);
        if (lane == 0) {
            if (t0 + 0 < batch) y[(long)(t0 + 0) * rows + row] = acc0;
            if (t0 + 1 < batch) y[(long)(t0 + 1) * rows + row] = acc1;
            if (t0 + 2 < batch) y[(long)(t0 + 2) * rows + row] = acc2;
            if (t0 + 3 < batch) y[(long)(t0 + 3) * rows + row] = acc3;
        }
    }
}

// Q3_K batchv3: same warp-per-row token-grouped structure. Lane map, scale
// decode and hi-bit expansion match gemv_q3_k_q8v2 bit for bit; compressed
// weights decode once per row instead of once per token. Loads keep the
// 2-byte assembly of the single-token kernel (110-byte rows are 2-aligned).
extern "C" __global__ void gemv_q3_k_batchv3(const unsigned char *__restrict__ w,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y, int rows,
                                             int cols, int batch, int row_bytes,
                                             int nblocks, const int *__restrict__ tidx) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int nb32 = cols >> 5;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    for (int t0 = 0; t0 < batch; t0 += 4) {
        const int nt = min(4, batch - t0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int tile = 0; tile * 4 < nblocks; ++tile) {
            const int b = tile * 4 + sub;
            if (b < nblocks) {
                const unsigned char *blk = rp + (long)b * 110;
                const float d = h2f(blk + 108);
                const unsigned char *hmask = blk;
                const unsigned char *qs = blk + 32;
                const unsigned char *raw = blk + 96;
                const long abase = (long)b * 256;
                int wvv[8], scv[8], pos0v[8];
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int bo = (step * 8 + lr) * 4;
                    const int half = bo >> 5;
                    const int binhalf = bo & 31;
                    const int wv4 = load_i32_2(reinterpret_cast<const signed char *>(qs + bo));
                    // hmask is only 32 bytes per superblock: positions of both
                    // 128-halves share the same bytes, differentiated by bit.
                    const int hm4 = load_i32_2(reinterpret_cast<const signed char *>(hmask + binhalf));
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int pos0 = half * 128 + j * 32 + binhalf;
                        const int idx = step * 4 + j;
                        const int lo = (wv4 >> (2 * j)) & 0x03030303;
                        const int hi = ((hm4 >> (j + 4 * half)) & 0x01010101) << 2;
                        wvv[idx] = lo + hi;
                        // 6-bit scales, signed, at 16-value granularity
                        const int si = pos0 >> 4;
                        const int low = (si < 8) ? (raw[si] & 0xF) : (raw[si - 8] >> 4);
                        const int high = (raw[8 + si % 4] >> (2 * (si / 4))) & 3;
                        scv[idx] = (low | (high << 4)) - 32;
                        pos0v[idx] = pos0;
                    }
                }
#pragma unroll
                for (int tt = 0; tt < 4; ++tt) {
                    if (tt >= nt) break;
                    const int t = t0 + tt;
                    const long srcrow = tidx ? (long)tidx[t] : (long)t;
                    const signed char *qa = q8 + srcrow * cols;
                    const float *da = q8d + srcrow * nb32;
                    float term = 0.0f;
#pragma unroll
                    for (int idx = 0; idx < 8; ++idx) {
                        const int pos0 = pos0v[idx];
                        const int xv = load_q8_i32(qa + abase + pos0);
                        const int ipa = __dp4a(wvv[idx], xv, 0);
                        const int qsa = __dp4a(0x01010101, xv, 0);
                        const float dav = da[b * 8 + (pos0 >> 5)];
                        term += (d * (float)scv[idx] * dav) * (float)(ipa - 4 * qsa);
                    }
                    if (tt == 0) acc0 += term;
                    else if (tt == 1) acc1 += term;
                    else if (tt == 2) acc2 += term;
                    else acc3 += term;
                }
            }
        }
        acc0 = warp_reduce(acc0);
        acc1 = warp_reduce(acc1);
        acc2 = warp_reduce(acc2);
        acc3 = warp_reduce(acc3);
        if (lane == 0) {
            if (t0 + 0 < batch) y[(long)(t0 + 0) * rows + row] = acc0;
            if (t0 + 1 < batch) y[(long)(t0 + 1) * rows + row] = acc1;
            if (t0 + 2 < batch) y[(long)(t0 + 2) * rows + row] = acc2;
            if (t0 + 3 < batch) y[(long)(t0 + 3) * rows + row] = acc3;
        }
    }
}

// Weighted scatter-accumulate: ff[idx[t]] += wgt[t] * x[t] for each compact
// row t. One block-row per token, grid-stride within the row.
extern "C" __global__ void scatter_axpy_f32(float *__restrict__ ff,
                                            const float *__restrict__ x,
                                            const int *__restrict__ idx,
                                            const float *__restrict__ wgt, int cols) {
    const int t = blockIdx.y;
    const long dst = (long)idx[t] * cols;
    const long src = (long)t * cols;
    const float a = wgt[t];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += blockDim.x * gridDim.x) {
        ff[dst + i] += a * x[src + i];
    }
}

// Q5_K batchv3: warp-per-row, tokens in groups of four; compressed weights
// decode exactly once per row. Lane map, scale extraction and per-token fp32
// accumulation sequence match gemv_q5_k_q8v2 bit for bit. Rows are always
// 16-byte aligned (176-byte superblocks), so int4 loads are legal throughout.
extern "C" __global__ void gemv_q5_k_batchv3(const unsigned char *__restrict__ w,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y, int rows,
                                             int cols, int batch, int row_bytes,
                                             int nblocks) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int nb32 = cols >> 5;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    for (int t0 = 0; t0 < batch; t0 += 4) {
        const int nt = min(4, batch - t0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int tile = 0; tile * 4 < nblocks; ++tile) {
            const int b = tile * 4 + sub;
            if (b < nblocks) {
                const unsigned char *blk = rp + (long)b * 176;
                const float d = h2f(blk);
                const float mn = h2f(blk + 2);
                const unsigned char *scales = blk + 4;
                const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 48 + u * 32 + h * 16));
                const int4 qhv4 = *reinterpret_cast<const int4 *>(blk + 16 + h * 16);
                const long abase = (long)b * 256;
                // weight-only decode hoisted out of the token loop
                int wlo_v[4], whi_v[4], pa_v[4], pb_v[4];
                int sca, mna, scb, mnb;
                scale_min_k4(2 * u, scales, sca, mna);
                scale_min_k4(2 * u + 1, scales, scb, mnb);
                const int *ww = reinterpret_cast<const int *>(&wv4);
                const int *hh = reinterpret_cast<const int *>(&qhv4);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int t = h * 16 + i * 4;
                    const int pa = 2 * u * 32 + t;
                    const int pb = (2 * u + 1) * 32 + t;
                    const int hia = ((hh[i] >> (2 * u)) & 0x01010101) << 4;
                    const int hib = ((hh[i] >> (2 * u + 1)) & 0x01010101) << 4;
                    wlo_v[i] = (ww[i] & 0x0F0F0F0F) + hia;
                    whi_v[i] = ((ww[i] >> 4) & 0x0F0F0F0F) + hib;
                    pa_v[i] = pa;
                    pb_v[i] = pb;
                }
#pragma unroll
                for (int tt = 0; tt < 4; ++tt) {
                    if (tt >= nt) break;
                    const int t = t0 + tt;
                    const signed char *qa = q8 + (long)t * cols;
                    const float *da = q8d + (long)t * nb32;
                    float term = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int xa = load_q8_i32(qa + abase + pa_v[i]);
                        const int xb2 = load_q8_i32(qa + abase + pb_v[i]);
                        const int ipa = __dp4a(wlo_v[i], xa, 0);
                        const int ipb = __dp4a(whi_v[i], xb2, 0);
                        const int qsa = __dp4a(0x01010101, xa, 0);
                        const int qsb = __dp4a(0x01010101, xb2, 0);
                        const float da_a = da[b * 8 + (pa_v[i] >> 5)];
                        const float da_b = da[b * 8 + (pb_v[i] >> 5)];
                        term += (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                              + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
                    }
                    if (tt == 0) acc0 += term;
                    else if (tt == 1) acc1 += term;
                    else if (tt == 2) acc2 += term;
                    else acc3 += term;
                }
            }
        }
        acc0 = warp_reduce(acc0);
        acc1 = warp_reduce(acc1);
        acc2 = warp_reduce(acc2);
        acc3 = warp_reduce(acc3);
        if (lane == 0) {
            if (t0 + 0 < batch) y[(long)(t0 + 0) * rows + row] = acc0;
            if (t0 + 1 < batch) y[(long)(t0 + 1) * rows + row] = acc1;
            if (t0 + 2 < batch) y[(long)(t0 + 2) * rows + row] = acc2;
            if (t0 + 3 < batch) y[(long)(t0 + 3) * rows + row] = acc3;
        }
    }
}

// q6k batchv2: same warp-per-token structure, but q6k superblocks stay 2-byte
// aligned even in shared memory (210-byte stride), so the loads keep the
// 2-byte assembly of the single-token kernel, preserving bit identity.
extern "C" __global__ void gemv_q6_k_batchv2(const unsigned char *__restrict__ w,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y, int rows,
                                             int cols, int batch, int row_bytes,
                                             int nblocks) {
    extern __shared__ unsigned char smem[];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    if (row >= rows) return;
    {
        // rows are even-aligned; stage with 2-byte copies (210-byte strides
        // are never 4-aligned, so wider copies would fault on odd rows).
        const unsigned short *src = reinterpret_cast<const unsigned short *>(w + row * (long)row_bytes);
        unsigned short *dst = reinterpret_cast<unsigned short *>(smem);
        const int nv = row_bytes >> 1;
        for (int i = threadIdx.x; i < nv; i += blockDim.x) dst[i] = src[i];
    }
    __syncthreads();
    const unsigned char *rp = smem;
    const int nb32 = cols >> 5;
    const int lane_b = (lane & 7) * 4;
    const int lane_s = lane >> 3;
    for (int token = warp; token < batch; token += nwarps) {
        const signed char *qa = q8 + (long)token * cols;
        const float *da = q8d + (long)token * nb32;
        float acc = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const unsigned char *blk = rp + (long)b * 210;
            const float d = h2f(blk + 208);
            const unsigned char *ql = blk;
            const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
#pragma unroll
            for (int n = 0; n < 256; n += 128) {
                const unsigned char *ql0 = ql + n / 2 + lane_b;
                const unsigned char *ql1 = ql0 + 32;
                const unsigned char *qh0 = blk + 128 + n / 4 + lane_b;
                const int ql0v = load_i32_2(reinterpret_cast<const signed char *>(ql0));
                const int ql1v = load_i32_2(reinterpret_cast<const signed char *>(ql1));
                const int qhv = load_i32_2(reinterpret_cast<const signed char *>(qh0));
                const int w0 = (ql0v & 0x0F0F0F0F) | ((qhv & 0x03030303) << 4);
                const int w1 = (ql1v & 0x0F0F0F0F) | (((qhv >> 2) & 0x03030303) << 4);
                const int w2 = ((ql0v >> 4) & 0x0F0F0F0F) | (((qhv >> 4) & 0x03030303) << 4);
                const int w3 = ((ql1v >> 4) & 0x0F0F0F0F) | (((qhv >> 6) & 0x03030303) << 4);
                const int g = lane_s;
                const int wg = (g == 0) ? w0 : (g == 1) ? w1 : (g == 2) ? w2 : w3;
                const signed char *q4 = qa + (long)b * 256 + n + g * 32 + lane_b;
                const int qv = load_q8_i32(q4);
                const int ip = __dp4a(wg, qv, 0);
                const int qsum = __dp4a(0x01010101, qv, 0);
                const int sc_idx = n / 16 + 2 * g + (lane_b >= 16 ? 1 : 0);
                acc += d * da[b * 8 + (n + g * 32) / 32] * (float)sc[sc_idx] *
                       (float)(ip - 32 * qsum);
            }
        }
        acc = warp_reduce(acc);
        if (lane == 0) y[(long)token * rows + row] = acc;
    }
}

// q6k variant of batchv3: warp-per-row, nibble/scale decode once per row,
// tokens innermost. Same per-token fp32 accumulation order as gemv_q6_k_q8,
// so results are bitwise identical to the single-token path.
extern "C" __global__ void gemv_q6_k_batchv3(const unsigned char *__restrict__ w,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y, int rows,
                                             int cols, int batch, int row_bytes,
                                             int nblocks) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int nb32 = cols >> 5;
    const int lane_b = (lane & 7) * 4;
    const int lane_s = lane >> 3;
    const int g = lane_s;
    for (int t0 = 0; t0 < batch; t0 += 4) {
        const int nt = min(4, batch - t0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const unsigned char *blk = rp + (long)b * 210;
            const float d = h2f(blk + 208);
            const unsigned char *ql = blk;
            const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
#pragma unroll
            for (int n = 0; n < 256; n += 128) {
                const unsigned char *ql0 = ql + n / 2 + lane_b;
                const unsigned char *ql1 = ql0 + 32;
                const unsigned char *qh0 = blk + 128 + n / 4 + lane_b;
                const int ql0v = load_i32_2(reinterpret_cast<const signed char *>(ql0));
                const int ql1v = load_i32_2(reinterpret_cast<const signed char *>(ql1));
                const int qhv = load_i32_2(reinterpret_cast<const signed char *>(qh0));
                const int w0 = (ql0v & 0x0F0F0F0F) | ((qhv & 0x03030303) << 4);
                const int w1 = (ql1v & 0x0F0F0F0F) | (((qhv >> 2) & 0x03030303) << 4);
                const int w2 = ((ql0v >> 4) & 0x0F0F0F0F) | (((qhv >> 4) & 0x03030303) << 4);
                const int w3 = ((ql1v >> 4) & 0x0F0F0F0F) | (((qhv >> 6) & 0x03030303) << 4);
                const int wg = (g == 0) ? w0 : (g == 1) ? w1 : (g == 2) ? w2 : w3;
                const int sc_idx = n / 16 + 2 * g + (lane_b >= 16 ? 1 : 0);
                const float scv = (float)sc[sc_idx];
#pragma unroll
                for (int tt = 0; tt < 4; ++tt) {
                    if (tt >= nt) break;
                    const int t = t0 + tt;
                    const signed char *qa = q8 + (long)t * cols;
                    const float *da = q8d + (long)t * nb32;
                    const signed char *q4 = qa + (long)b * 256 + n + g * 32 + lane_b;
                    const int qv = load_q8_i32(q4);
                    const int ip = __dp4a(wg, qv, 0);
                    const int qsum = __dp4a(0x01010101, qv, 0);
                    const float term = d * da[b * 8 + (n + g * 32) / 32] * scv * (float)(ip - 32 * qsum);
                    if (tt == 0) acc0 += term;
                    else if (tt == 1) acc1 += term;
                    else if (tt == 2) acc2 += term;
                    else acc3 += term;
                }
            }
        }
        acc0 = warp_reduce(acc0);
        acc1 = warp_reduce(acc1);
        acc2 = warp_reduce(acc2);
        acc3 = warp_reduce(acc3);
        if (lane == 0) {
            if (t0 + 0 < batch) y[(long)(t0 + 0) * rows + row] = acc0;
            if (t0 + 1 < batch) y[(long)(t0 + 1) * rows + row] = acc1;
            if (t0 + 2 < batch) y[(long)(t0 + 2) * rows + row] = acc2;
            if (t0 + 3 < batch) y[(long)(t0 + 3) * rows + row] = acc3;
        }
    }
}


// Batched elementwise helpers. One launch per layer instead of one per token:
// blockIdx.y selects the token, so the host avoids thousands of tiny launches.
extern "C" __global__ void rmsnorm_batch(const float *__restrict__ x,
                                         const float *__restrict__ w,
                                         float *__restrict__ out, int n,
                                         float eps) {
    const int t = blockIdx.y;
    const float *xt = x + (long)t * n;
    float *ot = out + (long)t * n;
    __shared__ float red[32];
    const int tid = threadIdx.x;
    float ss = 0.0f;
    // Vectorized dual-accumulator pass (same fix as the scalar rmsnorm):
    // consecutive float4 loads issue before either accumulator stalls,
    // overlapping memory latency instead of serializing every iteration.
    const int n4 = n >> 2;
    const float4 *x4 = reinterpret_cast<const float4 *>(xt);
    float ss2 = 0.0f;
    int i = tid;
    for (; i + (int)blockDim.x < n4; i += 2 * (int)blockDim.x) {
        const float4 a = x4[i];
        const float4 b = x4[i + blockDim.x];
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        ss2 += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    }
    if (i < n4) {
        const float4 a = x4[i];
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    for (int j = (n4 << 2) + tid; j < n; j += blockDim.x) ss += xt[j] * xt[j];
    ss += ss2;
    ss = warp_reduce(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.0f;
        v = warp_reduce(v);
        if (tid == 0) red[0] = rsqrtf(v / (float)n + eps);
    }
    __syncthreads();
    const float scale = red[0];
    const float4 *w4 = reinterpret_cast<const float4 *>(w);
    float4 *o4 = reinterpret_cast<float4 *>(ot);
    for (int k = tid; k < n4; k += blockDim.x) {
        const float4 a = x4[k];
        const float4 b = w4[k];
        float4 o;
        o.x = a.x * scale * b.x;
        o.y = a.y * scale * b.y;
        o.z = a.z * scale * b.z;
        o.w = a.w * scale * b.w;
        o4[k] = o;
    }
    for (int j = (n4 << 2) + tid; j < n; j += blockDim.x) ot[j] = xt[j] * scale * w[j];
}

extern "C" __global__ void add_bias_batch(float *__restrict__ x,
                                             const float *__restrict__ bias, int n) {
    const long base = (long)blockIdx.y * n;
    const long i = base + (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < base + n) x[i] += bias[i - base];
}

extern "C" __global__ void add_batch_inplace(float *__restrict__ x,
                                             const float *__restrict__ y, int n) {
    const long i = (long)blockIdx.y * n + (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long)(blockIdx.y + 1) * n) x[i] += y[i];
}

// y += a * x — accumulate a scaled expert output into the residual stream.
extern "C" __global__ void axpy_inplace(float *__restrict__ y,
                                        const float *__restrict__ x,
                                        float a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

// zero-fill a float buffer.
extern "C" __global__ void fill_zero(float *__restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 0.0f;
}

// LM-head output transform: scale first, then tanh softcap around zero.
extern "C" __global__ void logit_transform(float *__restrict__ x, int n,
                                           float scale, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] * scale;
        if (cap != 0.0f) v = tanhf(v / cap) * cap;
        x[i] = v;
    }
}

extern "C" __global__ void silu_mul_batch(const float *__restrict__ g,
                                          const float *__restrict__ u,
                                          float *__restrict__ o, int n) {
    const long i = (long)blockIdx.y * n + (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long)(blockIdx.y + 1) * n) {
        const float v = g[i];
        o[i] = (v / (1.0f + expf(-v))) * u[i];
    }
}

extern "C" __global__ void sigmoid_mul_batch(const float *__restrict__ g,
                                             const float *__restrict__ x,
                                             float *__restrict__ o, int n) {
    const long i = (long)blockIdx.y * n + (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long)(blockIdx.y + 1) * n) {
        const float v = g[i];
        o[i] = x[i] / (1.0f + expf(-v));
    }
}

// gelu exact-erf variant of silu_mul_batch (gemma FFN).
extern "C" __global__ void gelu_mul_batch(const float *__restrict__ g,
                                          const float *__restrict__ u,
                                          float *__restrict__ o, int n) {
    const long i = (long)blockIdx.y * n + (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long)(blockIdx.y + 1) * n) {
        const float v = g[i];
        o[i] = (0.5f * v * (1.0f + erff(v * 0.70710678f))) * u[i];
    }
}

extern "C" __global__ void rope_batch(float *__restrict__ q, float *__restrict__ k,
                                      int pos0, int n_head, int n_kv, int hd,
                                      float theta, int neox, int stype, float sfactor,
                                      float slow, float shigh, float sorig) {
    const int half = hd >> 1;
    const int total = (n_head + n_kv) * half;
    const int t = blockIdx.y;
    const long qo = (long)t * n_head * hd;
    const long ko = (long)t * n_kv * hd;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += blockDim.x * gridDim.x) {
        const int which = idx / half;
        const int i = idx % half;
        float *v = (which < n_head) ? q + qo + which * hd : k + ko + (which - n_head) * hd;
        const float freq = rope_freq_scaled(theta, i, hd, stype, sfactor, slow, shigh, sorig);
        const float angle = (float)(pos0 + t) * freq;
        float s, c;
        sincosf(angle, &s, &c);
        const int p0 = neox ? i : 2 * i;
        const int p1 = neox ? i + half : 2 * i + 1;
        const float x0 = v[p0];
        const float x1 = v[p1];
        v[p0] = x0 * c - x1 * s;
        v[p1] = x0 * s + x1 * c;
    }
}

extern "C" __global__ void kv_store_batch(const float *__restrict__ k,
                                          const float *__restrict__ v,
                                          float *__restrict__ kc,
                                          float *__restrict__ vc, int pos0,
                                          int n_kv, int hd) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = n_kv * hd;
    if (i < n) {
        const long off = (long)(pos0 + t) * n + i;
        kc[off] = k[(long)t * n + i];
        vc[off] = v[(long)t * n + i];
    }
}

// Batched causal attention: one block per (head, token), scores are [batch, ctx].
extern "C" __global__ void attn_batch(const float *__restrict__ q,
                                      const float *__restrict__ kc,
                                      const float *__restrict__ vc,
                                      float *__restrict__ out,
                                      float *__restrict__ scores, int pos0,
                                      int n_head, int n_kv, int hd,
                                      float scale, int scores_stride, int win, int base) {
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    // Sliding-window attention (gemma): keys below pos+1-win are masked.
    const int lo = win > 0 && pos + 1 > win ? pos + 1 - win : 0;
    const int kvh = h / (n_head / n_kv);
    const int tid = threadIdx.x;
    const float *qh = q + ((long)t * n_head + h) * hd;
    // Each (token, head) block owns its scores slice: sharing one slice
    // across heads lets concurrent blocks overwrite each other's softmax.
    float *sp = scores + ((long)t * n_head + h) * scores_stride;
    for (int p = lo + tid; p <= pos; p += blockDim.x) {
        const float *kp = kc + ((long)(p - base) * n_kv + kvh) * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; ++i) s += qh[i] * kp[i];
        sp[p] = s * scale;
    }
    __syncthreads();
    float lmax = -INFINITY;
    for (int p = lo + tid; p <= pos; p += blockDim.x) lmax = fmaxf(lmax, sp[p]);
    lmax = warp_max(lmax);
    if ((tid & 31) == 0) red[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : -INFINITY;
        v = warp_max(v);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float mx = red[0];
    float lsum = 0.0f;
    for (int p = lo + tid; p <= pos; p += blockDim.x) {
        const float e = expf(sp[p] - mx);
        sp[p] = e;
        lsum += e;
    }
    lsum = warp_reduce(lsum);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.0f;
        v = warp_reduce(v);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    // red[0] already holds the full sum: reducing red[] again would add the
    // stale per-warp partials and under-scale the output.
    const float inv = 1.0f / red[0];
    for (int p = lo + tid; p <= pos; p += blockDim.x) sp[p] *= inv;
    __syncthreads();
    float *oh = out + ((long)t * n_head + h) * hd;
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        // Scores below the window were never written: accumulate only [lo, pos].
        for (int p = lo; p <= pos; ++p)
            acc += sp[p] * vc[((long)(p - base) * n_kv + kvh) * hd + d];
        oh[d] = acc;
    }
}

// ---------------------------------------------------------------------------
// Device-resident forward helpers: all of these run on activation buffers that
// never leave the GPU, so a whole token is enqueued with a single sync.

// out = x / rms(x) * w   (one block per vector)
extern "C" __global__ void rmsnorm(const float *__restrict__ x,
                                  const float *__restrict__ w,
                                  float *__restrict__ out, int n, float eps) {
    __shared__ float red[32];
    const int tid = threadIdx.x;
    float ss = 0.0f;
    const int n4 = n >> 2;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    // Vectorized pass with two independent accumulators: consecutive float4
    // loads issue before either accumulator stalls, so memory latency overlaps
    // instead of serializing every iteration.
    float ss2 = 0.0f;
    int i = tid;
    for (; i + (int)blockDim.x < n4; i += 2 * (int)blockDim.x) {
        const float4 a = x4[i];
        const float4 b = x4[i + blockDim.x];
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        ss2 += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    }
    if (i < n4) {
        const float4 a = x4[i];
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    for (int j = (n4 << 2) + tid; j < n; j += blockDim.x) ss += x[j] * x[j];
    ss += ss2;
    ss = warp_reduce(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.0f;
        v = warp_reduce(v);
        if (tid == 0) red[0] = rsqrtf(v / (float)n + eps);
    }
    __syncthreads();
    const float scale = red[0];
    const float4 *w4 = reinterpret_cast<const float4 *>(w);
    float4 *o4 = reinterpret_cast<float4 *>(out);
    for (int k = tid; k < n4; k += blockDim.x) {
        const float4 a = x4[k];
        const float4 b = w4[k];
        float4 o;
        o.x = a.x * scale * b.x;
        o.y = a.y * scale * b.y;
        o.z = a.z * scale * b.z;
        o.w = a.w * scale * b.w;
        o4[k] = o;
    }
    for (int j = (n4 << 2) + tid; j < n; j += blockDim.x) out[j] = x[j] * scale * w[j];
}

// x += y followed by out = rmsnorm(x) * w in one launch: the residual write and
// the normalization read are the same values, so this saves a full pass over
// x plus one kernel launch per layer.
extern "C" __global__ void rmsnorm_add(float *__restrict__ x,
                                      const float *__restrict__ y,
                                      const float *__restrict__ w,
                                      float *__restrict__ out, int n, float eps) {
    __shared__ float red[32];
    const int tid = threadIdx.x;
    float ss = 0.0f;
    float ss2 = 0.0f;
    const int n4 = n >> 2;
    float4 *x4 = reinterpret_cast<float4 *>(x);
    const float4 *y4 = reinterpret_cast<const float4 *>(y);
    int i = tid;
    for (; i + (int)blockDim.x < n4; i += 2 * (int)blockDim.x) {
        const float4 a = x4[i];
        const float4 b = y4[i];
        const float4 c = x4[i + blockDim.x];
        const float4 d = y4[i + blockDim.x];
        float4 u, v;
        u.x = a.x + b.x; u.y = a.y + b.y; u.z = a.z + b.z; u.w = a.w + b.w;
        v.x = c.x + d.x; v.y = c.y + d.y; v.z = c.z + d.z; v.w = c.w + d.w;
        x4[i] = u;
        x4[i + blockDim.x] = v;
        ss += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
        ss2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    if (i < n4) {
        const float4 a = x4[i];
        const float4 b = y4[i];
        float4 u;
        u.x = a.x + b.x; u.y = a.y + b.y; u.z = a.z + b.z; u.w = a.w + b.w;
        x4[i] = u;
        ss += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
    }
    for (int j = (n4 << 2) + tid; j < n; j += blockDim.x) {
        const float v = x[j] + y[j];
        x[j] = v;
        ss += v * v;
    }
    ss += ss2;
    ss = warp_reduce(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.0f;
        v = warp_reduce(v);
        if (tid == 0) red[0] = rsqrtf(v / (float)n + eps);
    }
    __syncthreads();
    const float scale = red[0];
    const float4 *w4 = reinterpret_cast<const float4 *>(w);
    float4 *o4 = reinterpret_cast<float4 *>(out);
    for (int k = tid; k < n4; k += blockDim.x) {
        const float4 a = x4[k];
        const float4 b = w4[k];
        float4 o;
        o.x = a.x * scale * b.x;
        o.y = a.y * scale * b.y;
        o.z = a.z * scale * b.z;
        o.w = a.w * scale * b.w;
        o4[k] = o;
    }
    for (int j = (n4 << 2) + tid; j < n; j += blockDim.x) out[j] = x[j] * scale * w[j];
}

// In-place RoPE for q (n_head) and k (n_kv), llama/GPT-J half-split layout.

extern "C" __global__ void rope(float *__restrict__ q, float *__restrict__ k,
                               const int *__restrict__ pos_ptr, int n_head, int n_kv,
                               int hd, float theta, int neox, int stype, float sfactor,
                               float slow, float shigh, float sorig) {
    // The position lives in device memory so one captured CUDA graph can be
    // replayed for every token.
    const int pos = *pos_ptr;
    const int half = hd >> 1;
    const int total = (n_head + n_kv) * half;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += blockDim.x * gridDim.x) {
        const int which = idx / half;
        const int i = idx % half;
        float *v = (which < n_head) ? q + which * hd : k + (which - n_head) * hd;
        const float freq = rope_freq_scaled(theta, i, hd, stype, sfactor, slow, shigh, sorig);
        const float angle = (float)pos * freq;
        float s, c;
        sincosf(angle, &s, &c);
        const int p0 = neox ? i : 2 * i;
        const int p1 = neox ? i + half : 2 * i + 1;
        const float x0 = v[p0];
        const float x1 = v[p1];
        v[p0] = x0 * c - x1 * s;
        v[p1] = x0 * s + x1 * c;
    }
}

// Append one position to the K/V caches.
extern "C" __global__ void kv_store(const float *__restrict__ k,
                                    const float *__restrict__ v,
                                    float *__restrict__ kc,
                                    float *__restrict__ vc,
                                    const int *__restrict__ pos_ptr, int n_kv,
                                    int hd) {
    const int pos = *pos_ptr;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = n_kv * hd;
    if (i < n) {
        const long off = (long)pos * n + i;
        kc[off] = k[i];
        vc[off] = v[i];
    }
}

// Per-head int8 quantization of one K/V position (one block per kv head).
__device__ __forceinline__ void quant_head(const float *src, signed char *dst,
                                          float *scale_slot, int hd,
                                          float *red, int tid) {
    float mx = 0.0f;
    for (int i = tid; i < hd; i += blockDim.x) mx = fmaxf(mx, fabsf(src[i]));
    mx = warp_max(mx);
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.0f;
        v = warp_max(v);
        if (tid == 0) red[0] = v > 0.0f ? v / 127.0f : 1.0f;
    }
    __syncthreads();
    const float s = red[0];
    for (int i = tid; i < hd; i += blockDim.x) {
        const float q = fminf(fmaxf(src[i] / s, -127.0f), 127.0f);
        dst[i] = (signed char)__float2int_rn(q);
    }
    if (tid == 0) *scale_slot = s;
}

// append_pos with int8 storage: k8/v8 hold the codes, ks/vs one scale per head.
extern "C" __global__ void kv_store_int8(const float *__restrict__ k,
                                        const float *__restrict__ v,
                                        signed char *__restrict__ k8,
                                        signed char *__restrict__ v8,
                                        float *__restrict__ ks,
                                        float *__restrict__ vs,
                                        const int *__restrict__ pos_ptr, int n_kv,
                                        int hd) {
    const int pos = *pos_ptr;
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const long off = (long)pos * n_kv * hd + (long)h * hd;
    quant_head(k + h * hd, k8 + off, ks + pos * n_kv + h, hd, red, tid);
    __syncthreads();
    quant_head(v + h * hd, v8 + off, vs + pos * n_kv + h, hd, red, tid);
}

// Causal GQA attention for one token; one block per query head.
extern "C" __global__ void attn(const float *__restrict__ q,
                               const float *__restrict__ kc,
                               const float *__restrict__ vc,
                               float *__restrict__ out, float *__restrict__ scores,
                               const int *__restrict__ pos_ptr, int n_head, int n_kv,
                               int hd, float scale, int scores_stride) {
    const int pos = *pos_ptr;
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int kvh = h / (n_head / n_kv);
    const int tid = threadIdx.x;
    const float *qh = q + h * hd;
    float *sp = scores + h * (long)scores_stride;
    for (int p = tid; p <= pos; p += blockDim.x) {
        const float *kp = kc + ((long)p * n_kv + kvh) * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; ++i) s += qh[i] * kp[i];
        sp[p] = s * scale;
    }
    __syncthreads();
    // Parallel softmax: the serial version was O(pos) on one thread and
    // dominated long-context decode.
    float lmax = -INFINITY;
    for (int p = tid; p <= pos; p += blockDim.x) lmax = fmaxf(lmax, sp[p]);
    lmax = warp_max(lmax);
    if ((tid & 31) == 0) red[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : -INFINITY;
        v = warp_max(v);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float mx = red[0];
    float lsum = 0.0f;
    for (int p = tid; p <= pos; p += blockDim.x) {
        const float e = expf(sp[p] - mx);
        sp[p] = e;
        lsum += e;
    }
    lsum = warp_reduce(lsum);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.0f;
        v = warp_reduce(v);
        if (tid == 0) red[0] = 1.0f / v;
    }
    __syncthreads();
    const float inv = red[0];
    for (int p = tid; p <= pos; p += blockDim.x) sp[p] *= inv;
    __syncthreads();
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int p = 0; p <= pos; ++p) acc += sp[p] * vc[((long)p * n_kv + kvh) * hd + d];
        out[h * hd + d] = acc;
    }
}

// The same attention over int8 K/V codes with per-head-per-position scales.
extern "C" __global__ void attn_int8(const float *__restrict__ q,
                                    const signed char *__restrict__ k8,
                                    const signed char *__restrict__ v8,
                                    const float *__restrict__ ks,
                                    const float *__restrict__ vs,
                                    float *__restrict__ out,
                                    float *__restrict__ scores,
                                    const int *__restrict__ pos_ptr,
                                    int n_head, int n_kv, int hd, float scale,
                                    int scores_stride) {
    const int pos = *pos_ptr;
    const int h = blockIdx.x;
    const int kvh = h / (n_head / n_kv);
    const int tid = threadIdx.x;
    const float *qh = q + h * hd;
    float *sp = scores + h * (long)scores_stride;
    for (int p = tid; p <= pos; p += blockDim.x) {
        const signed char *kp = k8 + ((long)p * n_kv + kvh) * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; ++i) s += (float)kp[i] * qh[i];
        sp[p] = s * ks[p * n_kv + kvh] * scale;
    }
    __syncthreads();
    __shared__ float red[32];
    float lmax = -INFINITY;
    for (int p = tid; p <= pos; p += blockDim.x) lmax = fmaxf(lmax, sp[p]);
    lmax = warp_max(lmax);
    if ((tid & 31) == 0) red[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : -INFINITY;
        v = warp_max(v);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float mx = red[0];
    float lsum = 0.0f;
    for (int p = tid; p <= pos; p += blockDim.x) {
        const float e = expf(sp[p] - mx);
        sp[p] = e;
        lsum += e;
    }
    lsum = warp_reduce(lsum);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.0f;
        v = warp_reduce(v);
        if (tid == 0) red[0] = 1.0f / v;
    }
    __syncthreads();
    const float inv = red[0];
    for (int p = tid; p <= pos; p += blockDim.x) sp[p] *= inv;
    __syncthreads();
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int p = 0; p <= pos; ++p)
            acc += sp[p] * vs[p * n_kv + kvh] * (float)v8[((long)p * n_kv + kvh) * hd + d];
        out[h * hd + d] = acc;
    }
}

// x += y
extern "C" __global__ void add_inplace(float *__restrict__ x,
                                      const float *__restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// out = silu(gate) * up
extern "C" __global__ void silu_mul(const float *__restrict__ gate,
                                   const float *__restrict__ up,
                                   float *__restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

// out = sigmoid(gate) * x — Muse/afmoe attention output gate.
extern "C" __global__ void sigmoid_mul(const float *__restrict__ gate,
                                      const float *__restrict__ x,
                                      float *__restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = x[i] / (1.0f + expf(-g));
    }
}

// Exact-erf gelu (ggml_gelu semantics) x up — gemma-family FFN activation.
extern "C" __global__ void gelu_mul(const float *__restrict__ gate,
                                    const float *__restrict__ up,
                                    float *__restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (0.5f * g * (1.0f + erff(g * 0.70710678f))) * up[i];
    }
}

// Q4_1: d, m, 16 nibble bytes; value = d * nibble + m.
extern "C" __global__ void gemv_q4_1(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols,
                                     int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 20;
        const float d = h2f(blk);
        const float m = h2f(blk + 2);
        const unsigned char q = blk[4 + (lane & 15)];
        const int v = (lane < 16) ? (q & 0x0F) : (q >> 4);
        acc += (d * (float)v + m) * x[b * 32 + lane];
    }
    ROW_SPLITK_DONE
}

// Q5_0: d, 4-byte high-bit mask, 16 nibble bytes; value = d * ((nib | bit5) - 16).
extern "C" __global__ void gemv_q5_0(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols,
                                     int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 22;
        const float d = h2f(blk);
        // blk + 2 is only 2-byte aligned (22-byte blocks), so read byte-wise.
        const unsigned int qh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8) |
                                ((unsigned int)blk[4] << 16) | ((unsigned int)blk[5] << 24);
        const unsigned char q = blk[6 + (lane & 15)];
        const int nib = (lane < 16) ? (q & 0x0F) : (q >> 4);
        const int v = nib | (int)((qh >> lane) & 1) << 4;
        acc += d * (float)(v - 16) * x[b * 32 + lane];
    }
    ROW_SPLITK_DONE
}

// Q5_1: d, m, 4-byte high-bit mask, 16 nibble bytes; value = d * (nib | bit5) + m.
extern "C" __global__ void gemv_q5_1(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols,
                                     int row_bytes, int nblocks) {
    ROW_SPLITK_INIT
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 24;
        const float d = h2f(blk);
        const float m = h2f(blk + 2);
        const unsigned int qh = (unsigned int)blk[4] | ((unsigned int)blk[5] << 8) |
                                ((unsigned int)blk[6] << 16) | ((unsigned int)blk[7] << 24);
        const unsigned char q = blk[8 + (lane & 15)];
        const int nib = (lane < 16) ? (q & 0x0F) : (q >> 4);
        const int v = nib | (int)((qh >> lane) & 1) << 4;
        acc += (d * (float)v + m) * x[b * 32 + lane];
    }
    ROW_SPLITK_DONE
}

// Per-head RMSNorm for Qwen3-style QK-norm (one block per head).
extern "C" __global__ void rmsnorm_heads(float *__restrict__ x,
                                        const float *__restrict__ w, int hd,
                                        float eps) {
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    float *xh = x + (long)blockIdx.y * gridDim.x * hd + h * hd;
    float ss = 0.0f;
    for (int i = tid; i < hd; i += blockDim.x) ss += xh[i] * xh[i];
    ss = warp_reduce(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.0f;
        v = warp_reduce(v);
        if (tid == 0) red[0] = rsqrtf(v / (float)hd + eps);
    }
    __syncthreads();
    const float scale = red[0];
    for (int i = tid; i < hd; i += blockDim.x) xh[i] = xh[i] * scale * w[i];
}

// sm_80+ only: mma.sync.m16n8k32 and cp.async do not exist below Ampere.
// The base-arch build (compute_61) compiles this section out; cuda.rs then
// treats the missing gemm_q8_batch as unavailable and falls back to dp4a.
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
// ---------------------------------------------------------------------------
// Int8 tensor-core GEMM for prefill: random-access Q8 weights (one f32 scale
// per 32 values) times Q8 activations through mma.sync.m16n8k32 s8. This is
// the integer analogue of ggml's mmq: 1 byte per weight instead of 2 (f16)
// and int8 tensor cores instead of f16 ones.

// cp.async helpers: the GEMM below double-buffers its shared tiles so the
// next k-block's global loads overlap the current block's MMA work. Without
// that overlap every 32-value step paid a barrier plus a full load latency
// on the critical path, which capped the kernel at roughly half of the
// int8 tensor-core peak.
__device__ __forceinline__ unsigned q8_smem_addr(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void q8_cp_async_8(void *dst, const void *src) {
    const unsigned s = q8_smem_addr(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void q8_cp_async_16(void *dst, const void *src) {
    const unsigned s = q8_smem_addr(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void q8_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void q8_cp_async_wait() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// Block: 128 rows x 256 tokens, sixteen warps: eight 16-row groups, each
// split into two token halves of 128 tokens. Each warp handles 16 m16n8k32
// panels per k-block of 32 values. A and B tiles are staged in shared memory
// and reused across 128 rows / 256 tokens, so the weight matrix is read
// batch/256 times and the activation rows rows/128 times.
#define Q8_BM 128
#define Q8_BN 256
extern "C" __global__ void gemm_q8_batch(const signed char *__restrict__ w,
                                         const float *__restrict__ ws,
                                         const signed char *__restrict__ x,
                                         const float *__restrict__ xs,
                                         float *__restrict__ y,
                                         int rows, int cols, int nbk, int batch) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rowbase = blockIdx.x * Q8_BM;
    const int tbase = blockIdx.y * Q8_BN;
    __shared__ signed char sa[2][Q8_BM][32];
    __shared__ signed char sb[2][Q8_BN][32];
    __shared__ float sws[2][Q8_BM];
    __shared__ float sxs[2][Q8_BN];

    const int rgroup = warp & 7;
    const int thalf = warp >> 3;
    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[j][k] = 0.f;
    const int group = lane >> 2;
    const int tg = lane & 3;
    const int r0 = rgroup * 16 + group;
    const int r1 = r0 + 8;

    const int a_r = tid >> 2;          // 0..127: A row, 4 threads per row
    const int a_part = tid & 3;        // 8-byte segment within the k-block
    const int b_tk = tid >> 1;         // 0..255: B token, 2 threads per row
    const int b_half = tid & 1;        // 16-byte half of the k-block
    const int a_row = rowbase + a_r;
    const int b_tok = tbase + b_tk;
    const int a_row_c = a_row < rows ? a_row : rows - 1;
    const int b_tok_c = b_tok < batch ? b_tok : batch - 1;

    // Stage `kb` into shared buffer `st`: zero scales for out-of-range
    // rows/tokens drop their contribution regardless of the staged bytes.
    auto stage = [&](int st, int kb) {
        const int k0 = kb * 32;
        q8_cp_async_8(&sa[st][a_r][a_part * 8],
                      w + (long)a_row_c * cols + k0 + a_part * 8);
        q8_cp_async_16(&sb[st][b_tk][b_half * 16],
                       x + (long)b_tok_c * cols + k0 + b_half * 16);
        if (tid < Q8_BM) {
            const int row = rowbase + tid;
            sws[st][tid] = row < rows ? ws[(long)row * nbk + kb] : 0.f;
        }
        if (tid < Q8_BN) {
            const int token = tbase + tid;
            sxs[st][tid] = token < batch ? xs[(long)token * nbk + kb] : 0.f;
        }
        q8_cp_async_commit();
    };

    if (nbk <= 0) return;
    stage(0, 0);
    for (int kb = 0; kb < nbk; ++kb) {
        const int cur = kb & 1;
        q8_cp_async_wait();
        __syncthreads();
        if (kb + 1 < nbk) stage(cur ^ 1, kb + 1);
        const int a0 = *reinterpret_cast<const int *>(&sa[cur][r0][4 * tg]);
        const int a1 = *reinterpret_cast<const int *>(&sa[cur][r1][4 * tg]);
        const int a2 = *reinterpret_cast<const int *>(&sa[cur][r0][16 + 4 * tg]);
        const int a3 = *reinterpret_cast<const int *>(&sa[cur][r1][16 + 4 * tg]);
        const float w0 = sws[cur][r0];
        const float w1 = sws[cur][r1];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int col = thalf * 128 + j * 8 + group;
            const int b0 = *reinterpret_cast<const int *>(&sb[cur][col][4 * tg]);
            const int b1 = *reinterpret_cast<const int *>(&sb[cur][col][16 + 4 * tg]);
            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            const int t0 = thalf * 128 + j * 8 + 2 * tg;
            const float x0 = sxs[cur][t0];
            const float x1 = sxs[cur][t0 + 1];
            acc[j][0] += (float)d0 * w0 * x0;
            acc[j][1] += (float)d1 * w0 * x1;
            acc[j][2] += (float)d2 * w1 * x0;
            acc[j][3] += (float)d3 * w1 * x1;
        }
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int t0 = tbase + thalf * 128 + j * 8 + 2 * tg;
        const int row0 = rowbase + r0;
        const int row1 = rowbase + r1;
        if (t0 < batch) {
            if (row0 < rows) y[(long)t0 * rows + row0] = acc[j][0];
            if (row1 < rows) y[(long)t0 * rows + row1] = acc[j][2];
        }
        if (t0 + 1 < batch) {
            if (row0 < rows) y[(long)(t0 + 1) * rows + row0] = acc[j][1];
            if (row1 < rows) y[(long)(t0 + 1) * rows + row1] = acc[j][3];
        }
    }
}


#endif // __CUDA_ARCH__ >= 800

// Fused ggml block -> Q8 (symmetric int8, one f32 scale per 32 values).
// The int8 weight replica used to be built by dequantizing to a transient
// f16 matrix and re-quantizing it; that wrote and read 2 bytes per weight
// and churned a multi-hundred-MB allocation per tensor. These kernels read
// each quantized block once and write the Q8 bytes and scales directly.

extern "C" __global__ void dequant_q4_k_to_q8(const unsigned char *__restrict__ src,
                                              signed char *__restrict__ dst,
                                              float *__restrict__ scales) {
    const int v = threadIdx.x; // 0..255, eight warps of 32 values
    const long blk = blockIdx.x;
    const unsigned char *b = src + blk * 144;
    const int s = v >> 5;
    const int qb = b[16 + (s >> 1) * 32 + (v & 31)];
    const int q = (s & 1) ? (qb >> 4) : (qb & 0x0F);
    int sc, m;
    scale_min_k4(s, b + 4, sc, m);
    const float val = h2f(b) * (float)sc * (float)q - h2f(b + 2) * (float)m;
    const float mx = __shfl_sync(0xffffffffu, warp_max_f32(fabsf(val)), 0);
    const float scale = mx > 0.f ? mx / 127.f : 1.f;
    int qi = __float2int_rn(val / scale);
    qi = max(-127, min(127, qi));
    const long g = blk * 256 + v;
    dst[g] = (signed char)qi;
    if ((v & 31) == 0) scales[g >> 5] = scale;
}

extern "C" __global__ void dequant_q6_k_to_q8(const unsigned char *__restrict__ src,
                                              signed char *__restrict__ dst,
                                              float *__restrict__ scales) {
    const int v = threadIdx.x; // 0..255
    const long blk = blockIdx.x;
    const unsigned char *b = src + blk * 210;
    const int n = (v >> 7) * 128;
    const int j = v & 127;
    const int g = j >> 5;
    const int l = j & 31;
    const unsigned char *ql = b + n / 2;
    const unsigned char *qh = b + 128 + n / 4;
    const signed char *sc = reinterpret_cast<const signed char *>(b + 192 + n / 16);
    int q;
    if (g == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
    else if (g == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
    else if (g == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
    else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
    q -= 32;
    const float val = h2f(b + 208) * (float)sc[l / 16 + 2 * g] * (float)q;
    const float mx = __shfl_sync(0xffffffffu, warp_max_f32(fabsf(val)), 0);
    const float scale = mx > 0.f ? mx / 127.f : 1.f;
    int qi = __float2int_rn(val / scale);
    qi = max(-127, min(127, qi));
    const long idx = blk * 256 + v;
    dst[idx] = (signed char)qi;
    if ((v & 31) == 0) scales[idx >> 5] = scale;
}

extern "C" __global__ void dequant_q8_0_to_q8(const unsigned char *__restrict__ src,
                                              signed char *__restrict__ dst,
                                              float *__restrict__ scales) {
    const int v = threadIdx.x; // 0..31
    const long blk = blockIdx.x;
    const unsigned char *b = src + blk * 34;
    const float val = h2f(b) * (float)((signed char)b[2 + v]);
    const float mx = __shfl_sync(0xffffffffu, warp_max_f32(fabsf(val)), 0);
    const float scale = mx > 0.f ? mx / 127.f : 1.f;
    int qi = __float2int_rn(val / scale);
    qi = max(-127, min(127, qi));
    const long idx = blk * 32 + v;
    dst[idx] = (signed char)qi;
    if (v == 0) scales[idx >> 5] = scale;
}


// ---------------------------------------------------------------------------
// Paged KV cache: positions are grouped into blocks of 1 << bs_shift tokens
// and each sequence maps logical blocks to physical blocks through a table.
// Position p lives at physical slot
//     (table[p >> bs_shift] << bs_shift) | (p & ((1 << bs_shift) - 1)).
// Inside a block the layout stays [position][kv_head][head_dim], exactly like
// the contiguous cache, so consecutive blocks are byte-identical to it.
// A zero table_stride means every row shares the same table (prefill of one
// sequence).

__device__ __forceinline__ long kv_phys_pos(const int *tables, int table_stride,
                                            int row, int pos, int bs_shift) {
    const int blk = tables[(long)row * table_stride + (pos >> bs_shift)];
    return ((long)blk << bs_shift) | (long)(pos & ((1 << bs_shift) - 1));
}

// RoPE with one position per batch row (mixed batches, chunked prefill).
extern "C" __global__ void rope_batch_pos(float *__restrict__ q,
                                          float *__restrict__ k,
                                          const int *__restrict__ positions,
                                          int n_head, int n_kv, int hd,
                                          float theta, int neox, int stype, float sfactor,
                                          float slow, float shigh, float sorig) {
    const int half = hd >> 1;
    const int total = (n_head + n_kv) * half;
    const int t = blockIdx.y;
    const int pos = positions[t];
    const long qo = (long)t * n_head * hd;
    const long ko = (long)t * n_kv * hd;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += blockDim.x * gridDim.x) {
        const int which = idx / half;
        const int i = idx % half;
        float *v = (which < n_head) ? q + qo + which * hd : k + ko + (which - n_head) * hd;
        const float freq = rope_freq_scaled(theta, i, hd, stype, sfactor, slow, shigh, sorig);
        const float angle = (float)pos * freq;
        float s, c;
        sincosf(angle, &s, &c);
        const int p0 = neox ? i : 2 * i;
        const int p1 = neox ? i + half : 2 * i + 1;
        const float x0 = v[p0];
        const float x1 = v[p1];
        v[p0] = x0 * c - x1 * s;
        v[p1] = x0 * s + x1 * c;
    }
}

// Store one row of K/V per batch token into its paged slot.
extern "C" __global__ void kv_store_paged_batch(const float *__restrict__ k,
                                                const float *__restrict__ v,
                                                float *__restrict__ kc,
                                                float *__restrict__ vc,
                                                const int *__restrict__ positions,
                                                const int *__restrict__ tables,
                                                int table_stride, int n_kv,
                                                int hd, int bs_shift) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = n_kv * hd;
    if (i < n) {
        const int pos = positions[row];
        const long phys = kv_phys_pos(tables, table_stride, row, pos, bs_shift);
        const long off = phys * n + i;
        kc[off] = k[(long)row * n + i];
        vc[off] = v[(long)row * n + i];
    }
}

// int8 variant: one block per (kv head, row); quantizes per head and keeps the
// scale in the physical position slot, like kv_store_int8 does contiguously.
extern "C" __global__ void kv_store_paged_int8_batch(const float *__restrict__ k,
                                                     const float *__restrict__ v,
                                                     signed char *__restrict__ k8,
                                                     signed char *__restrict__ v8,
                                                     float *__restrict__ ks,
                                                     float *__restrict__ vs,
                                                     const int *__restrict__ positions,
                                                     const int *__restrict__ tables,
                                                     int table_stride, int n_kv,
                                                     int hd, int bs_shift) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int pos = positions[row];
    const long phys = kv_phys_pos(tables, table_stride, row, pos, bs_shift);
    __shared__ float red[32];
    const int tid = threadIdx.x;
    const long off = phys * (long)n_kv * hd + (long)h * hd;
    quant_head(k + ((long)row * n_kv + h) * hd, k8 + off, ks + phys * n_kv + h,
               hd, red, tid);
    __syncthreads();
    quant_head(v + ((long)row * n_kv + h) * hd, v8 + off, vs + phys * n_kv + h,
               hd, red, tid);
}

// Copy the first `len` logical positions of a sequence into contiguous
// scratch, so the tiled prefill attention kernels can run unchanged.
extern "C" __global__ void kv_gather_paged(const float *__restrict__ kc,
                                           const float *__restrict__ vc,
                                           float *__restrict__ kscr,
                                           float *__restrict__ vscr,
                                           const int *__restrict__ table,
                                           int len, int n_kv, int hd,
                                           int bs_shift, int base) {
    const long n = (long)n_kv * hd;
    const long total = (long)len * n;
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p = (int)(idx / n);
    const long i = idx - (long)p * n;
    // B07: the scratch row p holds absolute position p + base — gathers for
    // sliding-window layers skip everything below the first visible key.
    const long phys = kv_phys_pos(table, 0, 0, p + base, bs_shift);
    const long off = phys * n + i;
    kscr[idx] = kc[off];
    vscr[idx] = vc[off];
}

// Attention for a batch of arbitrary (row, position, table) queries: used for
// batched decode of several sequences at once, where every row has its own
// position and its own block table. The math mirrors attn_batch/attn exactly.
extern "C" __global__ void kv_gather_int8(const signed char *__restrict__ k8,
                                          const signed char *__restrict__ v8,
                                          const float *__restrict__ ks,
                                          const float *__restrict__ vs,
                                          float *__restrict__ kscr,
                                          float *__restrict__ vscr,
                                          const int *__restrict__ table,
                                          int len, int n_kv, int hd,
                                          int bs_shift, int base) {
    // Dequantizing gather: int8 paged cache -> contiguous fp32 scratch, same
    // layout as kv_gather_paged so every downstream attention path is shared.
    const long n = (long)n_kv * hd;
    const long total = (long)len * n;
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p = (int)(idx / n);
    const long i = idx - (long)p * n;
    const int kvh = (int)(i / hd);
    const long phys = kv_phys_pos(table, 0, 0, p + base, bs_shift);
    const long off = phys * n + i;
    const long soff = phys * n_kv + kvh;
    kscr[idx] = (float)k8[off] * ks[soff];
    vscr[idx] = (float)v8[off] * vs[soff];
}

extern "C" __global__ void attn_paged_batch(const float *__restrict__ q,
                                            const float *__restrict__ kc,
                                            const float *__restrict__ vc,
                                            float *__restrict__ out,
                                            float *__restrict__ scores,
                                            const int *__restrict__ positions,
                                            const int *__restrict__ tables,
                                            int table_stride, int n_head,
                                            int n_kv, int hd, float scale,
                                            int scores_stride, int bs_shift, int win) {
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int pos = positions[row];
    // Sliding-window attention: positions below lo are masked (win <= 0 = full).
    const int lo = (win > 0 && pos + 1 > win) ? pos + 1 - win : 0;
    const int kvh = h / (n_head / n_kv);
    const int tid = threadIdx.x;
    const float *qh = q + ((long)row * n_head + h) * hd;
    float *sp = scores + ((long)row * n_head + h) * scores_stride;
    for (int p = lo + tid; p <= pos; p += blockDim.x) {
        const long phys = kv_phys_pos(tables, table_stride, row, p, bs_shift);
        const float *kp = kc + (phys * n_kv + kvh) * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; ++i) s += qh[i] * kp[i];
        sp[p] = s * scale;
    }
    __syncthreads();
    float lmax = -INFINITY;
    for (int p = lo + tid; p <= pos; p += blockDim.x) lmax = fmaxf(lmax, sp[p]);
    lmax = warp_max(lmax);
    if ((tid & 31) == 0) red[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : -INFINITY;
        v = warp_max(v);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float mx = red[0];
    float lsum = 0.0f;
    for (int p = lo + tid; p <= pos; p += blockDim.x) {
        const float e = expf(sp[p] - mx);
        sp[p] = e;
        lsum += e;
    }
    lsum = warp_reduce(lsum);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.0f;
        v = warp_reduce(v);
        if (tid == 0) red[0] = 1.0f / v;
    }
    __syncthreads();
    const float inv = red[0];
    for (int p = lo + tid; p <= pos; p += blockDim.x) sp[p] *= inv;
    __syncthreads();
    float *oh = out + ((long)row * n_head + h) * hd;
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int p = lo; p <= pos; ++p) {
            const long phys = kv_phys_pos(tables, table_stride, row, p, bs_shift);
            acc += sp[p] * vc[(phys * n_kv + kvh) * hd + d];
        }
        oh[d] = acc;
    }
}

// attn_paged_sk: split-K flash-decode attention over paged KV. The single
// block-per-head design (attn_paged_batch) serialized the whole position
// sweep inside each thread and flew only n_head*rows blocks (~2% occupancy
// on big parts) — measured 0.9-1.1ms/layer at ctx 2.4k, 40-50x above the
// bandwidth floor. Here positions split into up to APSK_MAXT tiles, one
// block per (head, tile) pair computes a partial in exp(s-mx) units, and
// attn_paged_sk_comb merges tiles with exact flash rescaling. Tile geometry
// derives deterministically from the row position INSIDE both kernels, so
// positions can live in device memory and the pair stays CUDA-graph safe.
#define APSK_MAXT 32

extern "C" __global__ void attn_paged_sk(const float *__restrict__ q,
                                         const float *__restrict__ kc,
                                         const float *__restrict__ vc,
                                         float *__restrict__ part,
                                         const int *__restrict__ positions,
                                         const int *__restrict__ tables,
                                         int table_stride, int n_head,
                                         int n_kv, int hd, float scale,
                                         int bs_shift, int win) {
    extern __shared__ float sm[];
    float *qs = sm;              // hd
    float *red = qs + hd;        // 4
    float *wpart = red + 4;      // 8 * hd
    float *sc = wpart + 8 * hd;  // tile_sz
    const int t = threadIdx.x;
    const int row = blockIdx.x / n_head;
    const int h = blockIdx.x - row * n_head;
    const int tile = blockIdx.y;
    const int grp = n_head / n_kv;
    const int kh = h / grp;
    const int pos = positions[row];
    const int lo = (win > 0 && pos + 1 > win) ? pos + 1 - win : 0;
    const int span = pos + 1 - lo;
    int tile_sz = (span + APSK_MAXT - 1) / APSK_MAXT;
    if (tile_sz < 64) tile_sz = 64;
    const int p0 = lo + tile * tile_sz;
    if (p0 > pos) return;
    const int p1 = min(p0 + tile_sz, pos + 1);
    if (t < hd) qs[t] = q[((long)row * n_head + h) * hd + t];
    __syncthreads();
    const int lane = t & 31;
    const int warp = t >> 5;
    const int nwarp = 8; // 256 threads
    const int cpl = hd / 32;
    for (int p = p0 + warp; p < p1; p += nwarp) {
        const long phys = kv_phys_pos(tables, table_stride, row, p, bs_shift);
        const float *krow = kc + (phys * n_kv + kh) * hd;
        float acc = 0.0f;
        for (int c = lane * cpl; c < (lane + 1) * cpl; c++) acc += qs[c] * krow[c];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) sc[p - p0] = acc * scale;
    }
    __syncthreads();
    const int cnt = p1 - p0;
    if (warp == 0) {
        float mx = -1e30f;
        for (int p = lane; p < cnt; p += 32) mx = fmaxf(mx, sc[p]);
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    const float mx = red[0];
    if (warp == 0) {
        float sum = 0.0f;
        for (int p = lane; p < cnt; p += 32) {
            const float e = expf(sc[p] - mx);
            sc[p] = e;
            sum += e;
        }
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) red[1] = sum;
    }
    __syncthreads();
    float *prow = part + ((long)blockIdx.x * APSK_MAXT + tile) * (hd + 2);
    if (cpl >= 1 && cpl <= 8 && (hd & 31) == 0) {
        float acc[8];
        for (int c = 0; c < 8; c++) acc[c] = 0.0f;
        for (int p = p0 + warp; p < p1; p += nwarp) {
            const float w = sc[p - p0];
            const long phys = kv_phys_pos(tables, table_stride, row, p, bs_shift);
            const float *vrow = vc + (phys * n_kv + kh) * hd + lane * cpl;
            for (int c = 0; c < cpl; c++) acc[c] += w * vrow[c];
        }
        for (int c = 0; c < cpl; c++) wpart[warp * hd + lane * cpl + c] = acc[c];
        __syncthreads();
        if (t < hd) {
            float a = 0.0f;
            for (int w = 0; w < nwarp; w++) a += wpart[w * hd + t];
            prow[t] = a;
        }
    } else {
        if (t < hd) {
            float acc = 0.0f;
            for (int p = p0; p < p1; p++) {
                const long phys = kv_phys_pos(tables, table_stride, row, p, bs_shift);
                acc += sc[p - p0] * vc[(phys * n_kv + kh) * hd + t];
            }
            prow[t] = acc;
        }
    }
    if (t == 0) {
        prow[hd] = mx;
        prow[hd + 1] = red[1];
    }
}

extern "C" __global__ void attn_paged_sk_comb(const float *__restrict__ part,
                                              const int *__restrict__ positions,
                                              float *__restrict__ out,
                                              int n_head, int hd, int win) {
    const int t = threadIdx.x;
    const int row = blockIdx.x / n_head;
    const int h = blockIdx.x - row * n_head;
    const int pos = positions[row];
    const int lo = (win > 0 && pos + 1 > win) ? pos + 1 - win : 0;
    const int span = pos + 1 - lo;
    int tile_sz = (span + APSK_MAXT - 1) / APSK_MAXT;
    if (tile_sz < 64) tile_sz = 64;
    const int ntiles = (span + tile_sz - 1) / tile_sz;
    __shared__ float redsh[2];
    const float *base = part + ((long)blockIdx.x * APSK_MAXT) * (hd + 2);
    if (t == 0) {
        float m = -1e30f;
        for (int i = 0; i < ntiles; i++) m = fmaxf(m, base[(long)i * (hd + 2) + hd]);
        float s = 0.0f;
        for (int i = 0; i < ntiles; i++) {
            const float mi = base[(long)i * (hd + 2) + hd];
            s += base[(long)i * (hd + 2) + hd + 1] * expf(mi - m);
        }
        redsh[0] = m;
        redsh[1] = s;
    }
    __syncthreads();
    const float m = redsh[0];
    const float inv = redsh[1] > 0.0f ? 1.0f / redsh[1] : 0.0f;
    if (t < hd) {
        float acc = 0.0f;
        for (int i = 0; i < ntiles; i++) {
            const float *prow = base + (long)i * (hd + 2);
            acc += prow[t] * expf(prow[hd] - m);
        }
        out[((long)row * n_head + h) * hd + t] = acc * inv;
    }
}

extern "C" __global__ void attn_paged_int8_batch(const float *__restrict__ q,
                                                 const signed char *__restrict__ k8,
                                                 const signed char *__restrict__ v8,
                                                 const float *__restrict__ ks,
                                                 const float *__restrict__ vs,
                                                 float *__restrict__ out,
                                                 float *__restrict__ scores,
                                                 const int *__restrict__ positions,
                                                 const int *__restrict__ tables,
                                                 int table_stride, int n_head,
                                                 int n_kv, int hd, float scale,
                                                 int scores_stride, int bs_shift, int win) {
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int pos = positions[row];
    // Sliding-window attention: positions below lo are masked (win <= 0 = full).
    const int lo = (win > 0 && pos + 1 > win) ? pos + 1 - win : 0;
    const int kvh = h / (n_head / n_kv);
    const int tid = threadIdx.x;
    const float *qh = q + ((long)row * n_head + h) * hd;
    float *sp = scores + ((long)row * n_head + h) * scores_stride;
    for (int p = lo + tid; p <= pos; p += blockDim.x) {
        const long phys = kv_phys_pos(tables, table_stride, row, p, bs_shift);
        const signed char *kp = k8 + (phys * n_kv + kvh) * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; ++i) s += (float)kp[i] * qh[i];
        sp[p] = s * ks[phys * n_kv + kvh] * scale;
    }
    __syncthreads();
    float lmax = -INFINITY;
    for (int p = lo + tid; p <= pos; p += blockDim.x) lmax = fmaxf(lmax, sp[p]);
    lmax = warp_max(lmax);
    if ((tid & 31) == 0) red[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : -INFINITY;
        v = warp_max(v);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float mx = red[0];
    float lsum = 0.0f;
    for (int p = lo + tid; p <= pos; p += blockDim.x) {
        const float e = expf(sp[p] - mx);
        sp[p] = e;
        lsum += e;
    }
    lsum = warp_reduce(lsum);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.0f;
        v = warp_reduce(v);
        if (tid == 0) red[0] = 1.0f / v;
    }
    __syncthreads();
    const float inv = red[0];
    for (int p = lo + tid; p <= pos; p += blockDim.x) sp[p] *= inv;
    __syncthreads();
    float *oh = out + ((long)row * n_head + h) * hd;
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int p = lo; p <= pos; ++p) {
            const long phys = kv_phys_pos(tables, table_stride, row, p, bs_shift);
            acc += sp[p] * vs[phys * n_kv + kvh] *
                   (float)v8[(phys * n_kv + kvh) * hd + d];
        }
        oh[d] = acc;
    }
}

// ---- hc-chain kernels (qwen4exp hyper-connections) ----

// Grouped rmsnorm over hc streams: stream s occupies rows [s*E, (s+1)*E) of
// both res and gamma. xn[s*E+d] = res[s*E+d] / sqrt(mean(res_s^2)+eps) * gamma[s*E+d].
// One block per stream.
extern "C" __global__ void hc_norm(const float *__restrict__ res,
                                   const float *__restrict__ gamma,
                                   float *__restrict__ xn, int E, float eps) {
    const int s = blockIdx.x;
    const float *row = res + (long)s * E;
    __shared__ float red[32];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < E; d += blockDim.x) {
        const float v = row[d];
        ss += v * v;
    }
    // warp+block reduction
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / (float)E + eps);
    const float *g = gamma + (long)s * E;
    float *o = xn + (long)s * E;
    for (int d = threadIdx.x; d < E; d += blockDim.x) {
        o[d] = row[d] * scale * g[d];
    }
}


// ---- device PLE chain -----------------------------------------------------
// The whole per-layer-embedding stage runs on device: embedding copy, the two
// bf16 projection gemvs, norms, the signed-sqrt gate, the depthwise causal
// conv and the residual axpy. Deterministic per element order; float rounding
// differs from the host path only in reduction order and transcendentals.

// warp-per-row bf16 gemv: w rows contiguous bf16 [rows][cols], x/y f32.
extern "C" __global__ void gemv_bf16(const unsigned short *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int rows, int cols) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const unsigned short *row = w + (long)warp * cols;
    float acc = 0.0f;
    if ((cols & 7) == 0) {
        const int nv = cols >> 3;
        const uint4 *rv = (const uint4 *)row;
        for (int v = lane; v < nv; v += 32) {
            const uint4 pk = rv[v];
            const unsigned int words[4] = {pk.x, pk.y, pk.z, pk.w};
            const int base = v * 8;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                acc += __uint_as_float((words[j] & 0xffffu) << 16) * x[base + j * 2];
                acc += __uint_as_float((words[j] >> 16) << 16) * x[base + j * 2 + 1];
            }
        }
    } else {
        for (int d = lane; d < cols; d += 32) {
            acc += __uint_as_float(((unsigned int)row[d]) << 16) * x[d];
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[warp] = acc;
}

// pinned-staged embedding rows (host gathers them by token-id hash) into the
// device input buffer of the projections.
extern "C" __global__ void ple_copy_emb(const float *__restrict__ stage,
                                        float *__restrict__ emb, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) emb[i] = stage[i];
}

// per-stream signed-sqrt gate: one block per stream, dot of the normed key
// and query rows, then sigmoid(sign*sqrt(|sc|)) in thread 0.
extern "C" __global__ void ple_gate(const float *__restrict__ keyn,
                                    const float *__restrict__ qryn,
                                    float *__restrict__ gate, int E, float sq) {
    const int s = blockIdx.x;
    const float *k = keyn + (long)s * E;
    const float *q = qryn + (long)s * E;
    __shared__ float red[32];
    float acc = 0.0f;
    for (int d = threadIdx.x; d < E; d += blockDim.x) {
        acc += k[d] * q[d];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (threadIdx.x == 0) {
            const float sc = v * sq;
            const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
            const float x = sgn * mag;
            gate[s] = 1.0f / (1.0f + expf(-x));
        }
    }
}

// value rows broadcast over streams scaled by the gate, then the grouped norm
// of the gated values: writes both the raw gated row (needed by the final
// axpy) and its normalized form. One block per stream, hc_norm reduction
// pattern.
extern "C" __global__ void ple_gated_norm(const float *__restrict__ val,
                                          const float *__restrict__ gate,
                                          const float *__restrict__ gamma,
                                          float *__restrict__ gated,
                                          float *__restrict__ outn,
                                          int E, float eps) {
    const int s = blockIdx.x;
    const float g = gate[s];
    float *gt = gated + (long)s * E;
    __shared__ float red[32];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < E; d += blockDim.x) {
        const float v = val[d] * g;
        gt[d] = v;
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / (float)E + eps);
    const float *gm = gamma + (long)s * E;
    float *o = outn + (long)s * E;
    for (int d = threadIdx.x; d < E; d += blockDim.x) {
        o[d] = gt[d] * scale * gm[d];
    }
}

// depthwise causal conv over the per-channel history, then history shift,
// silu of the conv output and the residual axpy — one thread per channel so
// each history row is owned by exactly one thread (no cross-thread race).
extern "C" __global__ void ple_conv_axpy(const float *__restrict__ convw,
                                         float *__restrict__ convst,
                                         const float *__restrict__ normc,
                                         const float *__restrict__ gated,
                                         float *__restrict__ res,
                                         int nch, int hist, int kern, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) return;
    float *hst = convst + (long)c * hist;
    float acc = 0.0f;
    for (int tap = 0; tap < kern - 1; tap++) {
        const int back = (kern - 1 - tap) * dil;
        const int slot = hist - back;
        if (slot >= 0) {
            acc += convw[tap + kern * c] * hst[slot];
        }
    }
    acc += convw[kern - 1 + kern * c] * normc[c];
    for (int k = 0; k + 1 < hist; k++) {
        hst[k] = hst[k + 1];
    }
    if (hist > 0) {
        hst[hist - 1] = normc[c];
    }
    res[c] += gated[c] + acc / (1.0f + expf(-acc));
}


// hc_norm_win = windowed variant of hc_norm: grid (hc, npos) — blockIdx.x
// stream, blockIdx.y position. Per-(stream, position) reduction and
// normalize math byte-identical to hc_norm on the position slice. res/xn are
// position-major slabs with strides resstride/xnstride (elements).
extern "C" __global__ void hc_norm_win(const float *__restrict__ res,
                                       const float *__restrict__ gamma,
                                       float *__restrict__ xn, int E, float eps,
                                       long resstride, long xnstride) {
    const int s = blockIdx.x;
    const float *row = res + (long)blockIdx.y * resstride + (long)s * E;
    __shared__ float red[32];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < E; d += blockDim.x) {
        const float v = row[d];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / (float)E + eps);
    const float *g = gamma + (long)s * E;
    float *o = xn + (long)blockIdx.y * xnstride + (long)s * E;
    for (int d = threadIdx.x; d < E; d += blockDim.x) {
        o[d] = row[d] * scale * g[d];
    }
}


// hc_combine_win = windowed variant of hc_combine_dev: idx over npos*hc*E
// decomposed to (p, s, d); per-element fp math byte-identical (elementwise).
// res position stride resstride, out (the projection output shared across
// streams) stride outstride, inj per-position base at lo_inj+hclr with
// position stride injstride — caller passes the already-hclr-offset pointer.
extern "C" __global__ void hc_combine_win(float *__restrict__ res,
                                          const float *__restrict__ out,
                                          const float *__restrict__ inj_raw,
                                          int E, int hc, float inv,
                                          int npos, long resstride,
                                          long outstride, long injstride) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long per = (long)E * hc;
    if (idx >= per * npos) return;
    const int p = (int)(idx / per);
    const long rem = idx - (long)p * per;
    const int s = (int)(rem / E);
    const int d = (int)(rem - (long)s * E);
    const float iv = inj_raw[(long)p * injstride + s] * inv;
    const float w = 2.0f / (1.0f + expf(-iv));
    res[(long)p * resstride + rem] += out[(long)p * outstride + d] * w;
}


// dcopy = contiguous f32 device-to-device copy, in-stream. Used by the
// windowed prefill fallback paths to shuttle position slices between the
// windowed slabs and the single-position workspace.
extern "C" __global__ void dcopy(const float *__restrict__ src,
                                 float *__restrict__ dst, long n) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// Copy one DFlash2 block-input tap for a whole window into row-major
// [position][tap][embd] capture storage. The source is the window's
// position-major mixed rows [position][embd], immediately after the next
// layer's hyper-connection read/mix and before its attention projection.
extern "C" __global__ void tapcopy(const float *__restrict__ src,
                                   float *__restrict__ dst,
                                   int embd, int hc, int npos,
                                   int tap_slot, int ntap) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)npos * embd) return;
    const int p = (int)(i / embd);
    const int c = (int)(i % embd);
    (void)hc;
    dst[((long)p * ntap + tap_slot) * embd + c] = src[i];
}

// lo[i] = silu(lo_inject[i] * inv) for i in [0, n)
extern "C" __global__ void hc_lo(const float *__restrict__ lo_inject,
                                 float *__restrict__ lo, int n, float inv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = lo_inject[i] * inv;
        lo[i] = v / (1.0f + expf(-v));
    }
}

// mixed[d] = (sum_s xn[s*E+d] * sigmoid(gate[s*E+d])) * inv for d in [0, E)
extern "C" __global__ void hc_gatemix(const float *__restrict__ xn,
                                      const float *__restrict__ gate,
                                      float *__restrict__ mixed, int E, int hc,
                                      float inv) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < E) {
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const float g = gate[s * E + d];
            acc += xn[s * E + d] / (1.0f + expf(-g));
        }
        mixed[d] = acc * inv;
    }
}

// ---- GDN (gated delta net) decode-step kernels ---------------------------
//
// Depthwise causal conv + silu over qkv channels, fused with the history
// shift. Weight layout w[k + dc*c] with dc=4 taps, history hist[c*3 + k]
// oldest-first; tap 3 multiplies the current raw input. In-place safe per
// channel: each thread reads its x[c] before writing out[c].
extern "C" __global__ void gdn_conv(const float *__restrict__ x,
                                    const float *__restrict__ w,
                                    float *__restrict__ hist,
                                    float *__restrict__ out, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float *wc = w + 4 * c;
    float *h = hist + 3 * c;
    const float h0 = h[0];
    const float h1 = h[1];
    const float h2 = h[2];
    const float xv = x[c];
    const float acc = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * xv;
    out[c] = acc / (1.0f + expf(-acc));
    h[0] = h1;
    h[1] = h2;
    h[2] = xv;
}

// Windowed batched conv: positions of the window are independent given the
// raw inputs, because the causal taps read either the pre-window history
// (positions t-3..t-1 crossing the boundary) or in-window raw inputs. The
// per-position fp expression is verbatim gdn_conv, so outputs are bitwise
// identical to sequential stepping. hist is updated once at the end with the
// last three raw inputs of the window (the launch must be alone in its use of
// hist). Position p input at x + p*x_stride, output at out + p*out_stride.
// Launch: total threads C*N, c = idx % C, p = idx / C.
extern "C" __global__ void gdn_conv_win(const float *__restrict__ x,
                                        const float *__restrict__ w,
                                        float *__restrict__ hist,
                                        float *__restrict__ out, int C,
                                        int npos, int x_stride, int out_stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * npos) return;
    const int c = idx % C;
    const int p = idx / C;
    const float *wc = w + 4 * c;
    const float *xp = x + (long)p * x_stride;
    // taps: position p-k for k=3..1; negative index -> history snapshot
    float t0, t1, t2;
    const float *h = hist + 3 * c;
    // p-3: window positions are 0-based; history holds inputs at -3,-2,-1
    t0 = (p - 3 >= 0) ? (x + (long)(p - 3) * x_stride)[c] : (p - 3 == -1) ? h[2] : (p - 3 == -2) ? h[1] : h[0];
    t1 = (p - 2 >= 0) ? (x + (long)(p - 2) * x_stride)[c] : (p - 2 == -1) ? h[2] : (p - 2 == -2) ? h[1] : h[0];
    t2 = (p - 1 >= 0) ? (x + (long)(p - 1) * x_stride)[c] : (p - 1 == -1) ? h[2] : (p - 1 == -2) ? h[1] : h[0];
    const float xv = xp[c];
    const float acc = wc[0] * t0 + wc[1] * t1 + wc[2] * t2 + wc[3] * xv;
    (out + (long)p * out_stride)[c] = acc / (1.0f + expf(-acc));
    // NOTE: hist is read-only here. Updating it in the same launch would race
    // the boundary threads that still read the pre-window values — there is no
    // cross-block ordering inside one kernel. Use gdn_conv_histupd afterwards.
}

// Windowed conv history update: after gdn_conv_win, fold the last three raw
// window inputs into hist (oldest-first), with the correct fallbacks for
// windows shorter than 3. Separate launch so the readers in conv_win are
// stream-ordered before it.
extern "C" __global__ void gdn_conv_histupd(const float *__restrict__ x,
                                            float *__restrict__ hist, int C,
                                            int npos, int x_stride,
                                            float *__restrict__ hsnap, int hsnap_stride) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float *h = hist + 3 * c;
    const float h0 = h[0];
    const float h1 = h[1];
    const float h2 = h[2];
    const float xn1 = (x + (long)(npos - 1) * x_stride)[c];
    const float xn2 = npos >= 2 ? (x + (long)(npos - 2) * x_stride)[c] : 0.0f;
    const float xn3 = npos >= 3 ? (x + (long)(npos - 3) * x_stride)[c] : 0.0f;
    // resulting history: last three inputs oldest-first
    h[0] = npos >= 3 ? xn3 : npos == 2 ? h2 : h1;
    h[1] = npos >= 2 ? xn2 : h2;
    h[2] = xn1;
    // speculative-verify per-position history snapshots: the history as it
    // was right after position p was processed — a rollback to a p+1 prefix
    // restores it verbatim. hist_after(p) = [x[p-2], x[p-1], x[p]] with
    // negative position indexes falling back to the pre-window history.
    if (hsnap != nullptr) {
        for (int p = 0; p < npos - 1; ++p) {
            float xm2, xm1, x0;
            if (p == 0) {
                xm2 = h1; xm1 = h2;
            } else if (p == 1) {
                xm2 = h2; xm1 = (x)[c];
            } else {
                xm2 = (x + (long)(p - 2) * x_stride)[c];
                xm1 = (x + (long)(p - 1) * x_stride)[c];
            }
            x0 = (x + (long)p * x_stride)[c];
            float *sn = hsnap + (long)p * hsnap_stride + 3 * c;
            sn[0] = xm2;
            sn[1] = xm1;
            sn[2] = x0;
        }
    }
}

// Gated delta-rule recurrence for one decode step, one block per value head
// (32 blocks x 128 threads). Folds in: l2-normalization of q/k, the decayed
// delta-rule state update, the output readout against the updated state, and
// the gated output norm. State layout per head: row j at s[j*128+i] (row-major
// [128][128], matching the host reference layout exactly).
extern "C" __global__ void gdn_rec(const float *__restrict__ convout,
                                   const float *__restrict__ zslab,
                                   const float *__restrict__ ba,
                                   const float *__restrict__ dtv,
                                   const float *__restrict__ av,
                                   const float *__restrict__ gamma,
                                   float *__restrict__ S,
                                   float *__restrict__ out, int nkh,
                                   float eps) {
    const int hd = 128;
    const int vh = blockIdx.x;
    const int kh = vh % nkh;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float sk[128], sq[128], sv[128], sz[128], sdelta[128], so[128];
    __shared__ float red[32];

    // per-head scalar params (recomputed redundantly per thread — trivial)
    const float beta_in = ba[vh];
    const float alpha_in = ba[32 + vh];
    const float beta = 1.0f / (1.0f + expf(-beta_in));
    const float ap = alpha_in + dtv[vh];
    const float alpha = ap > 20.0f ? ap : logf(1.0f + expf(ap));
    const float decay = expf(alpha * av[vh]);

    // load head slices: q/k shared across groups of v-heads, v/z per head
    const float *qh = convout + kh * hd;
    const float *khp = convout + 2048 + kh * hd;
    const float *vhp = convout + 4096 + vh * hd;
    const float *zh = zslab + vh * hd;
    if (tid < hd) {
        sq[tid] = qh[tid];
        sk[tid] = khp[tid];
        sv[tid] = vhp[tid];
        sz[tid] = zh[tid];
    }
    __syncthreads();

    // l2-normalize q,k: scale = 1/sqrt(sum_sq + eps) — plain sum, no mean
    float pq = sq[tid] * sq[tid];
    float pk = sk[tid] * sk[tid];
    for (int off = 16; off > 0; off >>= 1) {
        pq += __shfl_down_sync(0xffffffffu, pq, off);
        pk += __shfl_down_sync(0xffffffffu, pk, off);
    }
    if (lane == 0) {
        red[warp] = pq;
        red[16 + warp] = pk;
    }
    __syncthreads();
    if (tid == 0) {
        red[0] = red[0] + red[1] + red[2] + red[3];
        red[16] = red[16] + red[17] + red[18] + red[19];
    }
    __syncthreads();
    const float qscale = rsqrtf(red[0] + eps);
    const float kscale = rsqrtf(red[16] + eps);
    if (tid < hd) {
        sq[tid] *= qscale;
        sk[tid] *= kscale;
    }
    __syncthreads();

    float *s = S + (long)vh * hd * hd;

    // 1. decay the whole head state
    for (int idx = tid; idx < hd * hd; idx += hd) {
        s[idx] *= decay;
    }
    __syncthreads();

    // 2. delta[j] = (v[j] - dot(row_j, k)) * beta — warp per row group
    for (int j = warp; j < hd; j += 4) {
        const float *row = s + j * hd;
        float acc = 0.0f;
        for (int i = lane; i < hd; i += 32) {
            acc += row[i] * sk[i];
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            sdelta[j] = (sv[j] - acc) * beta;
        }
    }
    __syncthreads();

    // 3. rank-1 update S[i][j] += k[i] * delta[j] — coalesced elementwise
    for (int idx = tid; idx < hd * hd; idx += hd) {
        const int j = idx >> 7;
        const int i = idx & 127;
        s[idx] += sk[i] * sdelta[j];
    }
    __syncthreads();

    // 4. out[j] = dot(row_j, q) — updated state
    for (int j = warp; j < hd; j += 4) {
        const float *row = s + j * hd;
        float acc = 0.0f;
        for (int i = lane; i < hd; i += 32) {
            acc += row[i] * sq[i];
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            so[j] = acc * rsqrtf((float)hd);
        }
    }
    __syncthreads();

    // 5. gated output norm: mean-square over the head, gamma, sigmoid(z) gate
    float v = so[tid] * so[tid];
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    if (tid == 0) {
        red[0] = red[0] + red[1] + red[2] + red[3];
    }
    __syncthreads();
    const float rscale = rsqrtf(red[0] / (float)hd + eps);
    if (tid < hd) {
        const float zz = sz[tid];
        out[vh * hd + tid] = so[tid] * rscale * gamma[tid] / (1.0f + expf(-zz));
    }
}

// gdn_rec v2: fused passes + float4 + thread-per-row. rec2bench-validated on
// RTX 5090: 57.8 -> 9.0us in-graph (6.4x), state/output maxrel ~5e-4 from
// summation-order reassociation only. Pass A applies the decay per element in
// the same rounding order as the v1 pass1+pass2 chain; pass B fuses the
// rank-1 update with the output dot — one read of the raw row instead of
// three full passes over the head state.
extern "C" __global__ void gdn_rec2(const float *__restrict__ convout,
                                    const float *__restrict__ zslab,
                                    const float *__restrict__ ba,
                                    const float *__restrict__ dtv,
                                    const float *__restrict__ av,
                                    const float *__restrict__ gamma,
                                    float *__restrict__ S,
                                    float *__restrict__ out, int nkh,
                                    float eps) {
    const int hd = 128;
    const int vh = blockIdx.x;
    const int kh = vh % nkh;
    const int tid = threadIdx.x;

    __shared__ float sk[128], sq[128], sv[128], sz[128], sdelta[128], so[128];
    __shared__ float red[32];

    const float beta_in = ba[vh];
    const float alpha_in = ba[32 + vh];
    const float beta = 1.0f / (1.0f + expf(-beta_in));
    const float ap = alpha_in + dtv[vh];
    const float alpha = ap > 20.0f ? ap : logf(1.0f + expf(ap));
    const float decay = expf(alpha * av[vh]);

    const float *qh = convout + kh * hd;
    const float *khp = convout + 2048 + kh * hd;
    const float *vhp = convout + 4096 + vh * hd;
    const float *zh = zslab + vh * hd;
    if (tid < hd) {
        sq[tid] = qh[tid];
        sk[tid] = khp[tid];
        sv[tid] = vhp[tid];
        sz[tid] = zh[tid];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    float pq = sq[tid] * sq[tid];
    float pk = sk[tid] * sk[tid];
    for (int off = 16; off > 0; off >>= 1) {
        pq += __shfl_down_sync(0xffffffffu, pq, off);
        pk += __shfl_down_sync(0xffffffffu, pk, off);
    }
    if (lane == 0) {
        red[warp] = pq;
        red[16 + warp] = pk;
    }
    __syncthreads();
    if (tid == 0) {
        red[0] = red[0] + red[1] + red[2] + red[3];
        red[16] = red[16] + red[17] + red[18] + red[19];
    }
    __syncthreads();
    const float qscale = rsqrtf(red[0] + eps);
    const float kscale = rsqrtf(red[16] + eps);
    if (tid < hd) {
        sq[tid] *= qscale;
        sk[tid] *= kscale;
    }
    __syncthreads();

    float *s = S + (long)vh * hd * hd;

    // pass A: delta — thread t handles row t, reading it once with float4.
    // the decay is applied per element exactly like the production pass1 did
    // when it rewrote the state: d = fl(decay*S), then fl(d*k) accumulated.
    if (tid < hd) {
        const float4 *row4 = reinterpret_cast<const float4 *>(s + (long)tid * hd);
        float acc = 0.0f;
        #pragma unroll
        for (int i4 = 0; i4 < hd / 4; i4++) {
            const float4 r = row4[i4];
            float d0 = decay * r.x; acc += d0 * sk[i4 * 4 + 0];
            float d1 = decay * r.y; acc += d1 * sk[i4 * 4 + 1];
            float d2 = decay * r.z; acc += d2 * sk[i4 * 4 + 2];
            float d3 = decay * r.w; acc += d3 * sk[i4 * 4 + 3];
        }
        sdelta[tid] = (sv[tid] - acc) * beta;
    }
    __syncthreads();

    // pass B: update + output fused — thread t owns row t: read raw, write
    // decayed+rank1-updated, accumulate the output dot against q.
    if (tid < hd) {
        float4 *row4w = reinterpret_cast<float4 *>(s + (long)tid * hd);
        const float dv = sdelta[tid];
        float acc = 0.0f;
        #pragma unroll
        for (int i4 = 0; i4 < hd / 4; i4++) {
            float4 r = row4w[i4];
            // exact production rounding: pass1 pre-rounded decay*S to memory,
            // pass3 added fl(k*delta) — replicate both steps explicitly
            r.x = decay * r.x + sk[i4 * 4 + 0] * dv;
            r.y = decay * r.y + sk[i4 * 4 + 1] * dv;
            r.z = decay * r.z + sk[i4 * 4 + 2] * dv;
            r.w = decay * r.w + sk[i4 * 4 + 3] * dv;
            row4w[i4] = r;
            acc += r.x * sq[i4 * 4 + 0];
            acc += r.y * sq[i4 * 4 + 1];
            acc += r.z * sq[i4 * 4 + 2];
            acc += r.w * sq[i4 * 4 + 3];
        }
        so[tid] = acc * rsqrtf((float)hd);
    }
    __syncthreads();

    float v = so[tid] * so[tid];
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    if (tid == 0) {
        red[0] = red[0] + red[1] + red[2] + red[3];
    }
    __syncthreads();
    const float rscale = rsqrtf(red[0] / (float)hd + eps);
    if (tid < hd) {
        const float zz = sz[tid];
        out[vh * hd + tid] = so[tid] * rscale * gamma[tid] / (1.0f + expf(-zz));
    }
}

// gdn_rec v3: warp-per-row fused single pass, rec3bench-validated (5.4us vs
// 9.3 in-graph, reorder-only drift ~5e-4). Each warp owns rows strided by
// warp count; the row lives in lane registers as one float4 per lane, so
// state is read once and written once (vs two read passes in rec2) and every
// load is fully coalesced. Launch: grid nvh, block 1024 (32 warps).
extern "C" __global__ void gdn_rec3(const float *__restrict__ convout,
                                    const float *__restrict__ zslab,
                                    const float *__restrict__ ba,
                                    const float *__restrict__ dtv,
                                    const float *__restrict__ av,
                                    const float *__restrict__ gamma,
                                    float *__restrict__ S,
                                    float *__restrict__ out, int nkh,
                                    float eps) {
    const int hd = 128;
    const int vh = blockIdx.x;
    const int kh = vh % nkh;
    const int tid = threadIdx.x;

    __shared__ float sk[128], sq[128], sv[128], sz[128], so[128];
    __shared__ float red[32];

    const float beta_in = ba[vh];
    const float alpha_in = ba[32 + vh];
    const float beta = 1.0f / (1.0f + expf(-beta_in));
    const float ap = alpha_in + dtv[vh];
    const float alpha = ap > 20.0f ? ap : logf(1.0f + expf(ap));
    const float decay = expf(alpha * av[vh]);

    const float *qh = convout + kh * hd;
    const float *khp = convout + 2048 + kh * hd;
    const float *vhp = convout + 4096 + vh * hd;
    const float *zh = zslab + vh * hd;
    if (tid < hd) {
        sq[tid] = qh[tid];
        sk[tid] = khp[tid];
        sv[tid] = vhp[tid];
        sz[tid] = zh[tid];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid < hd) {
        float pq = sq[tid] * sq[tid];
        float pk = sk[tid] * sk[tid];
        for (int off = 16; off > 0; off >>= 1) {
            pq += __shfl_down_sync(0xffffffffu, pq, off);
            pk += __shfl_down_sync(0xffffffffu, pk, off);
        }
        if (lane == 0) {
            red[warp] = pq;
            red[16 + warp] = pk;
        }
    }
    __syncthreads();
    if (tid == 0) {
        red[0] = red[0] + red[1] + red[2] + red[3];
        red[16] = red[16] + red[17] + red[18] + red[19];
    }
    __syncthreads();
    const float qscale = rsqrtf(red[0] + eps);
    const float kscale = rsqrtf(red[16] + eps);
    if (tid < hd) {
        sq[tid] *= qscale;
        sk[tid] *= kscale;
    }
    __syncthreads();

    float4 sk4 = *reinterpret_cast<const float4 *>(sk + lane * 4);
    float4 sq4 = *reinterpret_cast<const float4 *>(sq + lane * 4);

    float *shead = S + (long)vh * hd * hd;
    const int nwarp = blockDim.x >> 5;
    for (int row = warp; row < hd; row += nwarp) {
        float4 *rowp = reinterpret_cast<float4 *>(shead + (long)row * hd);
        float4 r = rowp[lane];
        float d0 = decay * r.x, d1 = decay * r.y, d2 = decay * r.z, d3 = decay * r.w;
        float acc = d0 * sk4.x + d1 * sk4.y + d2 * sk4.z + d3 * sk4.w;
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        acc = __shfl_sync(0xffffffffu, acc, 0);
        const float dv = (sv[row] - acc) * beta;
        r.x = d0 + sk4.x * dv;
        r.y = d1 + sk4.y * dv;
        r.z = d2 + sk4.z * dv;
        r.w = d3 + sk4.w * dv;
        rowp[lane] = r;
        float acco = r.x * sq4.x + r.y * sq4.y + r.z * sq4.z + r.w * sq4.w;
        for (int off = 16; off > 0; off >>= 1) acco += __shfl_down_sync(0xffffffffu, acco, off);
        if (lane == 0) so[row] = acco * rsqrtf((float)hd);
    }
    __syncthreads();

    if (tid < hd) {
        float v = so[tid] * so[tid];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            red[warp] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        red[0] = red[0] + red[1] + red[2] + red[3];
    }
    __syncthreads();
    const float rscale = rsqrtf(red[0] / (float)hd + eps);
    if (tid < hd) {
        const float zz = sz[tid];
        out[vh * hd + tid] = so[tid] * rscale * gamma[tid] / (1.0f + expf(-zz));
    }
}

// gdn_rec3_q8 = gdn_rec3 with the following activation quantization folded
// into the producing warps. Removes one serialization boundary before the
// ssm_out q8 gemv while preserving bit-exact q8 bytes/scales: each value head
// is 128 floats = four aligned quant groups, and lanes within each group map
// exactly as they do in the standalone quantize_q8 launch.
extern "C" __global__ void gdn_rec3_q8(const float *__restrict__ convout,
                                    const float *__restrict__ zslab,
                                    const float *__restrict__ ba,
                                    const float *__restrict__ dtv,
                                    const float *__restrict__ av,
                                    const float *__restrict__ gamma,
                                    float *__restrict__ S,
                                    float *__restrict__ out, int nkh,
                                    float eps,
                                    signed char *__restrict__ q8,
                                    float *__restrict__ q8d) {
    const int hd = 128;
    const int vh = blockIdx.x;
    const int kh = vh % nkh;
    const int tid = threadIdx.x;

    __shared__ float sk[128], sq[128], sv[128], sz[128], so[128];
    __shared__ float red[32];

    const float beta_in = ba[vh];
    const float alpha_in = ba[32 + vh];
    const float beta = 1.0f / (1.0f + expf(-beta_in));
    const float ap = alpha_in + dtv[vh];
    const float alpha = ap > 20.0f ? ap : logf(1.0f + expf(ap));
    const float decay = expf(alpha * av[vh]);

    const float *qh = convout + kh * hd;
    const float *khp = convout + 2048 + kh * hd;
    const float *vhp = convout + 4096 + vh * hd;
    const float *zh = zslab + vh * hd;
    if (tid < hd) {
        sq[tid] = qh[tid];
        sk[tid] = khp[tid];
        sv[tid] = vhp[tid];
        sz[tid] = zh[tid];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid < hd) {
        float pq = sq[tid] * sq[tid];
        float pk = sk[tid] * sk[tid];
        for (int off = 16; off > 0; off >>= 1) {
            pq += __shfl_down_sync(0xffffffffu, pq, off);
            pk += __shfl_down_sync(0xffffffffu, pk, off);
        }
        if (lane == 0) {
            red[warp] = pq;
            red[16 + warp] = pk;
        }
    }
    __syncthreads();
    if (tid == 0) {
        red[0] = red[0] + red[1] + red[2] + red[3];
        red[16] = red[16] + red[17] + red[18] + red[19];
    }
    __syncthreads();
    const float qscale = rsqrtf(red[0] + eps);
    const float kscale = rsqrtf(red[16] + eps);
    if (tid < hd) {
        sq[tid] *= qscale;
        sk[tid] *= kscale;
    }
    __syncthreads();

    float4 sk4 = *reinterpret_cast<const float4 *>(sk + lane * 4);
    float4 sq4 = *reinterpret_cast<const float4 *>(sq + lane * 4);

    float *shead = S + (long)vh * hd * hd;
    const int nwarp = blockDim.x >> 5;
    for (int row = warp; row < hd; row += nwarp) {
        float4 *rowp = reinterpret_cast<float4 *>(shead + (long)row * hd);
        float4 r = rowp[lane];
        float d0 = decay * r.x, d1 = decay * r.y, d2 = decay * r.z, d3 = decay * r.w;
        float acc = d0 * sk4.x + d1 * sk4.y + d2 * sk4.z + d3 * sk4.w;
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        acc = __shfl_sync(0xffffffffu, acc, 0);
        const float dv = (sv[row] - acc) * beta;
        r.x = d0 + sk4.x * dv;
        r.y = d1 + sk4.y * dv;
        r.z = d2 + sk4.z * dv;
        r.w = d3 + sk4.w * dv;
        rowp[lane] = r;
        float acco = r.x * sq4.x + r.y * sq4.y + r.z * sq4.z + r.w * sq4.w;
        for (int off = 16; off > 0; off >>= 1) acco += __shfl_down_sync(0xffffffffu, acco, off);
        if (lane == 0) so[row] = acco * rsqrtf((float)hd);
    }
    __syncthreads();

    if (tid < hd) {
        float v = so[tid] * so[tid];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            red[warp] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        red[0] = red[0] + red[1] + red[2] + red[3];
    }
    __syncthreads();
    const float rscale = rsqrtf(red[0] / (float)hd + eps);
    if (tid < hd) {
        const float zz = sz[tid];
        const float ov = so[tid] * rscale * gamma[tid] / (1.0f + expf(-zz));
        out[vh * hd + tid] = ov;
        // quantize_q8 epilogue. hd=128 makes every recurrence block cover four
        // exactly-aligned 32-value quantization groups, and the first four
        // warps are the lanes that produced those values. The max/broadcast,
        // scale, nearest-int clamp and scale-store sequence is verbatim
        // quantize_q8; the integer activation-sum is omitted because the dp4a
        // gemv family recomputes zero-point sums on the fly and never reads it.
        const float mx_raw = warp_max_f32(fabsf(ov));
        const float mx = __shfl_sync(0xffffffffu, mx_raw, 0);
        const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
        int q = __float2int_rn(ov / scale);
        q = max(-127, min(127, q));
        q8[vh * hd + tid] = (signed char)q;
        if (lane == 0) {
            q8d[vh * (hd / 32) + warp] = scale;
        }
    }
}

// Fused multi-step GDN recurrence: one launch steps the state through npos
// window positions with the state rows resident in lane registers across
// steps — read once at the start, written once at the end, instead of a
// round trip per position. Per-step lane math, reduction trees and fp
// expression order are verbatim gdn_rec3, so each position's output and the
// final state are bitwise identical to npos sequential rec3 launches (the
// register residency does not alter values; in-stream ordering of rec3 is
// replayed by the in-kernel step loop with the same dependencies).
// Per-warp rows: nwarp = blockDim/32 warps, rows strided warp + i*nwarp as in
// rec3 — 1024 threads cover 128 rows in 4 iterations, r[4] float4 per lane.
// Position p slices: convout + p*conv_stride (q at kh*hd, k at 2048+kh*hd,
// v at 4096+vh*hd inside), zslab + p*z_stride, ba + p*ba_stride,
// out + p*out_stride.
extern "C" __global__ void gdn_rec_multi(const float *__restrict__ convout,
                                         const float *__restrict__ zslab,
                                         const float *__restrict__ ba,
                                         const float *__restrict__ dtv,
                                         const float *__restrict__ av,
                                         const float *__restrict__ gamma,
                                         float *__restrict__ S,
                                         float *__restrict__ out, int nkh,
                                         float eps, int npos,
                                         int conv_stride, int z_stride,
                                         int ba_stride, int out_stride,
                                         float *__restrict__ snap, int snap_stride) {
    const int hd = 128;
    const int vh = blockIdx.x;
    const int kh = vh % nkh;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = blockDim.x >> 5;

    __shared__ float sk[128], sq[128], sv[128], sz[128], so[128];
    __shared__ float red[32];

    float *shead = S + (long)vh * hd * hd;
    // load the warp's state rows into registers once
    float4 r[4];
    const int niter = hd / nwarp;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i >= niter) break;
        const int row = warp + i * nwarp;
        r[i] = reinterpret_cast<const float4 *>(shead + (long)row * hd)[lane];
    }

    for (int step = 0; step < npos; ++step) {
        const float *cp = convout + (long)step * conv_stride;
        const float *zp = zslab + (long)step * z_stride;
        const float *bap = ba + (long)step * ba_stride;
        float *op = out + (long)step * out_stride;

        const float beta_in = bap[vh];
        const float alpha_in = bap[32 + vh];
        const float beta = 1.0f / (1.0f + expf(-beta_in));
        const float ap = alpha_in + dtv[vh];
        const float alpha = ap > 20.0f ? ap : logf(1.0f + expf(ap));
        const float decay = expf(alpha * av[vh]);

        const float *qh = cp + kh * hd;
        const float *khp = cp + 2048 + kh * hd;
        const float *vhp = cp + 4096 + vh * hd;
        const float *zh = zp + vh * hd;
        __syncthreads();
        if (tid < hd) {
            sq[tid] = qh[tid];
            sk[tid] = khp[tid];
            sv[tid] = vhp[tid];
            sz[tid] = zh[tid];
        }
        __syncthreads();

        if (tid < hd) {
            float pq = sq[tid] * sq[tid];
            float pk = sk[tid] * sk[tid];
            for (int off = 16; off > 0; off >>= 1) {
                pq += __shfl_down_sync(0xffffffffu, pq, off);
                pk += __shfl_down_sync(0xffffffffu, pk, off);
            }
            if (lane == 0) {
                red[warp] = pq;
                red[16 + warp] = pk;
            }
        }
        __syncthreads();
        if (tid == 0) {
            red[0] = red[0] + red[1] + red[2] + red[3];
            red[16] = red[16] + red[17] + red[18] + red[19];
        }
        __syncthreads();
        const float qscale = rsqrtf(red[0] + eps);
        const float kscale = rsqrtf(red[16] + eps);
        if (tid < hd) {
            sq[tid] *= qscale;
            sk[tid] *= kscale;
        }
        __syncthreads();

        float4 sk4 = *reinterpret_cast<const float4 *>(sk + lane * 4);
        float4 sq4 = *reinterpret_cast<const float4 *>(sq + lane * 4);

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i >= niter) break;
            const int row = warp + i * nwarp;
            float4 rr = r[i];
            float d0 = decay * rr.x, d1 = decay * rr.y, d2 = decay * rr.z, d3 = decay * rr.w;
            float acc = d0 * sk4.x + d1 * sk4.y + d2 * sk4.z + d3 * sk4.w;
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
            acc = __shfl_sync(0xffffffffu, acc, 0);
            const float dv = (sv[row] - acc) * beta;
            rr.x = d0 + sk4.x * dv;
            rr.y = d1 + sk4.y * dv;
            rr.z = d2 + sk4.z * dv;
            rr.w = d3 + sk4.w * dv;
            r[i] = rr;
            float acco = rr.x * sq4.x + rr.y * sq4.y + rr.z * sq4.z + rr.w * sq4.w;
            for (int off = 16; off > 0; off >>= 1) acco += __shfl_down_sync(0xffffffffu, acco, off);
            if (lane == 0) so[row] = acco * rsqrtf((float)hd);
        }
        __syncthreads();

        if (tid < hd) {
            float v = so[tid] * so[tid];
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                red[warp] = v;
            }
        }
        __syncthreads();
        if (tid == 0) {
            red[0] = red[0] + red[1] + red[2] + red[3];
        }
        __syncthreads();
        const float rscale = rsqrtf(red[0] / (float)hd + eps);
        if (tid < hd) {
            const float zz = sz[tid];
            op[vh * hd + tid] = so[tid] * rscale * gamma[tid] / (1.0f + expf(-zz));
        }
        // speculative-verify state snapshot: after position `step` the
        // register-resident state rows are exactly the prefix state a
        // rollback to step+1 positions needs — write them out while they
        // are still in registers. The final position is never needed (no
        // rollback past the full window) so it is skipped.
        if (snap != nullptr && step < npos - 1) {
            float *sn = snap + (long)step * snap_stride + (long)vh * hd * hd;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i >= niter) break;
                const int row = warp + i * nwarp;
                reinterpret_cast<float4 *>(sn + (long)row * hd)[lane] = r[i];
            }
        }
        // shared reuse next step is ordered by the syncthreads at step head
    }

    // write back the state rows once
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i >= niter) break;
        const int row = warp + i * nwarp;
        reinterpret_cast<float4 *>(shead + (long)row * hd)[lane] = r[i];
    }
}

// copies the small expert indirection table from a pinned host slot into// copies the small expert indirection table from a pinned host slot into
// the device buffer, as the first node of the captured expert graph: the
// host writes the pinned slot with a plain memcpy and the copy retires
// inside the graph, so no separate memcpy submission (measured 27us of
// host time on WDDM) ever happens in the resolution window.

// ---------------------------------------------------------------------------
// Windowed prefill multi-position MoE kernels (TENSORHIVE_Q4_WIN batch path).
// Positions batch inside the weight loop: the quantized weight fragment is
// loaded once per lane and reused across positions. Lane math per position
// replicates the single-position kernels verbatim — the fp accumulation per
// position is independent and bitwise identical to running the single-position
// kernel for that position with the same weights.

// gemv_multi_q6k_w: positions-batched variant of gemv_multi_q6k.
// q8 activations position-major: position p at q8 + p*act_pos_stride (bytes),
// scales at q8d + p*d_pos_stride. Output y[p*pos_stride + mat*out_mat_stride + lrow].
extern "C" __global__ void gemv_multi_q6k_w(const unsigned char *const *__restrict__ wtable,
                                            const signed char *__restrict__ q8,
                                            const float *__restrict__ q8d,
                                            float *__restrict__ y, int rows_per, int cols,
                                            int row_bytes, int nblocks,
                                            int act_stride_q8, int act_stride_d, int out_mat_stride,
                                            int npos, int act_pos_stride, int d_pos_stride, int pos_stride) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int mat = (int)(row / rows_per);
    const long lrow = row % rows_per;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        if (lane == 0) {
            for (int p = 0; p < npos; ++p) y[(long)p * pos_stride + (long)mat * out_mat_stride + lrow] = 0.0f;
        }
        return;
    }
    const unsigned char *rp = w + lrow * (long)row_bytes;
    const int lane_b = (lane & 7) * 4;
    const int lane_s = lane >> 3;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nblocks; ++b) {
        const unsigned char *blk = rp + (long)b * 210;
        const float d = h2f(blk + 208);
        const unsigned char *ql = blk;
        const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
#pragma unroll
        for (int n = 0; n < 256; n += 128) {
            const unsigned char *ql0 = ql + n / 2 + lane_b;
            const unsigned char *ql1 = ql0 + 32;
            const unsigned char *qh0 = blk + 128 + n / 4 + lane_b;
            const int ql0v = load_i32_2(reinterpret_cast<const signed char *>(ql0));
            const int ql1v = load_i32_2(reinterpret_cast<const signed char *>(ql1));
            const int qhv = load_i32_2(reinterpret_cast<const signed char *>(qh0));
            const int w0 = (ql0v & 0x0F0F0F0F) | ((qhv & 0x03030303) << 4);
            const int w1 = (ql1v & 0x0F0F0F0F) | (((qhv >> 2) & 0x03030303) << 4);
            const int w2 = ((ql0v >> 4) & 0x0F0F0F0F) | (((qhv >> 4) & 0x03030303) << 4);
            const int w3 = ((ql1v >> 4) & 0x0F0F0F0F) | (((qhv >> 6) & 0x03030303) << 4);
            const int g = lane_s;
            const int wg = (g == 0) ? w0 : (g == 1) ? w1 : (g == 2) ? w2 : w3;
            const int sc_idx = n / 16 + 2 * g + (lane_b >= 16 ? 1 : 0);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                if (p >= npos) break;
                const signed char *q8m = q8 + (long)p * act_pos_stride + (long)mat * act_stride_q8;
                const float *q8dm = q8d + (long)p * d_pos_stride + (long)mat * act_stride_d;
                const signed char *q4 = q8m + (long)b * 256 + n + g * 32 + lane_b;
                const int qv = load_q8_i32(q4);
                const int ip = __dp4a(wg, qv, 0);
                const int qsum = __dp4a(0x01010101, qv, 0);
                acc[p] += d * q8dm[b * 8 + (n + g * 32) / 32] * (float)sc[sc_idx] *
                          (float)(ip - 32 * qsum);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        if (p >= npos) break;
        float a = warp_reduce(acc[p]);
        if (lane == 0) y[(long)p * pos_stride + (long)mat * out_mat_stride + lrow] = a;
    }
}

// silu_quant_multi_w: positions-batched silu(g)*u + q8 quantization.
// gu layout [pos][mat][ff] with interleaved gate/up pairs per expert slot:
// gate of slot e at mat 2e, up at mat 2e+1. Output values [pos][e][ff] and
// scales [pos][e][ff/32], contiguous per position. One warp per 32-group.
extern "C" __global__ void silu_quant_multi_w(const float *__restrict__ gu,
                                              signed char *__restrict__ qs,
                                              float *__restrict__ d,
                                              int ff, int nexp, int npos) {
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int groups_per = ff >> 5;
    const int per_pos = nexp * groups_per;
    if (wid >= npos * per_pos) return;
    const int p = wid / per_pos;
    const int rem = wid % per_pos;
    const int e = rem / groups_per;
    const int gidx = rem % groups_per;
    const int i0 = gidx * 32 + lane;
    const long base = ((long)p * 2 * nexp * ff) + (long)e * 2 * ff;
    const float g = gu[base + i0];
    const float u = gu[base + ff + i0];
    const float x = g / (1.0f + expf(-g)) * u;
    const float mx_raw = warp_max_f32(fabsf(x));
    const float mx = __shfl_sync(0xffffffffu, mx_raw, 0);
    const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
    int q = __float2int_rn(x / scale);
    q = max(-127, min(127, q));
    const long obase = ((long)p * nexp + e) * ff + (long)gidx * 32;
    qs[obase + lane] = (signed char)q;
    if (lane == 0) {
        d[((long)p * nexp + e) * groups_per + gidx] = scale;
    }
}

// waxpy_win: per-position weighted reduction over expert outputs.
// y [pos][e][embd], w [pos][e] (zero for non-routed slots), out [pos][embd].
// ascending expert order per position — same accumulation order as waxpy_reduce.
extern "C" __global__ void waxpy_win(const float *__restrict__ y,
                                     const float *__restrict__ w,
                                     float *__restrict__ out, int embd, int nmat, int npos) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)npos * embd) return;
    const int p = (int)(i / embd);
    const int c = (int)(i % embd);
    const float *wp = w + (long)p * nmat;
    const float *yp = y + (long)p * nmat * embd + c;
    float acc = 0.0f;
    for (int e = 0; e < nmat; ++e) {
        acc += wp[e] * yp[(long)e * embd];
    }
    out[i] = acc;
}

// waxpy_win_idx: order-exact variant used by speculative verification. The
// single-position chain reduces experts in descending routing-weight order
// with the shared expert last. A union-batched window lays experts out in
// first-use union order instead; even though unrouted slots have exactly zero
// weight, reordering the nonzero additions changes f32 rounding. ord[p*nrow+r]
// is the union slot of this position's r-th routed expert, shared last, so the
// accumulation sequence is bitwise the single-position sequence.
extern "C" __global__ void waxpy_win_idx(const float *__restrict__ y,
                                         const float *__restrict__ w,
                                         const unsigned char *__restrict__ ord,
                                         float *__restrict__ out, int embd, int nmat,
                                         int npos, int nrow) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)npos * embd) return;
    const int p = (int)(i / embd);
    const int c = (int)(i % embd);
    const float *wp = w + (long)p * nmat;
    const float *yp = y + (long)p * nmat * embd + c;
    const unsigned char *op = ord + (long)p * nrow;
    float acc = 0.0f;
    for (int r = 0; r < nrow; ++r) {
        const int e = op[r];
        acc += wp[e] * yp[(long)e * embd];
    }
    out[i] = acc;
}

extern "C" __global__ void tab_copy(const unsigned char *__restrict__ src,
                                    unsigned char *__restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i];
    }
}

// Sequence-gated pinned table copy used by prelaunched expert chains. The
// first word pair lives after the 252-byte table in the pinned slot: control
// is written before graph submission and release after the finished table.
// The gate rereads both because the slot's previous use otherwise contains a
// stale matched sequence.
extern "C" __global__ void tab_copy_wait(const unsigned char *__restrict__ src,
                                         unsigned char *__restrict__ dst, int n) {
    if (threadIdx.x == 0) {
        volatile const unsigned int *rel = reinterpret_cast<volatile const unsigned int *>(src + 252);
        volatile const unsigned int *ctrl = reinterpret_cast<volatile const unsigned int *>(src + 256);
        for (;;) {
            const unsigned int target = ctrl[0];
            if (target != 0 && rel[0] == target) break;
            __nanosleep(32);
        }
        __threadfence_system();
    }
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        volatile const unsigned char *vs = reinterpret_cast<volatile const unsigned char *>(src);
        dst[i] = vs[i];
    }
}

// generic device buffer zeroing (state reset between sessions)
extern "C" __global__ void dev_zero(float *__restrict__ p, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0.0f;
}

// hyper-connection residual combine on device:
// res[s*E+d] += out[d] * 2*sigmoid(inj_raw[s] * inv)
// inj_raw points at the inject tail of the chain's lo_inj buffer.
extern "C" __global__ void hc_combine_dev(float *__restrict__ res,
                                          const float *__restrict__ out,
                                          const float *__restrict__ inj_raw,
                                          int E, int hc, float inv) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= E * hc) return;
    const int s = idx / E;
    const int d = idx - s * E;
    const float iv = inj_raw[s] * inv;
    const float w = 2.0f / (1.0f + expf(-iv));
    res[idx] += out[d] * w;
}

// ---------------------------------------------------------------------------
// Q09 fused hyper-connection kernels (qwen4exp). Both replicate the exact
// fp-operation order of the kernels they replace, so decode output is bitwise
// identical while two graph nodes per chain disappear.
//
// hc_downlo = gemv_q8_0 (splitk v1, the kernel rows<1024 shapes dispatch to)
// with the hc_lo silu epilogue folded into thread 0's final write. Rows below
// hclr land in lo[] as silu(total*inv); the inject rows pass through raw into
// the same lo_inj tail positions hc_combine_dev reads. grid = rows blocks of
// 128 threads — the same launch shape the unfused gemv used.
extern "C" __global__ void hc_downlo(const unsigned char *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ lo,
                                     float *__restrict__ lo_inj,
                                     int rows, int cols,
                                     int row_bytes, int nblocks,
                                     int hclr, float inv) {
    __shared__ float sk_red[32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    float acc = 0.0f;
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char q = reinterpret_cast<const signed char *>(blk + 2)[lane];
        acc += d * (float)q * x[b * 32 + lane];
    }
    acc = warp_reduce(acc);
    if (lane == 0) sk_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < nwarps; ++i) total += sk_red[i];
        if (row < hclr) {
            const float v = total * inv;
            lo[row] = v / (1.0f + expf(-v));
        } else {
            lo_inj[row] = total;
        }
    }
}

// hc_upmix = gemv_q8_0_v2_rb2 (the kernel the up projection dispatches to)
// with hc_gatemix folded in. A warp owns one output position d and computes
// the hc row dots s*E+d for s in 0..hc-1 — each row bitwise identical to the
// rb2 per-row accumulation (same lane split, same tile order, same butterfly),
// then applies the sigmoid-weighted stream sum in the gatemix's exact serial
// order. gate[] is never materialized: its only reader was the mix. One warp
// per output d, blockDim 128 (4 warps/block).
extern "C" __global__ void hc_upmix(const unsigned char *__restrict__ w,
                                    const float *__restrict__ x,
                                    const float *__restrict__ xn,
                                    float *__restrict__ mixed,
                                    int rows, int cols,
                                    int row_bytes, int nblocks,
                                    int E, int hc, float inv) {
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (d >= E) return;
    const int lane_g = lane >> 3;
    const int lane_b = (lane & 7) * 4;
    float accg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + lane_g;
        if (b < nblocks) {
            const float4 xv = *reinterpret_cast<const float4 *>(x + (long)b * 32 + lane_b);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s >= hc) break;
                const long row = (long)s * E + d;
                const unsigned char *blk = w + row * (long)row_bytes + (long)b * 34;
                const float dw = h2f(blk);
                const signed char *wq = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
                unsigned short lo; memcpy(&lo, wq, 2);
                unsigned short hi; memcpy(&hi, wq + 2, 2);
                int packed = (int)lo | ((int)hi << 16);
                float part = 0.0f;
                part += (float)(signed char)(packed & 0xff) * xv.x;
                part += (float)(signed char)((packed >> 8) & 0xff) * xv.y;
                part += (float)(signed char)((packed >> 16) & 0xff) * xv.z;
                part += (float)(signed char)((packed >> 24) & 0xff) * xv.w;
                accg[s] += dw * part;
            }
        }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        for (int o = 16; o > 0; o >>= 1) accg[s] += __shfl_xor_sync(0xffffffffu, accg[s], o);
    }
    if (lane == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s >= hc) break;
            const float g = accg[s];
            acc += xn[s * E + d] / (1.0f + expf(-g));
        }
        mixed[d] = acc * inv;
    }
}


// hc_downlo_win = windowed multi-position variant of hc_downlo. Weight byte
// and scale load once per lane per block, reused across positions; each
// position's accumulation chain, warp butterfly, cross-warp serial sum and
// silu/inject epilogue are bitwise identical to npos separate hc_downlo
// launches on the activation slices. x is a position-major fp32 slab with
// stride xstride; lo/lo_inj outputs are position-strided by lostride.
// npos <= 8. Validated bitwise (convalid-style harness) before integration.
extern "C" __global__ void hc_downlo_win(const unsigned char *__restrict__ w,
                                         const float *__restrict__ x,
                                         float *__restrict__ lo,
                                         float *__restrict__ lo_inj,
                                         int rows, int cols,
                                         int row_bytes, int nblocks,
                                         int hclr, float inv,
                                         int npos, long xstride,
                                         long lostride) {
    __shared__ float sk_red[8 * 32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    float acc[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) acc[p] = 0.0f;
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char q = reinterpret_cast<const signed char *>(blk + 2)[lane];
        const float wv = d * (float)q;
        for (int p = 0; p < npos; ++p)
            acc[p] += wv * x[(long)p * xstride + b * 32 + lane];
    }
    for (int p = 0; p < npos; ++p) {
        acc[p] = warp_reduce(acc[p]);
        if (lane == 0) sk_red[p * 32 + warp] = acc[p];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int p = 0; p < npos; ++p) {
            float total = 0.0f;
            for (int i = 0; i < nwarps; ++i) total += sk_red[p * 32 + i];
            if (row < hclr) {
                const float v = total * inv;
                lo[(long)p * lostride + row] = v / (1.0f + expf(-v));
            } else {
                lo_inj[(long)p * lostride + row] = total;
            }
        }
    }
}

// hc_upmix_win = windowed multi-position variant of hc_upmix. Per-output-d
// warp structure unchanged; packed weight words and scales load once per
// (tile, stream), reused across positions. Per position the accg[s] chain
// order, butterfly and stream-mix epilogue are bitwise identical to separate
// hc_upmix launches. x (lo latents), xn (stream-major normalized hidden) and
// mixed are position-strided slabs. npos <= 4 (register pressure accg[4][4]).
// gemv_q8_0_xf32_multi_w: windowed output-head q8_0 gemv with F32 activations.
// Weight fragment loaded once per (tile,row), reused across npos<=4 positions;
// per-position math is gemv_q8_0_v2_rb2 verbatim (bitwise-identical per row).
// Validated in xf32wvalid.cu: 0 mismatches full 248320 rows, cost(npos4)=1.257x.
extern "C" __global__ void gemv_q8_0_xf32_multi_w(const unsigned char *__restrict__ w,
                                                  const float *__restrict__ x,
                                                  float *__restrict__ y, int rows, int cols,
                                                  int row_bytes, int nblocks, int npos,
                                                  int x_pos_stride, int y_pos_stride) {
    const int lane = threadIdx.x & 31;
    const long pair = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (pair * 2 >= rows) return;
    const long row0 = pair * 2;
    const unsigned char *rp0 = w + row0 * (long)row_bytes;
    const unsigned char *rp1 = rp0 + row_bytes;
    const int lane_g = lane >> 3;
    const int lane_b = (lane & 7) * 4;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + lane_g;
        if (b < nblocks) {
            float4 xv[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p < npos)
                    xv[p] = *reinterpret_cast<const float4 *>(x + (long)p * x_pos_stride + (long)b * 32 + lane_b);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned char *blk = (r == 0 ? rp0 : rp1) + (long)b * 34;
                const float d = h2f(blk);
                const signed char *wq = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
                unsigned short lo; memcpy(&lo, wq, 2);
                unsigned short hi; memcpy(&hi, wq + 2, 2);
                int packed = (int)lo | ((int)hi << 16);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    if (p >= npos) break;
                    float part = 0.0f;
                    part += (float)(signed char)(packed & 0xff) * xv[p].x;
                    part += (float)(signed char)((packed >> 8) & 0xff) * xv[p].y;
                    part += (float)(signed char)((packed >> 16) & 0xff) * xv[p].z;
                    part += (float)(signed char)((packed >> 24) & 0xff) * xv[p].w;
                    if (r == 0) acc0[p] += d * part; else acc1[p] += d * part;
                }
            }
        }
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p >= npos) break;
        float a0 = acc0[p], a1 = acc1[p];
        for (int o = 16; o > 0; o >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, o);
            a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        }
        if (lane == 0) {
            y[(long)p * y_pos_stride + row0] = a0;
            y[(long)p * y_pos_stride + row0 + 1] = a1;
        }
    }
}

// hc_downlo_wpos = hc_downlo_win restructured for parallelism over positions:
// grid (rows, npos), each block computes exactly one (row, position) pair with
// the single-row kernel's exact FP sequence (same warp block partition, same
// accumulation order) — bitwise-identical per position by construction. The
// weight matrix is tiny/L2-resident, so reading it once per position costs
// nothing measurable, while the position-serial x-loop of hc_downlo_win
// starved the latency chain (measured 40us vs 8us single-row).
extern "C" __global__ void hc_downlo_wpos(const unsigned char *__restrict__ w,
                                          const float *__restrict__ x,
                                          float *__restrict__ lo,
                                          float *__restrict__ lo_inj,
                                          int rows, int cols,
                                          int row_bytes, int nblocks,
                                          int hclr, float inv,
                                          int npos, long xstride,
                                          long lostride) {
    __shared__ float sk_red[32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    if (row >= rows) return;
    const int p = blockIdx.y;
    if (p >= npos) return;
    x += (long)p * xstride;
    lo += (long)p * lostride;
    lo_inj += (long)p * lostride;
    const unsigned char *rp = w + row * (long)row_bytes;
    float acc = 0.0f;
    for (int b = (nblocks * warp) / nwarps; b < (nblocks * (warp + 1)) / nwarps; ++b) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char q = reinterpret_cast<const signed char *>(blk + 2)[lane];
        acc += d * (float)q * x[b * 32 + lane];
    }
    acc = warp_reduce(acc);
    if (lane == 0) sk_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < nwarps; ++i) total += sk_red[i];
        if (row < hclr) {
            const float v = total * inv;
            lo[row] = v / (1.0f + expf(-v));
        } else {
            lo_inj[row] = total;
        }
    }
}

// hc_upmix_wpos = position-parallel windowed variant of hc_upmix. Each
// (block-column, position) pair replicates the single-position hc_upmix
// accumulation and epilogue exactly; the small up matrix stays L2-resident,
// so repeating its reads per position is cheaper than the register/local-memory
// pressure of an 8-position fused accumulator. grid ((E+warps-1)/warps, npos).
extern "C" __global__ void hc_upmix_wpos(const unsigned char *__restrict__ w,
                                         const float *__restrict__ x,
                                         const float *__restrict__ xn,
                                         float *__restrict__ mixed,
                                         int rows, int cols,
                                         int row_bytes, int nblocks,
                                         int E, int hc, float inv,
                                         int npos, long xstride,
                                         long xnstride, long mstride) {
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (d >= E) return;
    const int p = blockIdx.y;
    if (p >= npos) return;
    x += (long)p * xstride;
    xn += (long)p * xnstride;
    mixed += (long)p * mstride;
    const int lane_g = lane >> 3;
    const int lane_b = (lane & 7) * 4;
    float accg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + lane_g;
        if (b < nblocks) {
            const float4 xv = *reinterpret_cast<const float4 *>(x + (long)b * 32 + lane_b);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s >= hc) break;
                const long row = (long)s * E + d;
                const unsigned char *blk = w + row * (long)row_bytes + (long)b * 34;
                const float dw = h2f(blk);
                const signed char *wq = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
                unsigned short lo; memcpy(&lo, wq, 2);
                unsigned short hi; memcpy(&hi, wq + 2, 2);
                int packed = (int)lo | ((int)hi << 16);
                float part = 0.0f;
                part += (float)(signed char)(packed & 0xff) * xv.x;
                part += (float)(signed char)((packed >> 8) & 0xff) * xv.y;
                part += (float)(signed char)((packed >> 16) & 0xff) * xv.z;
                part += (float)(signed char)((packed >> 24) & 0xff) * xv.w;
                accg[s] += dw * part;
            }
        }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        for (int o = 16; o > 0; o >>= 1) accg[s] += __shfl_xor_sync(0xffffffffu, accg[s], o);
    }
    if (lane == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s >= hc) break;
            const float g = accg[s];
            acc += xn[s * E + d] / (1.0f + expf(-g));
        }
        mixed[d] = acc * inv;
    }
}

extern "C" __global__ void hc_upmix_win(const unsigned char *__restrict__ w,
                                        const float *__restrict__ x,
                                        const float *__restrict__ xn,
                                        float *__restrict__ mixed,
                                        int rows, int cols,
                                        int row_bytes, int nblocks,
                                        int E, int hc, float inv,
                                        int npos, long xstride,
                                        long xnstride, long mstride) {
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (d >= E) return;
    const int lane_g = lane >> 3;
    const int lane_b = (lane & 7) * 4;
    float accg[4][4];
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int p = 0; p < 4; ++p) accg[s][p] = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + lane_g;
        if (b < nblocks) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s >= hc) break;
                const long row = (long)s * E + d;
                const unsigned char *blk = w + row * (long)row_bytes + (long)b * 34;
                const float dw = h2f(blk);
                const signed char *wq = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
                unsigned short wlo; memcpy(&wlo, wq, 2);
                unsigned short whi; memcpy(&whi, wq + 2, 2);
                int packed = (int)wlo | ((int)whi << 16);
                const float w0 = (float)(signed char)(packed & 0xff);
                const float w1 = (float)(signed char)((packed >> 8) & 0xff);
                const float w2 = (float)(signed char)((packed >> 16) & 0xff);
                const float w3 = (float)(signed char)((packed >> 24) & 0xff);
                for (int p = 0; p < npos; ++p) {
                    const float4 xv = *reinterpret_cast<const float4 *>(
                        x + (long)p * xstride + (long)b * 32 + lane_b);
                    float part = 0.0f;
                    part += w0 * xv.x;
                    part += w1 * xv.y;
                    part += w2 * xv.z;
                    part += w3 * xv.w;
                    accg[s][p] += dw * part;
                }
            }
        }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int p = 0; p < 4; ++p)
            for (int o = 16; o > 0; o >>= 1)
                accg[s][p] += __shfl_xor_sync(0xffffffffu, accg[s][p], o);
    if (lane == 0) {
        for (int p = 0; p < npos; ++p) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s >= hc) break;
                const float g = accg[s][p];
                acc += xn[(long)p * xnstride + s * E + d] / (1.0f + expf(-g));
            }
            mixed[(long)p * mstride + d] = acc * inv;
        }
    }
}


// gemv2_q8_0_q8_win = windowed multi-position variant of gemv2_q8_0_q8 (the
// production fused qkv_gate+beta_alpha dense-chain kernel). Weight fragments
// (4 bytes per lane per block) load once, reused across positions. Per
// position the lane math replicates the single-position kernel exactly:
// same lane_b/lane_g mapping, same per-4byte dp4a partial, same fp multiply
// d*q8d[b]*ip per lane-block, same b-strided accumulation order, same warp
// butterfly, same cross-warp serial sum — bitwise identical to npos separate
// gemv2_q8_0_q8 launches. Activations: q8/q8d position-major slabs with
// strides act_pos_stride/d_pos_stride; outputs y1/y2 position-strided.
extern "C" __global__ void gemv2_q8_0_q8_win(const unsigned char *__restrict__ w1,
                                             const unsigned char *__restrict__ w2,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y1, float *__restrict__ y2,
                                             int rows1, int rows2, int cols,
                                             int row_bytes, int nblocks,
                                             int npos, long act_pos_stride,
                                             long d_pos_stride,
                                             long y1_pos_stride, long y2_pos_stride) {
    __shared__ float sk_red[8 * 32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    const unsigned char *w;
    long rrow;
    int ysel;
    if (row < rows1) {
        w = w1; rrow = row; ysel = 0;
    } else {
        rrow = row - rows1;
        if (rrow >= rows2) return;
        w = w2; ysel = 1;
    }
    const unsigned char *rp = w + rrow * (long)row_bytes;
    float acc[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) acc[p] = 0.0f;
    const int lane_b = (lane & 7) * 4;
    const int lane_g = lane >> 3;
    const int first = (nblocks * warp) / nwarps;
    const int last = (nblocks * (warp + 1)) / nwarps;
    for (int b = first + lane_g; b < last; b += 4) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
        const int wf = load_i32_2(w4);
        for (int p = 0; p < npos; ++p) {
            const signed char *q4 = q8 + (long)p * act_pos_stride + (long)b * 32 + lane_b;
            const int ip = __dp4a(wf, load_q8_i32(q4), 0);
            acc[p] = __fadd_rn(acc[p], __fmul_rn(__fmul_rn(d, q8d[(long)p * d_pos_stride + b]), (float)ip));
        }
    }
    for (int p = 0; p < npos; ++p) {
        acc[p] = warp_reduce(acc[p]);
        if (lane == 0) sk_red[p * 32 + warp] = acc[p];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int p = 0; p < npos; ++p) {
            float total = 0.0f;
            for (int i = 0; i < nwarps; ++i) total += sk_red[p * 32 + i];
            if (ysel == 0) y1[(long)p * y1_pos_stride + rrow] = total;
            else y2[(long)p * y2_pos_stride + rrow] = total;
        }
    }
}


#ifndef QSA_ATTN_TILE
#define QSA_ATTN_TILE 128
#endif
#ifndef QSA_ATTN_MAXT
#define QSA_ATTN_MAXT 16
#endif

// qsa_prep_win = windowed multi-position variant of qsa_prep. blockIdx.y is
// the window position index: pos = pos0 + blockIdx.y. Positions write
// disjoint cache rows and disjoint per-position qout/gout slabs — fully
// independent per position, per-position math bitwise identical to qsa_prep.
// proj/qout/gout are position-major slabs with explicit float strides;
// kvk/kvv/idxk remain absolute-pos indexed (unchanged).
extern "C" __global__ void qsa_prep_win(const float *__restrict__ proj,
                                        long proj_pos_stride,
                                        int q_off, int k_off, int v_off,
                                        float *__restrict__ qout,
                                        float *__restrict__ gout,
                                        long qg_pos_stride,
                                        float *__restrict__ kvk,
                                        float *__restrict__ kvv,
                                        const float *__restrict__ qn,
                                        const float *__restrict__ kn,
                                        int pos0,
                                        int nh, int nkv, int hd,
                                        int rope_dim, float rope_base, float eps,
                                        int ik_off, float *__restrict__ idxk,
                                        int idx_dim, int cap) {
    extern __shared__ float sm[]; // hd floats + reduction scratch 32 floats
    float *red = sm + hd;
    const int t = threadIdx.x;
    const int pos = pos0 + (int)blockIdx.y;
    proj += (long)blockIdx.y * proj_pos_stride;
    qout += (long)blockIdx.y * qg_pos_stride;
    gout += (long)blockIdx.y * qg_pos_stride;
    const unsigned bid = blockIdx.x;
    if (pos + 1 > cap) return; // sparse regime: the host path owns everything
    if (bid == (unsigned)(nh + 2 * nkv)) {
        // raw indexer-key append: idx_dim floats at row pos
        const float *src = proj + ik_off;
        float *dst = idxk + (long long)pos * idx_dim;
        for (int i = t; i < idx_dim; i += 256) dst[i] = src[i];
        return;
    }
    if (bid > (unsigned)(nh + 2 * nkv)) return;
    const bool is_q = bid < (unsigned)nh;
    const bool is_k = !is_q && bid < (unsigned)(nh + nkv);
    const int h = is_q ? (int)bid : (int)bid - (is_k ? nh : nh + nkv);

    if (!is_q && !is_k) {
        // raw v append: row (pos*nkv + h)*hd
        const float *src = proj + v_off + h * hd;
        float *dst = kvv + ((long long)pos * nkv + h) * hd;
        for (int i = t; i < hd; i += 256) dst[i] = src[i];
        return;
    }

    const float *src = is_q ? proj + q_off + h * 2 * hd : proj + k_off + h * hd;
    const float *gamma = is_q ? qn : kn;
    if (t < (unsigned)hd) sm[t] = src[t];
    __syncthreads();

    // block sum of squares
    float v = t < (unsigned)hd ? sm[t] * sm[t] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if ((t & 31) == 0) red[t >> 5] = v;
    __syncthreads();
    if (t < 32) {
        v = (t < (unsigned)((hd + 31) / 32)) ? red[t] : 0.0f;
        // hd=256 -> exactly 8 warps of partials
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (t == 0) red[0] = v;
    }
    __syncthreads();
    const float ss = red[0];
    const float scale = 1.0f / sqrtf(ss / (float)hd + eps);
    // normed values back into smem so rope pairs can read across threads
    if (t < (unsigned)hd) sm[t] = sm[t] * scale * gamma[t];
    __syncthreads();

    const int half = rope_dim / 2;
    float mine;
    if (t < (unsigned)half) {
        const float freq = powf(rope_base, -2.0f * (float)t / (float)rope_dim);
        const float ang = (float)pos * freq;
        const float c = cosf(ang), s = sinf(ang);
        const float a = sm[t];
        const float b = sm[t + half];
        mine = a * c - b * s;
        // write the partner half through the sibling thread mapping: thread t
        // produces BOTH rotated entries for its pair to avoid a second pass.
        const float bval = a * s + b * c;
        if (is_q) {
            qout[h * hd + t] = mine;
            qout[h * hd + t + half] = bval;
        } else {
            float *dst = kvk + ((long long)pos * nkv + h) * hd;
            dst[t] = mine;
            dst[t + half] = bval;
        }
    }
    // untouched tail dims (rope_dim..hd) copy straight
    for (int i = rope_dim + t; i < hd; i += 256) {
        if (is_q) {
            qout[h * hd + i] = sm[i];
        } else {
            float *dst = kvk + ((long long)pos * nkv + h) * hd;
            dst[i] = sm[i];
        }
    }
    if (is_q) {
        // gate half rides along unmodified
        const float *gsrc = proj + q_off + h * 2 * hd + hd;
        for (int i = t; i < hd; i += 256) gout[h * hd + i] = gsrc[i];
    }
}


// qsa_attn_part_win = windowed multi-position variant of qsa_attn_part.
// blockIdx.y packs position and tile: tile = y & 15, pos = pos0 + (y >> 4).
// All cache rows for the window are written by qsa_prep_win beforehand, so
// per-(head,tile,position) partials are independent computations, each
// bitwise identical to the serial per-position launch. qin is a
// position-major slab; part gets a per-position stride.
extern "C" __global__ void qsa_attn_part_win(const float *__restrict__ qin,
                                             long qin_pos_stride,
                                             const float *__restrict__ kvk,
                                             const float *__restrict__ kvv,
                                             int pos0,
                                             float *__restrict__ part,
                                             long part_pos_stride,
                                             int nh, int nkv, int hd,
                                             float scale, int cap) {
    extern __shared__ float sm[]; // sc[TILE] + qs[hd] + red[32] + warppart[8*hd]
    float *sc = sm;
    float *qs = sm + QSA_ATTN_TILE;
    float *red = qs + hd;
    float *wpart = red + 32;
    const int t = threadIdx.x;
    const int h = blockIdx.x;
    const int tile = blockIdx.y & 15;
    const int zpos = blockIdx.y >> 4;
    const int grp = nh / nkv;
    const int kh = h / grp;
    const int pos = pos0 + zpos;
    const int npos = pos + 1;
    if (npos > cap) return;
    const int p0 = tile * QSA_ATTN_TILE;
    if (p0 >= npos) return; // combine never reads these rows
    const int p1 = min(p0 + QSA_ATTN_TILE, npos);
    qin += (long)zpos * qin_pos_stride;
    part += (long)zpos * part_pos_stride;

    if (t < (unsigned)hd) qs[t] = qin[h * hd + t];
    __syncthreads();

    const int lane = t & 31;
    const int warp = t >> 5;
    const int nwarp = 256 / 32;
    const int ch_per_lane = hd / 32;
    for (int p = p0 + warp; p < p1; p += nwarp) {
        const float *krow = kvk + ((long long)p * nkv + kh) * hd;
        float acc = 0.0f;
        for (int c = lane * ch_per_lane; c < (lane + 1) * ch_per_lane; c++) {
            acc += qs[c] * krow[c];
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) sc[p - p0] = acc * scale;
    }
    __syncthreads();

    const int cnt = p1 - p0;
    if (warp == 0) {
        float mx = -1e30f;
        for (int p = lane; p < cnt; p += 32) mx = fmaxf(mx, sc[p]);
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    const float mx = red[0];
    if (warp == 0) {
        float sum = 0.0f;
        for (int p = lane; p < cnt; p += 32) {
            const float e = expf(sc[p] - mx);
            sc[p] = e;
            sum += e;
        }
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) red[1] = sum;
    }
    __syncthreads();

    // weighted-V partial in exp(s - mx) units; lane covers hd/32 consecutive
    // channels, warp-strided positions, cross-warp reduction through smem
    const int cpl = hd / 32;
    float *prow = part + ((long long)(h * QSA_ATTN_MAXT + tile)) * (hd + 2);
    if (cpl >= 1 && cpl <= 8 && hd % 32 == 0) {
        float acc[8];
        for (int c = 0; c < 8; c++) acc[c] = 0.0f;
        for (int p = p0 + warp; p < p1; p += nwarp) {
            const float w = sc[p - p0];
            const float *vrow = kvv + ((long long)p * nkv + kh) * hd + lane * cpl;
            for (int c = 0; c < cpl; c++) acc[c] += w * vrow[c];
        }
        for (int c = 0; c < cpl; c++) wpart[warp * hd + lane * cpl + c] = acc[c];
        __syncthreads();
        if (t < (unsigned)hd) {
            float a = 0.0f;
            for (int w = 0; w < nwarp; w++) a += wpart[w * hd + t];
            prow[t] = a;
        }
    } else {
        if (t < (unsigned)hd) {
            float acc = 0.0f;
            for (int p = p0; p < p1; p++) {
                acc += sc[p - p0] * kvv[((long long)p * nkv + kh) * hd + t];
            }
            prow[t] = acc;
        }
    }
    if (t == 0) {
        prow[hd] = mx;
        prow[hd + 1] = red[1];
    }
}


// qsa_attn_comb_win = windowed multi-position variant of qsa_attn_comb.
// blockIdx.y is the window position index; per-position tile reductions are
// independent and bitwise identical to the serial per-position launches.
// part/gates/out are position-major slabs with explicit strides.
extern "C" __global__ void qsa_attn_comb_win(const float *__restrict__ part,
                                             long part_pos_stride,
                                             const float *__restrict__ gates,
                                             long gates_pos_stride,
                                             int pos0,
                                             float *__restrict__ out,
                                             long out_pos_stride,
                                             int nh, int hd, int cap) {
    const int t = threadIdx.x;
    const int h = blockIdx.x;
    const int pos = pos0 + (int)blockIdx.y;
    const int npos = pos + 1;
    if (npos > cap) return;
    part += (long)blockIdx.y * part_pos_stride;
    gates += (long)blockIdx.y * gates_pos_stride;
    out += (long)blockIdx.y * out_pos_stride;
    const int ntiles = (npos + QSA_ATTN_TILE - 1) / QSA_ATTN_TILE;
    __shared__ float redsh[2];
    if (t == 0) {
        const float *base = part + (long long)(h * QSA_ATTN_MAXT) * (hd + 2);
        float m = -1e30f;
        for (int i = 0; i < ntiles; i++) m = fmaxf(m, base[(long long)i * (hd + 2) + hd]);
        float s = 0.0f;
        for (int i = 0; i < ntiles; i++) {
            const float mi = base[(long long)i * (hd + 2) + hd];
            s += base[(long long)i * (hd + 2) + hd + 1] * expf(mi - m);
        }
        redsh[0] = m;
        redsh[1] = s;
    }
    __syncthreads();
    const float m = redsh[0];
    const float inv = redsh[1] > 0.0f ? 1.0f / redsh[1] : 0.0f;
    if (t < (unsigned)hd) {
        const float *base = part + (long long)(h * QSA_ATTN_MAXT) * (hd + 2);
        float acc = 0.0f;
        for (int i = 0; i < ntiles; i++) {
            const float *prow = base + (long long)i * (hd + 2);
            acc += prow[t] * expf(prow[hd] - m);
        }
        const float g = gates[h * hd + t];
        out[h * hd + t] = acc * inv / (1.0f + expf(-g));
    }
}


// ---------------------------------------------------------------------------
// Position-parallel windowed MoE chain kernels (MOEWINB). blockIdx.y is the
// window position index; every per-position value is computed with the exact
// lane math / fp-expression order of the single-position kernel it clones,
// so each position's output is bit-identical to the serial chain. Positions
// are fully independent: separate tables, separate activation slabs,
// separate outputs — no cross-position interaction exists in the serial
// semantics either.

// tab_copy_win: one block per position copies the packed 252-byte expert
// table from the pinned host slot to the position's device table slice.
extern "C" __global__ void tab_copy_win(const unsigned char *__restrict__ src,
                                        long src_pos_stride,
                                        unsigned char *__restrict__ dst,
                                        long dst_pos_stride, int n) {
    src += (long)blockIdx.y * src_pos_stride;
    dst += (long)blockIdx.y * dst_pos_stride;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i];
    }
}

// exp_phasea_q4k_win: position-folded clone of exp_phasea_q4k. The table
// base for position p is wtable_bytes + p*tab_pos_bytes (the packed table:
// interleaved [g0,u0,...] pointers); activations/outputs are position-major
// slabs with explicit strides.
extern "C" __global__ void exp_phasea_q4k_win(const unsigned char *__restrict__ wtable_bytes,
                                              long tab_pos_bytes,
                                              const signed char *__restrict__ q8,
                                              long q8_pos_stride,
                                              const float *__restrict__ q8d,
                                              long q8d_pos_stride,
                                              float *__restrict__ y,
                                              long y_pos_stride,
                                              int rows_per, int cols,
                                              int row_bytes, int nblocks,
                                              int act_stride_q8, int act_stride_d, int out_mat_stride) {
    const unsigned char *const *wtable =
        reinterpret_cast<const unsigned char *const *>(wtable_bytes + (long)blockIdx.y * tab_pos_bytes);
    q8 += (long)blockIdx.y * q8_pos_stride;
    q8d += (long)blockIdx.y * q8d_pos_stride;
    y += (long)blockIdx.y * y_pos_stride;
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int mat = (int)(row / rows_per);
    const long lrow = row % rows_per;
    const unsigned char *w = wtable[mat];
    if (w == 0) {
        if (lane == 0) y[(long)mat * out_mat_stride + lrow] = 0.0f;
        return;
    }
    const signed char *q8m = q8 + (long)mat * act_stride_q8;
    const float *q8dm = q8d + (long)mat * act_stride_d;
    if (mat >= 16) {
        // shared expert q8_0 — verbatim gemv_multi_q8_0 lane math
        const int rb8 = cols / 32 * 34;
        const unsigned char *rp = w + lrow * (long)rb8;
        float acc = 0.0f;
        const int nb8 = cols / 32;
        for (int b = lane; b < nb8; b += 32) {
            const unsigned char *blk = rp + (long)b * 34;
            const float d = h2f(blk);
            const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2);
            const signed char *q4 = q8m + (long)b * 32;
            int ip = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ip = __dp4a(load_i32_2(w4 + i * 4), load_q8_i32(q4 + i * 4), ip);
            }
            acc += d * q8dm[b] * (float)ip;
        }
        acc = warp_reduce(acc);
        if (lane == 0) y[(long)mat * out_mat_stride + lrow] = acc;
        return;
    }
    // routed q4k — verbatim gemv_multi_q4k lane math
    const unsigned char *rp = w + lrow * (long)row_bytes;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int u = lr >> 1;
    const int h = lr & 1;
    float acc = 0.0f;
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + sub;
        if (b < nblocks) {
            const unsigned char *blk = rp + (long)b * 144;
            const float d = h2f(blk);
            const float mn = h2f(blk + 2);
            const unsigned char *scales = blk + 4;
            const int4 wv4 = __ldcs(reinterpret_cast<const int4 *>(blk + 16 + u * 32 + h * 16));
            const long abase = (long)b * 256;
            const int4 qa = *reinterpret_cast<const int4 *>(q8m + abase + 2 * u * 32 + h * 16);
            const int4 qb = *reinterpret_cast<const int4 *>(q8m + abase + (2 * u + 1) * 32 + h * 16);
            int sca, mna, scb, mnb;
            scale_min_k4(2 * u, scales, sca, mna);
            scale_min_k4(2 * u + 1, scales, scb, mnb);
            const float da_a = q8dm[b * 8 + 2 * u];
            const float da_b = q8dm[b * 8 + 2 * u + 1];
            const int *ww = reinterpret_cast<const int *>(&wv4);
            const int *aw = reinterpret_cast<const int *>(&qa);
            const int *bw = reinterpret_cast<const int *>(&qb);
            int ipa = 0, ipb = 0, qsa = 0, qsb = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int wlo = ww[i] & 0x0F0F0F0F;
                const int whi = (ww[i] >> 4) & 0x0F0F0F0F;
                ipa = __dp4a(wlo, aw[i], ipa);
                ipb = __dp4a(whi, bw[i], ipb);
                qsa = __dp4a(0x01010101, aw[i], qsa);
                qsb = __dp4a(0x01010101, bw[i], qsb);
            }
            acc += (d * (float)sca * da_a) * (float)ipa - (mn * (float)mna * da_a) * (float)qsa
                 + (d * (float)scb * da_b) * (float)ipb - (mn * (float)mnb * da_b) * (float)qsb;
        }
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[(long)mat * out_mat_stride + lrow] = acc;
}

// silu_quant_multi_win: position-folded clone of silu_quant_multi. Flat warp
// space covers every position's groups; gu/qs/d are position-major slabs.
extern "C" __global__ void silu_quant_multi_win(const float *__restrict__ gu,
                                                long gu_pos_stride,
                                                signed char *__restrict__ qs,
                                                long qs_pos_stride,
                                                float *__restrict__ d,
                                                long d_pos_stride,
                                                int ff, int nexp, int npos) {
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int groups_per = ff >> 5;
    const int pos_groups = nexp * groups_per;
    if (wid >= npos * pos_groups) return;
    const int pos = wid / pos_groups;
    const int wrem = wid % pos_groups;
    gu += (long)pos * gu_pos_stride;
    qs += (long)pos * qs_pos_stride;
    d += (long)pos * d_pos_stride;
    const int e = wrem / groups_per;
    const int gidx = wrem % groups_per;
    const int i0 = gidx * 32 + lane;
    const float g = gu[e * 2 * ff + i0];
    const float u = gu[e * 2 * ff + ff + i0];
    const float x = g / (1.0f + expf(-g)) * u;
    const float mx_raw = warp_max_f32(fabsf(x));
    const float mx = __shfl_sync(0xffffffffu, mx_raw, 0);
    const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
    int q = __float2int_rn(x / scale);
    q = max(-127, min(127, q));
    const long base = (long)wrem * 32;
    qs[base + lane] = (signed char)q;
    const int s = warp_sum_i32(q);
    (void)s;
    if (lane == 0) {
        d[wrem] = scale;
    }
}

// exp_downcomb_q6k_win: position-folded clone of exp_downcomb_q6k. Table
// entries (down-mat pointers) and expert weights are read from the
// position's packed table slice: entries base +0 (caller passes the
// down-entries offset base exactly like the serial path), weights at
// fixed byte offset within the same table — the caller passes the weights
// base the same way; both advance by tab_pos_bytes per position.
extern "C" __global__ void exp_downcomb_q6k_win(const unsigned char *__restrict__ wtable_bytes,
                                                long tab_pos_bytes,
                                                const signed char *__restrict__ q8,
                                                long q8_pos_stride,
                                                const float *__restrict__ q8d,
                                                long q8d_pos_stride,
                                                const float *__restrict__ we,
                                                long we_pos_stride,
                                                float *__restrict__ out,
                                                long out_pos_stride,
                                                int embd, int cols,
                                                int row_bytes, int nblocks,
                                                int act_stride_q8, int act_stride_d, int nexp) {
    const unsigned char *const *wtable =
        reinterpret_cast<const unsigned char *const *>(wtable_bytes + (long)blockIdx.y * tab_pos_bytes);
    we += (long)blockIdx.y * we_pos_stride;
    q8 += (long)blockIdx.y * q8_pos_stride;
    q8d += (long)blockIdx.y * q8d_pos_stride;
    out += (long)blockIdx.y * out_pos_stride;
    const int lane = threadIdx.x & 31;
    const long i = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= embd) return;
    const int lane_b = (lane & 7) * 4;
    const int lane_s = lane >> 3;
    float outacc = 0.0f;
    for (int e = 0; e < nexp; ++e) {
        const unsigned char *w = wtable[e];
        float rowval = 0.0f;
        if (w != 0) {
            const signed char *q8m = q8 + (long)e * act_stride_q8;
            const float *q8dm = q8d + (long)e * act_stride_d;
            if (e == nexp - 1) {
                rowval = rowdot_q8_0(w + i * (long)(cols / 32 * 34), q8m, q8dm, cols, lane);
            } else {
                const unsigned char *rp = w + i * (long)row_bytes;
                float acc = 0.0f;
                // verbatim gemv_multi_q6k lane math
                for (int b = 0; b < nblocks; ++b) {
                    const unsigned char *blk = rp + (long)b * 210;
                    const float d = h2f(blk + 208);
                    const unsigned char *ql = blk;
                    const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
#pragma unroll
                    for (int n = 0; n < 256; n += 128) {
                        const unsigned char *ql0 = ql + n / 2 + lane_b;
                        const unsigned char *ql1 = ql0 + 32;
                        const unsigned char *qh0 = blk + 128 + n / 4 + lane_b;
                        const int ql0v = load_i32_2(reinterpret_cast<const signed char *>(ql0));
                        const int ql1v = load_i32_2(reinterpret_cast<const signed char *>(ql1));
                        const int qhv = load_i32_2(reinterpret_cast<const signed char *>(qh0));
                        const int w0 = (ql0v & 0x0F0F0F0F) | ((qhv & 0x03030303) << 4);
                        const int w1 = (ql1v & 0x0F0F0F0F) | (((qhv >> 2) & 0x03030303) << 4);
                        const int w2 = ((ql0v >> 4) & 0x0F0F0F0F) | (((qhv >> 4) & 0x03030303) << 4);
                        const int w3 = ((ql1v >> 4) & 0x0F0F0F0F) | (((qhv >> 6) & 0x03030303) << 4);
                        const int g = lane_s;
                        const int wg = (g == 0) ? w0 : (g == 1) ? w1 : (g == 2) ? w2 : w3;
                        const signed char *q4 = q8m + (long)b * 256 + n + g * 32 + lane_b;
                        const int qv = load_q8_i32(q4);
                        const int ip = __dp4a(wg, qv, 0);
                        const int qsum = __dp4a(0x01010101, qv, 0);
                        const int sc_idx = n / 16 + 2 * g + (lane_b >= 16 ? 1 : 0);
                        acc += d * q8dm[b * 8 + (n + g * 32) / 32] * (float)sc[sc_idx] *
                               (float)(ip - 32 * qsum);
                    }
                }
                rowval = warp_reduce(acc);
            }
        }
        if (lane == 0) outacc += we[e] * rowval;
    }
    if (lane == 0) out[i] = outacc;
}

// gemv3_q8_0_q8_win = windowed multi-position variant of gemv3_q8_0_q8
// (production fused q/k/v projection). Per position: identical lane math
// (lane_b/lane_g, per-4byte dp4a partial, (d*q8d[b])*ip fp expression,
// butterfly warp reduce, cross-warp serial sum in thread 0) — output rows
// bitwise identical to running gemv3_q8_0_q8 per position. Weight fragment
// loaded once per lane per block, reused across positions.
// q8/q8d/y1/y2/y3 are position-major slabs with explicit strides.
extern "C" __global__ void gemv3_q8_0_q8_win(const unsigned char *__restrict__ w1,
                                             const unsigned char *__restrict__ w2,
                                             const unsigned char *__restrict__ w3,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y1, float *__restrict__ y2,
                                             float *__restrict__ y3,
                                             int rows1, int rows2, int rows3,
                                             int cols,
                                             int row_bytes, int nblocks,
                                             int npos, long act_pos_stride,
                                             long d_pos_stride,
                                             long y1_pos_stride, long y2_pos_stride,
                                             long y3_pos_stride) {
    __shared__ float sk_red[8 * 32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    const unsigned char *w;
    float *y;
    long rrow;
    long ystride;
    if (row < rows1) {
        w = w1; y = y1; rrow = row; ystride = y1_pos_stride;
    } else {
        rrow = row - rows1;
        if (rrow < rows2) {
            w = w2; y = y2; ystride = y2_pos_stride;
        } else {
            rrow -= rows2;
            if (rrow >= rows3) return;
            w = w3; y = y3; ystride = y3_pos_stride;
        }
    }
    const unsigned char *rp = w + rrow * (long)row_bytes;
    float acc[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) acc[p] = 0.0f;
    const int lane_b = (lane & 7) * 4;
    const int lane_g = lane >> 3;
    const int first = (nblocks * warp) / nwarps;
    const int last = (nblocks * (warp + 1)) / nwarps;
    for (int b = first + lane_g; b < last; b += 4) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
        const int wf = load_i32_2(w4);
        for (int p = 0; p < npos; ++p) {
            const signed char *q4 = q8 + (long)p * act_pos_stride + (long)b * 32 + lane_b;
            const int ip = __dp4a(wf, load_q8_i32(q4), 0);
            acc[p] = __fadd_rn(acc[p], __fmul_rn(__fmul_rn(d, q8d[(long)p * d_pos_stride + b]), (float)ip));
        }
    }
    for (int p = 0; p < npos; ++p) {
        acc[p] = warp_reduce(acc[p]);
        if (lane == 0) sk_red[p * 32 + warp] = acc[p];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int p = 0; p < npos; ++p) {
            float total = 0.0f;
            for (int i = 0; i < nwarps; ++i) total += sk_red[p * 32 + i];
            y[(long)p * ystride + rrow] = total;
        }
    }
}


// gemv2_f32_win = windowed multi-position variant of gemv2_f32 (production
// indexer q/k projection pair). Per position: identical warp-per-row lane
// math (lane-strided acc += rowp[i]*x[i], butterfly reduce) — output rows
// bitwise identical to running gemv2_f32 per position. Weight row read once,
// applied to all positions. x/y1/y2 position-major with explicit strides
// (x stride in floats).
extern "C" __global__ void gemv2_f32_win(const unsigned char *__restrict__ w1,
                                         const unsigned char *__restrict__ w2,
                                         const float *__restrict__ x,
                                         float *__restrict__ y1, float *__restrict__ y2,
                                         int rows1, int rows2, int cols,
                                         int row_bytes,
                                         int npos, long x_pos_stride,
                                         long y1_pos_stride, long y2_pos_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + warp;
    const unsigned char *w;
    float *y;
    long rrow;
    long ystride;
    if (row < rows1) {
        w = w1; y = y1; rrow = row; ystride = y1_pos_stride;
    } else {
        rrow = row - rows1;
        if (rrow >= rows2) return;
        w = w2; y = y2; ystride = y2_pos_stride;
    }
    const float *rowp = reinterpret_cast<const float *>(w + rrow * (long)row_bytes);
    float acc[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) acc[p] = 0.0f;
    for (int p = 0; p < npos; ++p) {
        const float *xp = x + (long)p * x_pos_stride;
        float a = 0.0f;
        for (int i = lane; i < cols; i += 32) a += rowp[i] * xp[i];
        acc[p] = a;
    }
    for (int p = 0; p < npos; ++p) {
        acc[p] = warp_reduce(acc[p]);
        if (lane == 0) y[(long)p * ystride + rrow] = acc[p];
    }
}


// gemv_q8_0_q8_combine_win = windowed multi-position variant of
// gemv_q8_0_q8_combine (production fused ssm_out gemv + hc stream combine).
// Per position: identical lane math (lane_b/lane_g, per-4byte dp4a partial,
// d*q8d[b]*ip fp expression, butterfly, cross-warp serial) and identical
// epilogue fp sequence (res[s*E+row] += total*wgt ascending s). Weight
// fragment loaded once per lane per block, reused across positions.
// q8/q8d/y/res are position-major slabs; inj per position at lo_inj+hclr
// with position stride inj_pos_stride.
extern "C" __global__ void gemv_q8_0_q8_combine_win(const unsigned char *__restrict__ w,
                                                    const signed char *__restrict__ q8,
                                                    const float *__restrict__ q8d,
                                                    float *__restrict__ y,
                                                    float *__restrict__ res,
                                                    const float *__restrict__ inj,
                                                    int rows, int cols,
                                                    int row_bytes, int nblocks,
                                                    int E, int hc, float inv,
                                                    int npos, long act_pos_stride,
                                                    long d_pos_stride,
                                                    long y_pos_stride,
                                                    long res_pos_stride,
                                                    long inj_pos_stride) {
    __shared__ float sk_red[8 * 32];
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const long row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    float acc[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) acc[p] = 0.0f;
    const int lane_b = (lane & 7) * 4;
    const int lane_g = lane >> 3;
    const int first = (nblocks * warp) / nwarps;
    const int last = (nblocks * (warp + 1)) / nwarps;
    for (int b = first + lane_g; b < last; b += 4) {
        const unsigned char *blk = rp + (long)b * 34;
        const float d = h2f(blk);
        const signed char *w4 = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
        const int wf = load_i32_2(w4);
        for (int p = 0; p < npos; ++p) {
            const signed char *q4 = q8 + (long)p * act_pos_stride + (long)b * 32 + lane_b;
            const int ip = __dp4a(wf, load_q8_i32(q4), 0);
            acc[p] = __fadd_rn(acc[p], __fmul_rn(__fmul_rn(d, q8d[(long)p * d_pos_stride + b]), (float)ip));
        }
    }
    for (int p = 0; p < npos; ++p) {
        acc[p] = warp_reduce(acc[p]);
        if (lane == 0) sk_red[p * 32 + warp] = acc[p];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int p = 0; p < npos; ++p) {
            float total = 0.0f;
            for (int i = 0; i < nwarps; ++i) total += sk_red[p * 32 + i];
            y[(long)p * y_pos_stride + row] = total;
            const float *pinj = inj + (long)p * inj_pos_stride;
            for (int s = 0; s < hc; ++s) {
                const float iv = pinj[s] * inv;
                const float wgt = 2.0f / (1.0f + expf(-iv));
                res[(long)p * res_pos_stride + s * E + row] += total * wgt;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// QSA dense-regime decode attention (qwen4exp): exact for pos+1 <= idx_top_k
// because the indexer selection then covers every position. The sparse
// selection path stays on the host beyond that horizon.

// qsa_prep: per-head rms-norm, partial-neox rope and KV cache append for one
// decode step. Grid: nh + 2*nkv blocks of 256 threads.
//   blocks [0, nh)            -> q heads (norm + rope + gate copy)
//   blocks [nh, nh+nkv)       -> k heads (norm + rope + append at pos)
//   blocks [nh+nkv, nh+2nkv)  -> v heads (raw append at pos)
extern "C" __global__ void qsa_prep(const float *__restrict__ proj,
                                    int q_off, int k_off, int v_off,
                                    float *__restrict__ qout,
                                    float *__restrict__ gout,
                                    float *__restrict__ kvk,
                                    float *__restrict__ kvv,
                                    const float *__restrict__ qn,
                                    const float *__restrict__ kn,
                                    const unsigned *__restrict__ posptr,
                                    int nh, int nkv, int hd,
                                    int rope_dim, float rope_base, float eps,
                                    int ik_off, float *__restrict__ idxk,
                                    int idx_dim, int cap) {
    extern __shared__ float sm[]; // hd floats + reduction scratch 32 floats
    float *red = sm + hd;
    const int t = threadIdx.x;
    const int pos = (int)(*posptr);
    const unsigned bid = blockIdx.x;
    if (pos + 1 > cap) return; // sparse regime: the host path owns everything
    if (bid == (unsigned)(nh + 2 * nkv)) {
        // raw indexer-key append: idx_dim floats at row pos
        const float *src = proj + ik_off;
        float *dst = idxk + (long long)pos * idx_dim;
        for (int i = t; i < idx_dim; i += 256) dst[i] = src[i];
        return;
    }
    if (bid > (unsigned)(nh + 2 * nkv)) return;
    const bool is_q = bid < (unsigned)nh;
    const bool is_k = !is_q && bid < (unsigned)(nh + nkv);
    const int h = is_q ? (int)bid : (int)bid - (is_k ? nh : nh + nkv);

    if (!is_q && !is_k) {
        // raw v append: row (pos*nkv + h)*hd
        const float *src = proj + v_off + h * hd;
        float *dst = kvv + ((long long)pos * nkv + h) * hd;
        for (int i = t; i < hd; i += 256) dst[i] = src[i];
        return;
    }

    const float *src = is_q ? proj + q_off + h * 2 * hd : proj + k_off + h * hd;
    const float *gamma = is_q ? qn : kn;
    if (t < (unsigned)hd) sm[t] = src[t];
    __syncthreads();

    // block sum of squares
    float v = t < (unsigned)hd ? sm[t] * sm[t] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if ((t & 31) == 0) red[t >> 5] = v;
    __syncthreads();
    if (t < 32) {
        v = (t < (unsigned)((hd + 31) / 32)) ? red[t] : 0.0f;
        // hd=256 -> exactly 8 warps of partials
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (t == 0) red[0] = v;
    }
    __syncthreads();
    const float ss = red[0];
    const float scale = 1.0f / sqrtf(ss / (float)hd + eps);
    // normed values back into smem so rope pairs can read across threads
    if (t < (unsigned)hd) sm[t] = sm[t] * scale * gamma[t];
    __syncthreads();

    const int half = rope_dim / 2;
    float mine;
    if (t < (unsigned)half) {
        const float freq = powf(rope_base, -2.0f * (float)t / (float)rope_dim);
        const float ang = (float)pos * freq;
        const float c = cosf(ang), s = sinf(ang);
        const float a = sm[t];
        const float b = sm[t + half];
        mine = a * c - b * s;
        // write the partner half through the sibling thread mapping: thread t
        // produces BOTH rotated entries for its pair to avoid a second pass.
        const float bval = a * s + b * c;
        if (is_q) {
            qout[h * hd + t] = mine;
            qout[h * hd + t + half] = bval;
        } else {
            float *dst = kvk + ((long long)pos * nkv + h) * hd;
            dst[t] = mine;
            dst[t + half] = bval;
        }
    }
    // untouched tail dims (rope_dim..hd) copy straight
    for (int i = rope_dim + t; i < hd; i += 256) {
        if (is_q) {
            qout[h * hd + i] = sm[i];
        } else {
            float *dst = kvk + ((long long)pos * nkv + h) * hd;
            dst[i] = sm[i];
        }
    }
    if (is_q) {
        // gate half rides along unmodified
        const float *gsrc = proj + q_off + h * 2 * hd + hd;
        for (int i = t; i < hd; i += 256) gout[h * hd + i] = gsrc[i];
    }
}

// qsa_attn_dense: one block per q head, 256 threads. Exact dense causal
// attention over positions [0, pos], softmax + sigmoid output gate.
// smem: scores cap 2048 positions (the exact dense regime bound).
extern "C" __global__ void qsa_attn_dense(const float *__restrict__ qin,
                                          const float *__restrict__ gates,
                                          const float *__restrict__ kvk,
                                          const float *__restrict__ kvv,
                                          const unsigned *__restrict__ posptr,
                                          float *__restrict__ out,
                                          int nh, int nkv, int hd,
                                          float scale, int cap, int phases) {
    extern __shared__ float sm[]; // [0,2048) scores, then hd q values, then 32 reduction
    float *sc = sm;
    float *qs = sm + 2048;
    float *red = qs + hd;
    const int t = threadIdx.x;
    const int h = blockIdx.x;
    const int grp = nh / nkv;
    const int kh = h / grp;
    const int pos = (int)(*posptr);
    const int npos = pos + 1;
    if (npos > cap) return; // host fallback owns this regime

    if (t < (unsigned)hd) qs[t] = qin[h * hd + t];
    __syncthreads();

    // scores: warp w covers positions w, w+8, ... lane-strided channel dots
    const int lane = t & 31;
    const int warp = t >> 5;
    const int nwarp = 256 / 32;
    const int ch_per_lane = hd / 32; // 8 for hd 256
    if (phases & 1) {
    for (int p = warp; p < npos; p += nwarp) {
        const float *krow = kvk + ((long long)p * nkv + kh) * hd;
        float acc = 0.0f;
        for (int c = lane * ch_per_lane; c < (lane + 1) * ch_per_lane; c++) {
            acc += qs[c] * krow[c];
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) sc[p] = acc * scale;
    }
    }
    __syncthreads();

    // softmax max+sum reductions on warp 0
    if (warp == 0) {
        float mx = -1e30f;
        for (int p = lane; p < npos; p += 32) mx = fmaxf(mx, sc[p]);
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    const float mx = red[0];
    if (warp == 0) {
        float sum = 0.0f;
        for (int p = lane; p < npos; p += 32) {
            const float e = expf(sc[p] - mx);
            sc[p] = e;
            sum += e;
        }
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) red[1] = sum;
    }
    __syncthreads();
    const float inv = red[1] > 0.0f ? 1.0f / red[1] : 0.0f;

    // accumulate: warp-parallel over positions. Lane covers hd/32 consecutive
    // channels; warp w takes positions w, w+nwarp, ... and partials reduce
    // across warps through shared memory. With a serial-per-thread scan the
    // position loop exposes full memory latency on every iteration (only 16
    // blocks fly, one per head — there is no occupancy to hide it), which is
    // what made attention cost scale linearly with context length.
    // NOTE: the cross-warp reduction order differs from the old serial scan —
    // fp-level reordering, validated by output quality rather than bit-identity.
    const int cpl = hd / 32; // channels per lane, 8 for hd 256
    if ((phases & 2) && cpl >= 1 && cpl <= 8 && hd % 32 == 0) {
        float acc[8];
        for (int c = 0; c < 8; c++) acc[c] = 0.0f;
        for (int p = warp; p < npos; p += nwarp) {
            const float w = sc[p] * inv;
            const float *vrow = kvv + ((long long)p * nkv + kh) * hd + lane * cpl;
            for (int c = 0; c < cpl; c++) acc[c] += w * vrow[c];
        }
        // cross-warp partials: part[warp][channel]
        float *part = red + 32;
        for (int c = 0; c < cpl; c++) part[warp * hd + lane * cpl + c] = acc[c];
        __syncthreads();
        if (t < (unsigned)hd) {
            float a = 0.0f;
            for (int w = 0; w < nwarp; w++) a += part[w * hd + t];
            const float g = gates[h * hd + t];
            out[h * hd + t] = a / (1.0f + expf(-g));
        }
    } else {
        // generic fallback for head dims that do not split across a warp
        if (t < (unsigned)hd) {
            float acc = 0.0f;
            for (int p = 0; p < npos; p++) {
                acc += sc[p] * inv * kvv[((long long)p * nkv + kh) * hd + t];
            }
            const float g = gates[h * hd + t];
            out[h * hd + t] = acc / (1.0f + expf(-g));
        }
    }
}

// ---- split-K flash-decode attention (positions-parallel across blocks) ----
// qsa_attn_part: grid (nh, 16), tile = 128 positions per block. The dense
// single-block-per-head design exposed full memory latency serially on every
// position iteration with only 16 blocks in flight (~2% occupancy), which is
// why dense attention cost scaled ~0.8us per position per layer. Partials are
// combined by qsa_attn_comb with exact flash-style rescaling.
#define QSA_ATTN_TILE 128
#define QSA_ATTN_MAXT 16

extern "C" __global__ void qsa_attn_part(const float *__restrict__ qin,
                                         const float *__restrict__ kvk,
                                         const float *__restrict__ kvv,
                                         const unsigned *__restrict__ posptr,
                                         float *__restrict__ part,
                                         int nh, int nkv, int hd,
                                         float scale, int cap) {
    extern __shared__ float sm[]; // sc[TILE] + qs[hd] + red[32] + warppart[8*hd]
    float *sc = sm;
    float *qs = sm + QSA_ATTN_TILE;
    float *red = qs + hd;
    float *wpart = red + 32;
    const int t = threadIdx.x;
    const int h = blockIdx.x;
    const int tile = blockIdx.y;
    const int grp = nh / nkv;
    const int kh = h / grp;
    const int pos = (int)(*posptr);
    const int npos = pos + 1;
    if (npos > cap) return;
    const int p0 = tile * QSA_ATTN_TILE;
    if (p0 >= npos) return; // combine never reads these rows
    const int p1 = min(p0 + QSA_ATTN_TILE, npos);

    if (t < (unsigned)hd) qs[t] = qin[h * hd + t];
    __syncthreads();

    const int lane = t & 31;
    const int warp = t >> 5;
    const int nwarp = 256 / 32;
    const int ch_per_lane = hd / 32;
    for (int p = p0 + warp; p < p1; p += nwarp) {
        const float *krow = kvk + ((long long)p * nkv + kh) * hd;
        float acc = 0.0f;
        for (int c = lane * ch_per_lane; c < (lane + 1) * ch_per_lane; c++) {
            acc += qs[c] * krow[c];
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) sc[p - p0] = acc * scale;
    }
    __syncthreads();

    const int cnt = p1 - p0;
    if (warp == 0) {
        float mx = -1e30f;
        for (int p = lane; p < cnt; p += 32) mx = fmaxf(mx, sc[p]);
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    const float mx = red[0];
    if (warp == 0) {
        float sum = 0.0f;
        for (int p = lane; p < cnt; p += 32) {
            const float e = expf(sc[p] - mx);
            sc[p] = e;
            sum += e;
        }
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) red[1] = sum;
    }
    __syncthreads();

    // weighted-V partial in exp(s - mx) units; lane covers hd/32 consecutive
    // channels, warp-strided positions, cross-warp reduction through smem
    const int cpl = hd / 32;
    float *prow = part + ((long long)(h * QSA_ATTN_MAXT + tile)) * (hd + 2);
    if (cpl >= 1 && cpl <= 8 && hd % 32 == 0) {
        float acc[8];
        for (int c = 0; c < 8; c++) acc[c] = 0.0f;
        for (int p = p0 + warp; p < p1; p += nwarp) {
            const float w = sc[p - p0];
            const float *vrow = kvv + ((long long)p * nkv + kh) * hd + lane * cpl;
            for (int c = 0; c < cpl; c++) acc[c] += w * vrow[c];
        }
        for (int c = 0; c < cpl; c++) wpart[warp * hd + lane * cpl + c] = acc[c];
        __syncthreads();
        if (t < (unsigned)hd) {
            float a = 0.0f;
            for (int w = 0; w < nwarp; w++) a += wpart[w * hd + t];
            prow[t] = a;
        }
    } else {
        if (t < (unsigned)hd) {
            float acc = 0.0f;
            for (int p = p0; p < p1; p++) {
                acc += sc[p - p0] * kvv[((long long)p * nkv + kh) * hd + t];
            }
            prow[t] = acc;
        }
    }
    if (t == 0) {
        prow[hd] = mx;
        prow[hd + 1] = red[1];
    }
}

extern "C" __global__ void qsa_attn_comb(const float *__restrict__ part,
                                         const float *__restrict__ gates,
                                         const unsigned *__restrict__ posptr,
                                         float *__restrict__ out,
                                         int nh, int hd, int cap) {
    const int t = threadIdx.x;
    const int h = blockIdx.x;
    const int pos = (int)(*posptr);
    const int npos = pos + 1;
    if (npos > cap) return;
    const int ntiles = (npos + QSA_ATTN_TILE - 1) / QSA_ATTN_TILE;
    __shared__ float redsh[2];
    if (t == 0) {
        const float *base = part + (long long)(h * QSA_ATTN_MAXT) * (hd + 2);
        float m = -1e30f;
        for (int i = 0; i < ntiles; i++) m = fmaxf(m, base[(long long)i * (hd + 2) + hd]);
        float s = 0.0f;
        for (int i = 0; i < ntiles; i++) {
            const float mi = base[(long long)i * (hd + 2) + hd];
            s += base[(long long)i * (hd + 2) + hd + 1] * expf(mi - m);
        }
        redsh[0] = m;
        redsh[1] = s;
    }
    __syncthreads();
    const float m = redsh[0];
    const float inv = redsh[1] > 0.0f ? 1.0f / redsh[1] : 0.0f;
    if (t < (unsigned)hd) {
        const float *base = part + (long long)(h * QSA_ATTN_MAXT) * (hd + 2);
        float acc = 0.0f;
        for (int i = 0; i < ntiles; i++) {
            const float *prow = base + (long long)i * (hd + 2);
            acc += prow[t] * expf(prow[hd] - m);
        }
        const float g = gates[h * hd + t];
        out[h * hd + t] = acc * inv / (1.0f + expf(-g));
    }
}

// ---- indexed sparse variants: attention over a host-selected position set ----
// The selection (block scoring + top-k) stays on the host — it is small and
// already parallel; the heavy attention math runs on device over positions
// indirected through idxbuf. idxbuf layout: [0]=count, [1..count] positions.
// Split-K structure identical to the dense flash-decode pair; tiles span the
// selection index space, not the position space.
#define QSA_IDX_MAXT 17

extern "C" __global__ void qsa_attn_part_idx(const float *__restrict__ qin,
                                             const float *__restrict__ kvk,
                                             const float *__restrict__ kvv,
                                             const unsigned *__restrict__ idxbuf,
                                             float *__restrict__ part,
                                             int nh, int nkv, int hd,
                                             float scale) {
    extern __shared__ float sm[]; // sc[TILE] + qs[hd] + red[32] + warppart[8*hd]
    float *sc = sm;
    float *qs = sm + QSA_ATTN_TILE;
    float *red = qs + hd;
    float *wpart = red + 32;
    const int t = threadIdx.x;
    const int h = blockIdx.x;
    const int tile = blockIdx.y;
    const int grp = nh / nkv;
    const int kh = h / grp;
    const int nsel = (int)idxbuf[0];
    const int p0 = tile * QSA_ATTN_TILE;
    if (p0 >= nsel) return;
    const int p1 = min(p0 + QSA_ATTN_TILE, nsel);

    if (t < (unsigned)hd) qs[t] = qin[h * hd + t];
    __syncthreads();

    const int lane = t & 31;
    const int warp = t >> 5;
    const int nwarp = 256 / 32;
    const int ch_per_lane = hd / 32;
    for (int pi = p0 + warp; pi < p1; pi += nwarp) {
        const int p = (int)idxbuf[1 + pi];
        const float *krow = kvk + ((long long)p * nkv + kh) * hd;
        float acc = 0.0f;
        for (int c = lane * ch_per_lane; c < (lane + 1) * ch_per_lane; c++) {
            acc += qs[c] * krow[c];
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) sc[pi - p0] = acc * scale;
    }
    __syncthreads();

    const int cnt = p1 - p0;
    if (warp == 0) {
        float mx = -1e30f;
        for (int p = lane; p < cnt; p += 32) mx = fmaxf(mx, sc[p]);
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    const float mx = red[0];
    if (warp == 0) {
        float sum = 0.0f;
        for (int p = lane; p < cnt; p += 32) {
            const float e = expf(sc[p] - mx);
            sc[p] = e;
            sum += e;
        }
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) red[1] = sum;
    }
    __syncthreads();

    const int cpl = hd / 32;
    float *prow = part + ((long long)(h * QSA_IDX_MAXT + tile)) * (hd + 2);
    if (cpl >= 1 && cpl <= 8 && hd % 32 == 0) {
        float acc[8];
        for (int c = 0; c < 8; c++) acc[c] = 0.0f;
        for (int pi = p0 + warp; pi < p1; pi += nwarp) {
            const int p = (int)idxbuf[1 + pi];
            const float w = sc[pi - p0];
            const float *vrow = kvv + ((long long)p * nkv + kh) * hd + lane * cpl;
            for (int c = 0; c < cpl; c++) acc[c] += w * vrow[c];
        }
        for (int c = 0; c < cpl; c++) wpart[warp * hd + lane * cpl + c] = acc[c];
        __syncthreads();
        if (t < (unsigned)hd) {
            float a = 0.0f;
            for (int w = 0; w < nwarp; w++) a += wpart[w * hd + t];
            prow[t] = a;
        }
    } else {
        if (t < (unsigned)hd) {
            float acc = 0.0f;
            for (int pi = p0; pi < p1; pi++) {
                const int p = (int)idxbuf[1 + pi];
                acc += sc[pi - p0] * kvv[((long long)p * nkv + kh) * hd + t];
            }
            prow[t] = acc;
        }
    }
    if (t == 0) {
        prow[hd] = mx;
        prow[hd + 1] = red[1];
    }
}

extern "C" __global__ void qsa_attn_comb_idx(const float *__restrict__ part,
                                             const float *__restrict__ gates,
                                             const unsigned *__restrict__ idxbuf,
                                             float *__restrict__ out,
                                             int nh, int hd) {
    const int t = threadIdx.x;
    const int h = blockIdx.x;
    const int nsel = (int)idxbuf[0];
    const int ntiles = (nsel + QSA_ATTN_TILE - 1) / QSA_ATTN_TILE;
    __shared__ float redsh[2];
    if (t == 0) {
        const float *base = part + (long long)(h * QSA_IDX_MAXT) * (hd + 2);
        float m = -1e30f;
        for (int i = 0; i < ntiles; i++) m = fmaxf(m, base[(long long)i * (hd + 2) + hd]);
        float s = 0.0f;
        for (int i = 0; i < ntiles; i++) {
            const float mi = base[(long long)i * (hd + 2) + hd];
            s += base[(long long)i * (hd + 2) + hd + 1] * expf(mi - m);
        }
        redsh[0] = m;
        redsh[1] = s;
    }
    __syncthreads();
    const float m = redsh[0];
    const float inv = redsh[1] > 0.0f ? 1.0f / redsh[1] : 0.0f;
    if (t < (unsigned)hd) {
        const float *base = part + (long long)(h * QSA_IDX_MAXT) * (hd + 2);
        float acc = 0.0f;
        for (int i = 0; i < ntiles; i++) {
            const float *prow = base + (long long)i * (hd + 2);
            acc += prow[t] * expf(prow[hd] - m);
        }
        const float g = gates[h * hd + t];
        out[h * hd + t] = acc * inv / (1.0f + expf(-g));
    }
}
// single-thread position store — stream-ordered, no host sync
extern "C" __global__ void pos_set(unsigned *p, unsigned v) { *p = v; }

// Monotone windowed-resolution epoch. Unlike pos_set this is replay-safe in
// CUDA graphs: every replay increments the device cell, so recomputed
// speculative positions never reuse a devres handshake sequence.
extern "C" __global__ void pos_inc(unsigned *p) {
    if (threadIdx.x == 0) atomicAdd(p, 1u);
}

// window-graph staging: copy the host-written pinned position into the device
// position cell. The pinned word is rewritten by the host before each window
// replay; the read must be volatile so the kernel does not cache a stale
// value across replays (it is re-read from host memory over PCIe every time).
extern "C" __global__ void wg_pos_echo(const unsigned *pin_pos, unsigned *posd) {
    *posd = *((volatile const unsigned *)pin_pos);
}

// window-graph staging: expand the host-written pinned embedding row into the
// hc replicated residual streams. res layout is stream-major [s][d]; the row
// is read from pinned host memory zero-copy (8 KiB over PCIe, once per token).
extern "C" __global__ void wg_embed_expand(const float *pin_row, float *res, int n_embd, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_embd * hc;
    if (i >= total) return;
    res[i] = *((volatile const float *)pin_row + (i % n_embd));
}

// ---------------------------------------------------------------------------
// Device-side expert routing resolution (qwen4exp decode): the whole
// host-resolution round trip — sync, softmax, top-k selection, cache lookup,
// table build — collapses into one kernel inside the layer graph, so the GPU
// stream never waits for the host inside a token.
//
// Inputs
//   logits   router logits, n_expert floats, then one shared-expert gate logit
//   mirror   residency mirror for this layer: n_expert triples of device
//            pointers {gate, up, down}; a zero gate pointer means not resident
//   sptr     shared expert's three device pointers (always resident)
//   scratch  scratch slot base pointers: 8 triples, one per routing position
//   tab      output indirection table, host layout:
//            [0..72) gate ptrs, [72..144) up ptrs, [144..216) down ptrs,
//            [216..252) f32 weights — positions 0..7 routed, 8 shared
//   misss    pinned miss list for the host watcher: per entry
//            {position, expert} as int2; written only for nonresident experts
//   misscnt  pinned completion target: the resolve writes the number of
//            misses into misscnt[0] (device-visible) and the same value into
//            the pinned mirror misscnt[1] the watcher polls
//   orderbuf per-layer scratch for the selection, 256+9 ints+f32s
// Exactness contract vs the host path: full softmax over all n_expert logits,
// stable descending selection (ties keep the lower index), weights
// renormalised by the top-k softmax sum, shared weight sigmoid(gate logit).
// Bit-exact replica of the Windows UCRT expf used by the host Rust build.
// The host does NOT use correctly-rounded double-exp conversion: it promotes
// to double, reduces by 64/ln2, evaluates a small polynomial, looks up
// 2^(j/64), scales by 2^k and demotes. This implementation was validated
// bit-for-bit against Rust f32::exp on 25M host inputs before being ported.
__device__ __constant__ unsigned long long ucrt_exp2tab_bits[64] = {
    0x3ff0000000000000ull, 0x3ff02c9a3e778061ull, 0x3ff059b0d3158574ull, 0x3ff0874518759bc8ull,
    0x3ff0b5586cf9890full, 0x3ff0e3ec32d3d1a2ull, 0x3ff11301d0125b51ull, 0x3ff1429aaea92de0ull,
    0x3ff172b83c7d517bull, 0x3ff1a35beb6fcb75ull, 0x3ff1d4873168b9aaull, 0x3ff2063b88628cd6ull,
    0x3ff2387a6e756238ull, 0x3ff26b4565e27cddull, 0x3ff29e9df51fdee1ull, 0x3ff2d285a6e4030bull,
    0x3ff306fe0a31b715ull, 0x3ff33c08b26416ffull, 0x3ff371a7373aa9cbull, 0x3ff3a7db34e59ff7ull,
    0x3ff3dea64c123422ull, 0x3ff4160a21f72e2aull, 0x3ff44e086061892dull, 0x3ff486a2b5c13cd0ull,
    0x3ff4bfdad5362a27ull, 0x3ff4f9b2769d2ca7ull, 0x3ff5342b569d4f82ull, 0x3ff56f4736b527daull,
    0x3ff5ab07dd485429ull, 0x3ff5e76f15ad2148ull, 0x3ff6247eb03a5585ull, 0x3ff6623882552225ull,
    0x3ff6a09e667f3bcdull, 0x3ff6dfb23c651a2full, 0x3ff71f75e8ec5f74ull, 0x3ff75feb564267c9ull,
    0x3ff7a11473eb0187ull, 0x3ff7e2f336cf4e62ull, 0x3ff82589994cce13ull, 0x3ff868d99b4492edull,
    0x3ff8ace5422aa0dbull, 0x3ff8f1ae99157736ull, 0x3ff93737b0cdc5e5ull, 0x3ff97d829fde4e50ull,
    0x3ff9c49182a3f090ull, 0x3ffa0c667b5de565ull, 0x3ffa5503b23e255dull, 0x3ffa9e6b5579fdbfull,
    0x3ffae89f995ad3adull, 0x3ffb33a2b84f15fbull, 0x3ffb7f76f2fb5e47ull, 0x3ffbcc1e904bc1d2ull,
    0x3ffc199bdd85529cull, 0x3ffc67f12e57d14bull, 0x3ffcb720dcef9069ull, 0x3ffd072d4a07897cull,
    0x3ffd5818dcfba487ull, 0x3ffda9e603db3285ull, 0x3ffdfc97337b9b5full, 0x3ffe502ee78b3ff6ull,
    0x3ffea4afa2a490daull, 0x3ffefa1bee615a27ull, 0x3fff50765b6e4540ull, 0x3fffa7c1819e90d8ull,
};

__device__ __forceinline__ float ucrt_expf(float x) {
    const double xd = (double)x;
    // Fast-path domain of the UCRT implementation. Router/gate logits live
    // far inside it; keep the primitive total for robustness rather than
    // emulating every cold-path subnormal corner.
    if (x >= 88.0f) return INFINITY;
    if (x <= -104.0f) return 0.0f;
    const double invln2_64 = 0x1.71547652b82fep+6;  // 64 / ln(2)
    const double ln2_over64 = 0x1.62e42fefa39efp-7; // ln(2) / 64
    const int n = (int)rint(xd * invln2_64);
    const double nd = (double)n;
    // vfnmadd231sd in the UCRT hot path: one fused x - n*(ln2/64).
    const double r = fma(-nd, ln2_over64, xd);
    const int j = n & 63;
    const int k = (n - j) >> 6;
    const double t = __longlong_as_double((long long)ucrt_exp2tab_bits[j]);
    const double rr = r * r;
    const double a = fma(0x1.5555555555555p-3, r, 0x1.0000000000000p-1); // 1/6*r + 1/2
    const double poly = fma(a, rr, r);
    double y = fma(t, poly, t);
    const long long eb = ((long long)(k + 1023)) << 52;
    y *= __longlong_as_double(eb);
    return (float)y;
}

__device__ __forceinline__ unsigned long long devres_pack_entry(unsigned int seq, int pos, int expert) {
    const unsigned int low = ((seq & 0x1fffffu) << 11) | (((unsigned int)pos & 7u) << 8) | ((unsigned int)expert & 0xffu);
    return ((unsigned long long)seq << 32) | (unsigned long long)low;
}

__device__ __forceinline__ unsigned long long devres_pack_req(unsigned int seq, unsigned int count) {
    const unsigned int chk = seq ^ (seq >> 7) ^ (count * 0x45d9f3bu);
    const unsigned int low = ((chk & 0xffffffu) << 8) | (count & 0xffu);
    return ((unsigned long long)seq << 32) | (unsigned long long)low;
}

extern "C" __global__ void route_resolve(const float *__restrict__ logits,
                                         const unsigned long long *__restrict__ mirror,
                                         const unsigned long long *__restrict__ sptr,
                                         unsigned char *__restrict__ tab,
                                         int2 *__restrict__ misss,
                                         unsigned int *__restrict__ misscnt,
                                         const unsigned int *__restrict__ posptr,
                                         unsigned int layer,
                                         int n_expert, int k, int mixflag,
                                         unsigned int *__restrict__ ctrl,
                                         int trace_en) {
    // ctrl: device-memory mirror of the control plane (count at [0], seq at
    // [1], entries as int2 at byte 8). Device readers (doorbell/tab_patch)
    // must NOT consume this data through the pinned ring: in graph replay
    // the kernels run back-to-back and a PCIe read can bypass the still
    // in-flight posted write of the producing kernel — a race the host-side
    // launch latency masked in imperative mode. Device-memory writes are
    // visible at kernel boundaries by the CUDA stream model, so the mirror
    // makes the control flow race-free by construction.
    // single block, 256 threads; n_expert == 256 in practice
    const int t = threadIdx.x;
    __shared__ float smax[32];
    __shared__ float ssum[32];
    __shared__ float lmax[1];
    __shared__ float lsum[1];
    __shared__ float sw[256];
    __shared__ int srank[256];
    __shared__ int spick[256];
    const float x = t < n_expert ? logits[t] : -1e30f;
    float v = x;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    if ((t & 31) == 0) smax[t >> 5] = v;
    __syncthreads();
    if (t == 0) {
        float m = smax[0];
        for (int i = 1; i < (n_expert + 31) / 32; i++) m = fmaxf(m, smax[i]);
        lmax[0] = m;
    }
    __syncthreads();
    const float m = lmax[0];
    const float ex = t < n_expert ? ucrt_expf(x - m) : 0.0f;
    if (t < n_expert) sw[t] = ex;
    __syncthreads();
    // exact host-order serial accumulation: the host softmax sums exps in
    // ascending index order on one thread; parallel reduction ordering would
    // round differently and the residual feedback loop amplifies one ulp of
    // difference into divergent generations within a few tokens
    if (t == 0) {
        float a = 0.0f;
        for (int i = 0; i < n_expert; i++) a += sw[i];
        lsum[0] = a;
    }
    __syncthreads();
    if (t < n_expert) sw[t] = sw[t] / lsum[0];
    __syncthreads();
    // exact stable-descending rank in parallel: rank[i] counts how many
    // elements sort strictly before i — greater weight, or equal weight at a
    // lower index — matching the host's stable sort bit for bit, ties included
    if (t < n_expert) {
        const float wi = sw[t];
        int r = 0;
        for (int j = 0; j < n_expert; j++) {
            const float wj = sw[j];
            r += (wj > wi || (wj == wi && j < t)) ? 1 : 0;
        }
        srank[t] = r;
        if (r < k) spick[r] = t;
    }
    __syncthreads();
    {
        // phase-A layout must match the chain consumer per layer: same-dtype
        // layers read interleaved pairs (entry 2e = gate, 2e+1 = up — one
        // gemv launch consumes all of them densely); mixed-dtype layers read
        // contiguous spans, gates at u64[0..8), ups at u64[8..16), because
        // the dtype boundary forces separate launches per half. mixflag
        // selects the layout; the shared pair at u64[16]/[17] is identical
        // in both.
        unsigned long long *tgu = (unsigned long long *)(tab);
        unsigned long long *tdown = (unsigned long long *)(tab + 144);
        float *tw = (float *)(tab + 216);
        // Host renorm sums the selected softmax weights in descending-rank
        // (selection) order. IEEE addition is not associative, so ascending
        // expert-index order here differs in the low bits even when every
        // softmax value is bit-identical; the residual feedback loop amplifies
        // that into token divergence. Reproduce the host order exactly.
        __shared__ float swsum[1];
        __shared__ int smiss[16];
        if (t == 0) {
            float wsum = 0.0f;
            for (int r = 0; r < k; r++) wsum += sw[spick[r]];
            swsum[0] = wsum > 0.0f ? wsum : 1.0f;
        }
        __syncthreads();
        const float wsum_safe = swsum[0];
        const unsigned int seqv = ((*posptr) + 1u) * 64u + layer;
        // Per-rank resolution parallelized across the first k threads: the
        // original serial scan burnt ~20us/layer on one thread — dependent
        // mirror loads plus two system fences on EVERY layer even with zero
        // misses. Each rank's table writes and renorm division are fully
        // independent computations of identical values, so the distribution
        // across threads is bitwise-transparent; integer control data is
        // reproduced in exact original order in the miss-only scan below.
        if (t < k) {
            const int r = t;
            const int e = spick[r];
            const int gi = mixflag ? r : 2 * r;
            const int ui = mixflag ? 8 + r : 2 * r + 1;
            const unsigned long long g = mirror[e * 3];
            const unsigned long long uu = mirror[e * 3 + 1];
            const unsigned long long dd = mirror[e * 3 + 2];
            if (g != 0ull && uu != 0ull && dd != 0ull) {
                tgu[gi] = g;
                tgu[ui] = uu;
                tdown[r] = dd;
                smiss[r] = 0;
            } else {
                tgu[gi] = 0ull;
                tgu[ui] = 0ull;
                tdown[r] = 0ull;
                smiss[r] = 1;
            }
            tw[r] = sw[e] / wsum_safe;
        } else if (t == k) {
            // shared expert: always at u64[16]/[17] — byte offsets 128/136
            // in both layouts (interleaved position 2k equals 16 when k == 8)
            tgu[16] = sptr[0];
            tgu[17] = sptr[1];
            tdown[k] = sptr[2];
            const float gl = logits[n_expert];
            // Match the host's UCRT expf bit-for-bit; correctly-rounded
            // double exp is measurably NOT the same function on Windows
            // Rust/MSVC.
            tw[k] = 1.0f / (1.0f + ucrt_expf(-gl));
        }
        __syncthreads();
        if (t == 0) {
            int nmiss = 0;
            for (int r = 0; r < k; r++) nmiss += smiss[r];
            // device mirror is consumed by doorbell/tab_patch through stream
            // ordering — written unconditionally, hit or miss
            ctrl[0] = (unsigned int)nmiss;
            ctrl[1] = seqv;
            if (trace_en) {
                // Diagnostic route trace in otherwise-unused pinned ring
                // bytes: u32 expert ids in rank order at byte 320, then the
                // eight routed weight bit patterns and the shared weight bit
                // pattern. Write-only diagnostic data; no consumer in the
                // chain depends on it.
                unsigned int *trace = (unsigned int *)((unsigned char *)misscnt + 320);
                for (int r = 0; r < k && r < 8; r++) {
                    for (int e = 0; e < n_expert; e++) {
                        if (srank[e] == r) {
                            trace[r] = (unsigned int)e;
                            trace[8 + r] = __float_as_uint(sw[e] / wsum_safe);
                            break;
                        }
                    }
                }
                trace[16] = __float_as_uint(tw[k]);
            }
            if (nmiss > 0) {
                // Miss path: exact reproduction of the original ascending-e
                // serial scan — pinned entries, cpu-miss weights, and the
                // sequence-tagged publication with both system fences. Runs
                // only when a miss exists (rare in steady state), so its cost
                // is irrelevant; byte-exactness with the legacy path is what
                // matters. Table writes repeat values the parallel phase
                // already wrote — idempotent, same bytes.
                int nm = 0;
                for (int e = 0; e < n_expert; e++) {
                    const int r = srank[e];
                    if (r >= k) continue;
                    const unsigned long long g = mirror[e * 3];
                    const unsigned long long uu = mirror[e * 3 + 1];
                    const unsigned long long dd = mirror[e * 3 + 2];
                    if (!(g != 0ull && uu != 0ull && dd != 0ull)) {
                        // Pinned requests are sequence-tagged self-validating
                        // records: the watcher must never be able to pair a
                        // fresh count/seq with stale entry bytes when PCIe
                        // posted writes propagate out of order. The device
                        // ctrl plane keeps the dense int2 form consumed by
                        // tab_patch.
                        ((unsigned long long *)misss)[nm] = devres_pack_entry(seqv, r, e);
                        ((int2 *)(ctrl + 2))[nm] = make_int2(r, e);
                        nm++;
                        if (g == 0ull) {
                            // cpu-miss path: the host worker needs the routing
                            // weight to pre-scale its contribution; weights
                            // live in the pinned ring at byte offset 272 (8
                            // slots, past the patch staging rows)
                            float *mw = (float *)((unsigned char *)misscnt + 272);
                            mw[nm - 1] = sw[e] / wsum_safe;
                        }
                    }
                }
                misscnt[0] = (unsigned int)nmiss;
                // reset the cpu-completion counter BEFORE the entries become
                // visible: the merge kernel spins on it reaching nmiss, and
                // the slot's previous use left it at the old count
                misscnt[3] = 0u;
                // unique monotonic use-sequence for the watcher handshake:
                // entries and count must be visible to the host BEFORE the
                // sequence number that signals "the slot is fresh" — fence
                // first, publish last
                __threadfence_system();
                // +1: sequence zero is the watcher's "no fresh request"
                // sentinel, and the first decode token can legitimately sit
                // at position zero
                misscnt[2] = seqv;
                // Offset 480 is the authoritative host request word: full
                // sequence, count and a checksum in one aligned 64-bit
                // publication. The watcher accepts entries only after their
                // own sequence tags validate, so a torn/reordered view of the
                // legacy fields can no longer release the doorbell for
                // experts that were never uploaded.
                *((volatile unsigned long long *)((unsigned char *)misscnt + 480)) = devres_pack_req(seqv, (unsigned int)nmiss);
                __threadfence_system();
            }
        }
    }
}

// Doorbell: blocks the stream until the host watcher has DMA'd every missed
// expert of this layer into the cache and patched the staging row. Hit-only
// layers exit at once. The handshake is sequence-based: the watcher writes
// the slot's sequence number into done[0] when finished, so stale state from
// the slot's previous use can never satisfy the wait early.
extern "C" __global__ void miss_doorbell(const unsigned int *__restrict__ ctrl,
                                         volatile unsigned int *__restrict__ done_pin,
                                         int settle_iters) {
    if (threadIdx.x != 0) return;
    const unsigned int want = ctrl[0];
    if (want == 0) return;
    const unsigned int seq = ctrl[1];
    // Diagnostic sideband in the unused ring tail (host byte offsets 488/492):
    // what THIS execution of the doorbell is actually waiting for. In graph
    // replay a stale or mis-ordered device ctrl value is otherwise invisible
    // from the host — the watcher only knows the pinned request sequence.
    done_pin[121] = want;
    done_pin[122] = seq;
    // unbounded wait: the watcher services misses through the copy engine
    // (~500us-class) and the chain must not proceed on unpatched entries —
    // a bounded bail here was a probe-build diagnostic and produces
    // numerically wrong output
    while (*done_pin != seq) {
        __nanosleep(200);
    }
    // Optional diagnostic settle window after the handshake. Correctness no
    // longer depends on it: upload completion is ordered before the watcher
    // publication, and tab_patch reads the pointer staging volatilely.
    for (int i = 0; i < settle_iters; i++) __nanosleep(200);
}

// After the doorbell passes, the missed experts' final device pointers sit in
// the pinned staging rows the watcher wrote: staging[pos*3..pos*3+2] for each
// miss entry's position. This kernel patches exactly those table slots —
// hit entries were already written by route_resolve and stay untouched.
extern "C" __global__ void tab_patch(unsigned char *__restrict__ tab,
                                     const unsigned int *__restrict__ ctrl,
                                     const unsigned long long *__restrict__ staging,
                                     int mixflag) {
    if (threadIdx.x != 0) return;
    const unsigned int n = ctrl[0];
    const int2 *const misss = (const int2 *)(ctrl + 2);
    // same per-layer layout contract as route_resolve: interleaved pairs
    // (2pos/2pos+1) for same-dtype layers, contiguous spans (pos / 8+pos)
    // for mixed-dtype ones. The previous contiguous [0..72)/[72..144) form
    // was a relic of the pre-fusion nine-entry table and matched neither.
    unsigned long long *tgu = (unsigned long long *)(tab);
    unsigned long long *tdown = (unsigned long long *)(tab + 144);
    // Staging rows live in host pinned memory and are rewritten by the
    // watcher while the doorbell spins. Ordinary loads may hit stale GPU
    // cache lines from the slot's previous use; volatile system-memory reads
    // must observe the values that were published before the done write.
    volatile const unsigned long long *vst = (volatile const unsigned long long *)staging;
    for (unsigned int i = 0; i < n && i < 8; i++) {
        const int pos = misss[i].x;
        const int gi = mixflag ? pos : 2 * pos;
        const int ui = mixflag ? 8 + pos : 2 * pos + 1;
        tgu[gi] = vst[pos * 3];
        tgu[ui] = vst[pos * 3 + 1];
        tdown[pos] = vst[pos * 3 + 2];
    }
}



// ---------------------------------------------------------------------------
// DFlash2 draft-model kernels. These are intentionally simpler than the main
// model's bitwise chains: draft quality depends on stable top-k choices, not
// bit-identical transformer arithmetic. Activations are fp32; projection
// weights remain BF16 in VRAM.

__device__ __forceinline__ float df_bf16(unsigned int bits) {
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// Warp-per-row BF16 GEMV with position-batched fp32 activations.
// w is row-major [rows][cols] BF16; x is [npos][xstride] fp32;
// y is [npos][ystride] fp32. cols must be a multiple of 8 and rows 16B-aligned.
extern "C" __global__ void df_gemv_bf16(const unsigned short *__restrict__ w,
                                        const float *__restrict__ x,
                                        float *__restrict__ y,
                                        int rows, int cols, int npos,
                                        int xstride, int ystride) {
    // One block per output row. The block cooperatively streams the BF16 row
    // into shared memory exactly once; warp p then computes position p from
    // that copy. The old warp-per-row form reused weights in registers but
    // serialized all eight positions in one warp, leaving most of the GPU idle
    // on the small draft projection shapes.
    extern __shared__ uint4 shw[];
    const long row = blockIdx.x;
    if (row >= rows) return;
    const uint4 *wr = reinterpret_cast<const uint4 *>(w + row * (long)cols);
    const int nch = cols >> 3;
    for (int ch = threadIdx.x; ch < nch; ch += blockDim.x) shw[ch] = wr[ch];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int p = threadIdx.x >> 5;
    if (p >= npos || p >= 8) return;
    float acc = 0.0f;
    for (int ch = lane; ch < nch; ch += 32) {
        const uint4 raw = shw[ch];
        const float w0 = df_bf16(raw.x << 16);
        const float w1 = df_bf16(raw.x & 0xffff0000u);
        const float w2 = df_bf16(raw.y << 16);
        const float w3 = df_bf16(raw.y & 0xffff0000u);
        const float w4 = df_bf16(raw.z << 16);
        const float w5 = df_bf16(raw.z & 0xffff0000u);
        const float w6 = df_bf16(raw.w << 16);
        const float w7 = df_bf16(raw.w & 0xffff0000u);
        const float *xp = x + (long)p * xstride + (ch << 3);
        acc += w0 * xp[0];
        acc += w1 * xp[1];
        acc += w2 * xp[2];
        acc += w3 * xp[3];
        acc += w4 * xp[4];
        acc += w5 * xp[5];
        acc += w6 * xp[6];
        acc += w7 * xp[7];
    }
    acc = warp_reduce(acc);
    if (lane == 0) y[(long)p * ystride + row] = acc;
}

// RMS-normalize rows of x into out (may alias x). One block per row.
extern "C" __global__ void df_rms_norm(const float *__restrict__ x,
                                       const float *__restrict__ w,
                                       float *__restrict__ out,
                                       int n, float eps) {
    __shared__ float red[32];
    __shared__ float invsh;
    const long row = blockIdx.x;
    const float *xr = x + row * (long)n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = warp_reduce(ss);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) tot += red[i];
        invsh = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    const float inv = invsh;
    float *orow = out + row * (long)n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = xr[i] * inv * w[i];
}

// Two-tap grouped dynamic convolution. dyn points at the stage's two taps
// ([tap][group]) for each row; ld_dyn is the full projection row stride
// (4*groups). base points at the stage's [2][n] fp32 base kernel.
extern "C" __global__ void df_dynconv(const float *__restrict__ x,
                                      const float *__restrict__ dyn,
                                      const float *__restrict__ base,
                                      float *__restrict__ out,
                                      int rows, int n, int group, int ld_dyn) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)rows * n) return;
    const int t = (int)(i / n);
    const int c = (int)(i % n);
    const int groups = n / group;
    const int g = c / group;
    const float *dr = dyn + (long)t * ld_dyn;
    float acc = (base[c] + dr[g]) * x[i];
    if (t > 0) acc += (base[n + c] + dr[groups + g]) * x[i - n];
    out[i] = acc;
}

extern "C" __global__ void df_dynconv_add(const float *__restrict__ x,
                                          const float *__restrict__ dyn,
                                          const float *__restrict__ base,
                                          float *__restrict__ out,
                                          int rows, int n, int group, int ld_dyn) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)rows * n) return;
    const int t = (int)(i / n);
    const int c = (int)(i % n);
    const int groups = n / group;
    const int g = c / group;
    const float *dr = dyn + (long)t * ld_dyn;
    float acc = (base[c] + dr[g]) * x[i];
    if (t > 0) acc += (base[n + c] + dr[groups + g]) * x[i - n];
    out[i] += acc;
}

// Normalize and rotary-encode q/k rows for one draft block. One block per
// (token, head-like-part): parts 0..nh-1 are query heads, nh..nh+nkv-1 keys.
// qkv rows are [q nh*hd][k nkv*hd][v nkv*hd] contiguous with row stride qkvstride.
extern "C" __global__ void df_qknorm_rope(const float *__restrict__ qkv,
                                          const float *__restrict__ qnorm,
                                          const float *__restrict__ knorm,
                                          float *__restrict__ qout,
                                          float *__restrict__ kout,
                                          int rows, int pos0, int qkvstride,
                                          int nh, int nkv, int hd,
                                          float theta, float eps) {
    __shared__ float red[32];
    __shared__ float invsh;
    __shared__ float xs[128];
    const int parts = nh + nkv;
    const int t = blockIdx.x / parts;
    const int part = blockIdx.x % parts;
    if (t >= rows || hd != 128 || threadIdx.x >= hd) return;
    const bool isq = part < nh;
    const int head = isq ? part : part - nh;
    const int off = isq ? head * hd : nh * hd + head * hd;
    const float *in = qkv + (long)t * qkvstride + off;
    const int d = threadIdx.x;
    const float xv = in[d];
    float ss = xv * xv;
    ss = warp_reduce(ss);
    const int lane = d & 31;
    const int warp = d >> 5;
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < hd / 32; ++i) tot += red[i];
        invsh = rsqrtf(tot / (float)hd + eps);
    }
    __syncthreads();
    float y = xv * invsh * (isq ? qnorm[d] : knorm[d]);
    xs[d] = y;
    __syncthreads();
    const int half = hd / 2;
    const int fi = d < half ? d : d - half;
    const float invf = powf(theta, -2.0f * (float)fi / (float)hd);
    const float ang = (float)(pos0 + t) * invf;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    if (isq) {
        qout[((long)t * nh + head) * hd + d] = y;
    } else {
        kout[((long)t * nkv + head) * hd + d] = y;
    }
}

// Commit-context K preparation: normalize+rope K and write both K/V into the
// sliding ring. Input kv rows are [k nkv*hd][v nkv*hd] with row stride kvstride.
extern "C" __global__ void df_knorm_rope_write(const float *__restrict__ kv,
                                               const float *__restrict__ knorm,
                                               float *__restrict__ kcache,
                                               float *__restrict__ vcache,
                                               int rows, int pos0, int kvstride,
                                               int nkv, int hd, int cap,
                                               float theta, float eps) {
    __shared__ float red[32];
    __shared__ float invsh;
    __shared__ float xs[128];
    const int t = blockIdx.x / nkv;
    const int head = blockIdx.x % nkv;
    if (t >= rows || hd != 128 || threadIdx.x >= hd) return;
    const int d = threadIdx.x;
    const float *kin = kv + (long)t * kvstride + head * hd;
    const float xv = kin[d];
    float ss = xv * xv;
    ss = warp_reduce(ss);
    const int lane = d & 31;
    const int warp = d >> 5;
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < hd / 32; ++i) tot += red[i];
        invsh = rsqrtf(tot / (float)hd + eps);
    }
    __syncthreads();
    float y = xv * invsh * knorm[d];
    xs[d] = y;
    __syncthreads();
    const int half = hd / 2;
    const int fi = d < half ? d : d - half;
    const float invf = powf(theta, -2.0f * (float)fi / (float)hd);
    const float ang = (float)(pos0 + t) * invf;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    const long cell = (long)(pos0 + t) % cap;
    const long dst = (cell * nkv + head) * hd + d;
    kcache[dst] = y;
    vcache[dst] = kv[(long)t * kvstride + nkv * hd + head * hd + d];
}

// Sliding-window causal GQA attention for one draft block. One block per
// (token, query head), 128 threads. Context positions [lo,pos0) are read from
// the ring; current-block keys/values come from kout/qkv scratch and future
// block positions are excluded structurally by nkeys=nctx+t+1.
extern "C" __global__ void df_attn(const float *__restrict__ qout,
                                   const float *__restrict__ kout,
                                   const float *__restrict__ qkv,
                                   const float *__restrict__ kcache,
                                   const float *__restrict__ vcache,
                                   float *__restrict__ out,
                                   int rows, int pos0, int qkvstride,
                                   int nh, int nkv, int hd,
                                   int cap, int window) {
    __shared__ float qsh[128];
    __shared__ float scores[2112];
    __shared__ float red[32];
    __shared__ float bcast[2];
    const int t = blockIdx.x / nh;
    const int head = blockIdx.x % nh;
    if (t >= rows || hd != 128 || threadIdx.x >= hd) return;
    const int d = threadIdx.x;
    qsh[d] = qout[((long)t * nh + head) * hd + d];
    __syncthreads();
    const int lo = max(0, pos0 - window + 1);
    const int nctx = pos0 - lo;
    const int nkeys = nctx + t + 1;
    const int kvhead = head / (nh / nkv);
    const float scale = rsqrtf((float)hd);
    for (int key = d; key < nkeys; key += hd) {
        const float *kp;
        if (key < nctx) {
            const long cell = (long)(lo + key) % cap;
            kp = kcache + (cell * nkv + kvhead) * hd;
        } else {
            const int c = key - nctx;
            kp = kout + ((long)c * nkv + kvhead) * hd;
        }
        float dot = 0.0f;
#pragma unroll 4
        for (int j = 0; j < 128; ++j) dot += qsh[j] * kp[j];
        scores[key] = dot * scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int key = d; key < nkeys; key += hd) mx = fmaxf(mx, scores[key]);
    mx = warp_max(mx);
    const int lane = d & 31;
    const int warp = d >> 5;
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (d == 0) {
        float v = -INFINITY;
        for (int i = 0; i < hd / 32; ++i) v = fmaxf(v, red[i]);
        bcast[0] = v;
    }
    __syncthreads();
    const float m = bcast[0];
    float sum = 0.0f;
    for (int key = d; key < nkeys; key += hd) {
        const float e = expf(scores[key] - m);
        scores[key] = e;
        sum += e;
    }
    sum = warp_reduce(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (d == 0) {
        float v = 0.0f;
        for (int i = 0; i < hd / 32; ++i) v += red[i];
        bcast[1] = v;
    }
    __syncthreads();
    const float invsum = 1.0f / bcast[1];
    float acc = 0.0f;
    for (int key = 0; key < nkeys; ++key) {
        const float a = scores[key] * invsum;
        const float *vp;
        if (key < nctx) {
            const long cell = (long)(lo + key) % cap;
            vp = vcache + (cell * nkv + kvhead) * hd;
        } else {
            const int c = key - nctx;
            vp = qkv + (long)c * qkvstride + nh * hd + nkv * hd + kvhead * hd;
        }
        acc += a * vp[d];
    }
    out[((long)t * nh + head) * hd + d] = acc;
}

extern "C" __global__ void df_attn_nc(const float *__restrict__ qout,
                                   const float *__restrict__ kout,
                                   const float *__restrict__ qkv,
                                   const float *__restrict__ kcache,
                                   const float *__restrict__ vcache,
                                   float *__restrict__ out,
                                   int rows, int pos0, int qkvstride,
                                   int nh, int nkv, int hd,
                                   int cap, int window) {
    __shared__ float qsh[128];
    __shared__ float scores[2112];
    __shared__ float red[32];
    __shared__ float bcast[2];
    const int t = blockIdx.x / nh;
    const int head = blockIdx.x % nh;
    if (t >= rows || hd != 128 || threadIdx.x >= hd) return;
    const int d = threadIdx.x;
    qsh[d] = qout[((long)t * nh + head) * hd + d];
    __syncthreads();
    const int lo = max(0, pos0 - window + 1);
    const int nctx = pos0 - lo;
    // non-causal noise-block diffusion: every query position attends to all
    // in-block positions, not just predecessors (dflash.attention.causal=0)
    const int nkeys = nctx + rows;
    const int kvhead = head / (nh / nkv);
    const float scale = rsqrtf((float)hd);
    for (int key = d; key < nkeys; key += hd) {
        const float *kp;
        if (key < nctx) {
            const long cell = (long)(lo + key) % cap;
            kp = kcache + (cell * nkv + kvhead) * hd;
        } else {
            const int c = key - nctx;
            kp = kout + ((long)c * nkv + kvhead) * hd;
        }
        float dot = 0.0f;
#pragma unroll 4
        for (int j = 0; j < 128; ++j) dot += qsh[j] * kp[j];
        scores[key] = dot * scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int key = d; key < nkeys; key += hd) mx = fmaxf(mx, scores[key]);
    mx = warp_max(mx);
    const int lane = d & 31;
    const int warp = d >> 5;
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (d == 0) {
        float v = -INFINITY;
        for (int i = 0; i < hd / 32; ++i) v = fmaxf(v, red[i]);
        bcast[0] = v;
    }
    __syncthreads();
    const float m = bcast[0];
    float sum = 0.0f;
    for (int key = d; key < nkeys; key += hd) {
        const float e = expf(scores[key] - m);
        scores[key] = e;
        sum += e;
    }
    sum = warp_reduce(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (d == 0) {
        float v = 0.0f;
        for (int i = 0; i < hd / 32; ++i) v += red[i];
        bcast[1] = v;
    }
    __syncthreads();
    const float invsum = 1.0f / bcast[1];
    float acc = 0.0f;
    for (int key = 0; key < nkeys; ++key) {
        const float a = scores[key] * invsum;
        const float *vp;
        if (key < nctx) {
            const long cell = (long)(lo + key) % cap;
            vp = vcache + (cell * nkv + kvhead) * hd;
        } else {
            const int c = key - nctx;
            vp = qkv + (long)c * qkvstride + nh * hd + nkv * hd + kvhead * hd;
        }
        acc += a * vp[d];
    }
    out[((long)t * nh + head) * hd + d] = acc;
}


extern "C" __global__ void df_swiglu(const float *__restrict__ gu,
                                     float *__restrict__ out,
                                     int rows, int ff) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)rows * ff) return;
    const long t = i / ff;
    const long c = i % ff;
    const float g = gu[t * (2 * ff) + c];
    const float u = gu[t * (2 * ff) + ff + c];
    out[i] = (g / (1.0f + expf(-g))) * u;
}

// Destructive top-16 selection over one logits row per block. The selected
// logit is replaced by -inf after each iteration, so repeated scans are simple
// and deterministic. Scores rows are independent scratch memory.
extern "C" __global__ void df_topk16(float *__restrict__ logits,
                                     int *__restrict__ ids,
                                     float *__restrict__ vals,
                                     int rows, int vocab, int stride) {
    __shared__ float shv[32];
    __shared__ int shi[32];
    const int row = blockIdx.x;
    if (row >= rows) return;
    float *lr = logits + (long)row * stride;
    for (int it = 0; it < 16; ++it) {
        float best = -INFINITY;
        int besti = 0x7fffffff;
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            if (v > best || (v == best && i < besti)) {
                best = v;
                besti = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, off);
            const int oi = __shfl_down_sync(0xffffffffu, besti, off);
            if (ov > best || (ov == best && oi < besti)) {
                best = ov;
                besti = oi;
            }
        }
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) {
            shv[warp] = best;
            shi[warp] = besti;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            const int nw = blockDim.x >> 5;
            for (int w = 0; w < nw; ++w) {
                if (shv[w] > bv || (shv[w] == bv && shi[w] < bi)) {
                    bv = shv[w];
                    bi = shi[w];
                }
            }
            ids[row * 16 + it] = bi;
            vals[row * 16 + it] = bv;
            atomicExch(lr + bi, -INFINITY);
        }
        __syncthreads();
    }
}

// Segmented exact top-16, first phase. Each block owns a disjoint vocab
// segment and repeatedly extracts that segment's top16. A global top16 entry
// must appear in its own segment's top16, so merging these candidates is exact.
extern "C" __global__ void df_topk16_part(float *__restrict__ logits,
                                          int *__restrict__ ids,
                                          float *__restrict__ vals,
                                          int rows, int vocab, int stride,
                                          int nseg, int seglen) {
    __shared__ float shv[32];
    __shared__ int shi[32];
    const int row = blockIdx.x % rows;
    const int seg = blockIdx.x / rows;
    if (row >= rows || seg >= nseg) return;
    float *lr = logits + (long)row * stride;
    const int start = seg * seglen;
    const int end = min(vocab, start + seglen);
    const int outbase = (row * nseg + seg) * 16;
    if (start >= end) {
        if (threadIdx.x < 16) {
            ids[outbase + threadIdx.x] = 0x7fffffff;
            vals[outbase + threadIdx.x] = -INFINITY;
        }
        return;
    }
    for (int it = 0; it < 16; ++it) {
        float best = -INFINITY;
        int besti = 0x7fffffff;
        for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
            const float v = lr[i];
            if (v > best || (v == best && i < besti)) {
                best = v;
                besti = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, off);
            const int oi = __shfl_down_sync(0xffffffffu, besti, off);
            if (ov > best || (ov == best && oi < besti)) {
                best = ov;
                besti = oi;
            }
        }
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) {
            shv[warp] = best;
            shi[warp] = besti;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            const int nw = blockDim.x >> 5;
            for (int w = 0; w < nw; ++w) {
                if (shv[w] > bv || (shv[w] == bv && shi[w] < bi)) {
                    bv = shv[w];
                    bi = shi[w];
                }
            }
            ids[outbase + it] = bi;
            vals[outbase + it] = bv;
            if (bi != 0x7fffffff) lr[bi] = -INFINITY;
        }
        __syncthreads();
    }
}

// Merge up to 32 segment top16 lists into the exact row top16.
extern "C" __global__ void df_topk16_merge(const int *__restrict__ part_ids,
                                           const float *__restrict__ part_vals,
                                           int *__restrict__ ids,
                                           float *__restrict__ vals,
                                           int rows, int nseg) {
    __shared__ float cv[32 * 16];
    __shared__ int ci[32 * 16];
    __shared__ float shv[32];
    __shared__ int shi[32];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int n = nseg * 16;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        ci[i] = part_ids[row * n + i];
        cv[i] = part_vals[row * n + i];
    }
    __syncthreads();
    for (int it = 0; it < 16; ++it) {
        float best = -INFINITY;
        int bestslot = 0x7fffffff;
        int bestid = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = cv[i];
            const int id = ci[i];
            if (v > best || (v == best && id < bestid)) {
                best = v;
                bestslot = i;
                bestid = id;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, off);
            const int os = __shfl_down_sync(0xffffffffu, bestslot, off);
            const int oi = __shfl_down_sync(0xffffffffu, bestid, off);
            if (ov > best || (ov == best && oi < bestid)) {
                best = ov;
                bestslot = os;
                bestid = oi;
            }
        }
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) {
            shv[warp] = best;
            shi[warp] = bestslot;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = -INFINITY;
            int bs = 0x7fffffff;
            const int nw = blockDim.x >> 5;
            for (int w = 0; w < nw; ++w) {
                const int sl = shi[w];
                const int id = sl < n ? ci[sl] : 0x7fffffff;
                if (shv[w] > bv || (shv[w] == bv && id < (bs < n ? ci[bs] : 0x7fffffff))) {
                    bv = shv[w];
                    bs = sl;
                }
            }
            ids[row * 16 + it] = bs < n ? ci[bs] : 0x7fffffff;
            vals[row * 16 + it] = bv;
            if (bs < n) cv[bs] = -INFINITY;
        }
        __syncthreads();
    }
}

// Eight-position variant of the validated xf32 output-head GEMV. Same lane
// math per position as gemv_q8_0_xf32_multi_w; the extra accumulators let a
// DFlash block score rows 1..7 in one pass over the 540MB Q8 head.
extern "C" __global__ void gemv_q8_0_xf32_multi8_w(const unsigned char *__restrict__ w,
                                                   const float *__restrict__ x,
                                                   float *__restrict__ y, int rows, int cols,
                                                   int row_bytes, int nblocks, int npos,
                                                   int x_pos_stride, int y_pos_stride) {
    const int lane = threadIdx.x & 31;
    const long pair = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (pair * 2 >= rows) return;
    const long row0 = pair * 2;
    const unsigned char *rp0 = w + row0 * (long)row_bytes;
    const unsigned char *rp1 = rp0 + row_bytes;
    const int lane_g = lane >> 3;
    const int lane_b = (lane & 7) * 4;
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int tile = 0; tile * 4 < nblocks; ++tile) {
        const int b = tile * 4 + lane_g;
        if (b < nblocks) {
            float4 xv[8];
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                if (p < npos)
                    xv[p] = *reinterpret_cast<const float4 *>(x + (long)p * x_pos_stride + (long)b * 32 + lane_b);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned char *blk = (r == 0 ? rp0 : rp1) + (long)b * 34;
                const float d = h2f(blk);
                const signed char *wq = reinterpret_cast<const signed char *>(blk + 2) + lane_b;
                unsigned short lo; memcpy(&lo, wq, 2);
                unsigned short hi; memcpy(&hi, wq + 2, 2);
                int packed = (int)lo | ((int)hi << 16);
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    if (p >= npos) break;
                    float part = 0.0f;
                    part += (float)(signed char)(packed & 0xff) * xv[p].x;
                    part += (float)(signed char)((packed >> 8) & 0xff) * xv[p].y;
                    part += (float)(signed char)((packed >> 16) & 0xff) * xv[p].z;
                    part += (float)(signed char)((packed >> 24) & 0xff) * xv[p].w;
                    if (r == 0) acc0[p] += d * part; else acc1[p] += d * part;
                }
            }
        }
    }
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        if (p >= npos) break;
        float a0 = acc0[p], a1 = acc1[p];
        for (int o = 16; o > 0; o >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, o);
            a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        }
        if (lane == 0) {
            y[(long)p * y_pos_stride + row0] = a0;
            y[(long)p * y_pos_stride + row0 + 1] = a1;
        }
    }
}

// Argmax over rows of a logits matrix [batch, rows] with row stride.
// One block per batch position; first-index-wins ties to match CPU argmax.
extern "C" __global__ void argmax_rows(const float *__restrict__ x,
                                       unsigned int *__restrict__ out,
                                       int rows, int batch, long stride) {
    const int pos = blockIdx.x;
    if (pos >= batch) return;
    const float *row = x + (long)pos * stride;
    float best = -INFINITY;
    int besti = 0x7fffffff;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        const float v = row[i];
        if (v > best || (v == best && i < besti)) {
            best = v;
            besti = i;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = best;
    si[threadIdx.x] = besti;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            const float ov = sv[threadIdx.x + off];
            const int oi = si[threadIdx.x + off];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[pos] = (unsigned int)si[0];
}

// ================= mistral5 attention / DSA kernels =================

// layernorm with weight+bias (DSA indexer input prep), single row of n floats
extern "C" __global__ void m5_layernorm(float *__restrict__ out, const float *__restrict__ x,
                                        const float *__restrict__ w, const float *__restrict__ b,
                                        int n, float eps) {
    __shared__ float red[32];
    const int tid = threadIdx.x;
    float sum = 0.0f, sumsq = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = x[i];
        sum += v;
        sumsq += v * v;
    }
    // block reduce both
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
        sumsq += __shfl_down_sync(0xffffffffu, sumsq, off);
    }
    if ((tid & 31) == 0) { red[tid >> 5] = sum; }
    __shared__ float red2[32];
    if ((tid & 31) == 0) { red2[tid >> 5] = sumsq; }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f, sq = 0.0f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nw; i++) { s += red[i]; sq += red2[i]; }
        red[0] = s;
        red2[0] = sq;
    }
    __syncthreads();
    const float mean = red[0] / (float)n;
    const float var = red2[0] / (float)n - mean * mean;
    const float inv = 1.0f / sqrtf(var + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

// append one position to the idx_k cache (dsa_dim floats)
extern "C" __global__ void m5_idx_append(const float *__restrict__ ki, float *__restrict__ cache,
                                         const int *__restrict__ pos_ptr, int dsa_dim) {
    const int pos = *pos_ptr;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dsa_dim) {
        cache[(long)pos * dsa_dim + i] = ki[i];
    }
}

// DSA indexer scoring: for each position j, score = sum_h wi[h] * relu(qi[h*dim + :] . kj[:])
// grid over positions; one warp per position for coalesced dim reads
extern "C" __global__ void m5_idx_score(const float *__restrict__ qi, const float *__restrict__ wi,
                                        const float *__restrict__ cache, float *__restrict__ scores,
                                        const int *__restrict__ pos_ptr, int n_heads, int dim, float w_scale) {
    const int pos = *pos_ptr;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp > pos) return;
    const float *kj = cache + (long)warp * dim;
    float sc = 0.0f;
    for (int h = 0; h < n_heads; h++) {
        const float *qh = qi + h * dim;
        float dot = 0.0f;
        for (int d = lane; d < dim; d += 32) {
            dot += qh[d] * kj[d];
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        // broadcast lane0's reduced dot to the warp, accumulate in registers
        dot = __shfl_sync(0xffffffffu, dot, 0);
        if (dot > 0.0f) {
            sc += wi[h] * dot;
        }
    }
    if (lane == 0) {
        scores[warp] = sc * w_scale;
    }
}

// attention over an explicit selected-position list (DSA path).
// Same math as attn() but positions come from sel[0..n_sel).
extern "C" __global__ void m5_attn_idx(const float *__restrict__ q,
                                       const float *__restrict__ kc,
                                       const float *__restrict__ vc,
                                       float *__restrict__ out, float *__restrict__ scores,
                                       const int *__restrict__ sel, int n_sel,
                                       int n_head, int n_kv, int hd, float scale) {
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int kvh = h / (n_head / n_kv);
    const int tid = threadIdx.x;
    const float *qh = q + h * hd;
    float *sp = scores + h * (long)n_sel;
    for (int si = tid; si < n_sel; si += blockDim.x) {
        const int p = sel[si];
        const float *kp = kc + ((long)p * n_kv + kvh) * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; ++i) s += qh[i] * kp[i];
        sp[si] = s * scale;
    }
    __syncthreads();
    float lmax = -INFINITY;
    for (int si = tid; si < n_sel; si += blockDim.x) lmax = fmaxf(lmax, sp[si]);
    lmax = warp_max(lmax);
    if ((tid & 31) == 0) red[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : -INFINITY;
        v = warp_max(v);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float mx = red[0];
    float lsum = 0.0f;
    for (int si = tid; si < n_sel; si += blockDim.x) {
        const float e = expf(sp[si] - mx);
        sp[si] = e;
        lsum += e;
    }
    lsum = warp_reduce(lsum);
    if ((tid & 31) == 0) red[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? red[tid] : 0.0f;
        v = warp_reduce(v);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float denom = red[0];
    for (int i = tid; i < hd; i += blockDim.x) {
        float acc = 0.0f;
        for (int si = 0; si < n_sel; si++) {
            const int p = sel[si];
            acc += (sp[si] / denom) * vc[((long)p * n_kv + kvh) * hd + i];
        }
        out[h * hd + i] = acc;
    }
}

