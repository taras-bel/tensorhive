// Standalone q2k batchv3 kernel bench — fast nvcc iteration.
// Production shape: gate rows=16384 cols=6144, width 72.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

static inline __device__ float h2f(const unsigned char *p) {
    unsigned short u = (unsigned short)(p[0] | (p[1] << 8));
    // half -> float bit trick
    unsigned sign = (u >> 15) & 1;
    unsigned exp = (u >> 10) & 0x1F;
    unsigned mant = u & 0x3FF;
    unsigned f;
    if (exp == 0) {
        f = (sign << 31) | (mant == 0 ? 0u : 0u); // denormal half ~ 0 for our purposes
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    }
    float r;
    memcpy(&r, &f, 4);
    return r;
}
#include <cstring>

static inline __device__ float warp_reduce(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// ---- current production kernel ----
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

// ---- variant A: hoist fp scale math out of token loop; wider group of 8 ----
extern "C" __global__ void gemv_q2_k_batchv4(const unsigned char *__restrict__ w,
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
                // hoist: scale coefficients are token-invariant
                float wsc[8], msc[8];
#pragma unroll
                for (int idx = 0; idx < 8; ++idx) {
                    const int sc = scv[idx];
                    wsc[idx] = d * (float)(sc & 0xF);
                    msc[idx] = dmin * (float)(sc >> 4);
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
                        const float dav = da[b * 8 + (pos0 >> 5)];
                        term += dav * (wsc[idx] * (float)ipa - msc[idx] * (float)qsa);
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

// ---- ablation v5: drop qsa dp4a entirely (WRONG math, perf ceiling probe) ----
extern "C" __global__ void gemv_q2_k_batchv5(const unsigned char *__restrict__ w,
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
                float wsc[8], msc[8];
#pragma unroll
                for (int idx = 0; idx < 8; ++idx) {
                    const int sc = scv[idx];
                    wsc[idx] = d * (float)(sc & 0xF);
                    msc[idx] = dmin * (float)(sc >> 4);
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
                        const float dav = da[b * 8 + (pos0 >> 5)];
                        term += dav * (wsc[idx] * (float)ipa - msc[idx]);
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

// ---- ablation v6: drop fp scaling too (pure dp4a + loads probe) ----
extern "C" __global__ void gemv_q2_k_batchv6(const unsigned char *__restrict__ w,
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
                const unsigned char *scales = blk;
                const unsigned char *qs = blk + 16;
                const long abase = (long)b * 256;
                int wvv[8], pos0v[8];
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
                        pos0v[idx] = pos0;
                    }
                }
#pragma unroll
                for (int tt = 0; tt < 4; ++tt) {
                    if (tt >= nt) break;
                    const int t = t0 + tt;
                    const long srcrow = tidx ? (long)tidx[t] : (long)t;
                    const signed char *qa = q8 + srcrow * cols;
                    float term = 0.0f;
#pragma unroll
                    for (int idx = 0; idx < 8; ++idx) {
                        const int pos0 = pos0v[idx];
                        const int xv = *reinterpret_cast<const int *>(qa + abase + pos0);
                        const int ipa = __dp4a(wvv[idx], xv, 0);
                        term += (float)ipa;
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

// ---- v7: token groups of 8 — halves weight-decode repetitions vs v3 ----
extern "C" __global__ void gemv_q2_k_batchv7(const unsigned char *__restrict__ w,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y, int rows,
                                             int cols, int batch, int row_bytes,
                                             int nblocks, const int *__restrict__ tidx) {
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x / 32);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int nb32 = cols >> 5;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    for (int t0 = 0; t0 < batch; t0 += 8) {
        const int nt = min(8, batch - t0);
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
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
                for (int tt = 0; tt < 8; ++tt) {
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
                    acc[tt] += term;
                }
            }
        }
#pragma unroll
        for (int tt = 0; tt < 8; ++tt) acc[tt] = warp_reduce(acc[tt]);
        if (lane == 0) {
#pragma unroll
            for (int tt = 0; tt < 8; ++tt)
                if (t0 + tt < batch) y[(long)(t0 + tt) * rows + row] = acc[tt];
        }
    }
}

// ---- v8: activations staged in shared memory — L1 pressure elimination ----
// Profile-driven: v3 is L1/TEX throughput bound (86%), DRAM only 1.7%.
// The 4-token activation slice (24KB) is row-invariant: stage once per group,
// inner loop reads shared instead of L1.
extern "C" __global__ void gemv_q2_k_batchv8(const unsigned char *__restrict__ w,
                                             const signed char *__restrict__ q8,
                                             const float *__restrict__ q8d,
                                             float *__restrict__ y, int rows,
                                             int cols, int batch, int row_bytes,
                                             int nblocks, const int *__restrict__ tidx) {
    __shared__ signed char shact[4 * 6144];
    __shared__ float shda[4 * 192];
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x / 32);
    if (row >= rows) return;
    const unsigned char *rp = w + row * (long)row_bytes;
    const int nb32 = cols >> 5;
    const int sub = lane >> 3;
    const int lr = lane & 7;
    const int nthr = blockDim.x;
    for (int t0 = 0; t0 < batch; t0 += 4) {
        const int nt = min(4, batch - t0);
        // stage activations for up to 4 tokens into shared, vectorized
        for (int tt = 0; tt < nt; ++tt) {
            const int t = t0 + tt;
            const long srcrow = tidx ? (long)tidx[t] : (long)t;
            const signed char *qa = q8 + srcrow * cols;
            const float *da = q8d + srcrow * nb32;
            const int4 *src = reinterpret_cast<const int4 *>(qa);
            int4 *dst = reinterpret_cast<int4 *>(shact + tt * 6144);
            for (int i = threadIdx.x; i < cols / 16; i += nthr) dst[i] = src[i];
            for (int i = threadIdx.x; i < nb32; i += nthr) shda[tt * 192 + i] = da[i];
        }
        __syncthreads();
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
                    const signed char *qa = shact + tt * 6144;
                    const float *da = shda + tt * 192;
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
        __syncthreads();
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

int main(int argc, char **argv) {
    const int rows = 16384, cols = 6144; int batch = 72; if (argc > 1) batch = atoi(argv[1]);
    const int rb = 2016, nb = 24;
    const long wbytes = (long)rows * rb;
    unsigned char *hw = (unsigned char *)malloc(wbytes);
    for (long i = 0; i < wbytes; i++) hw[i] = (unsigned char)(rand() ^ (rand() << 3));
    // fp16 scale fields must be sane floats: bytes 80-83 of each block
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nb; b++) {
            unsigned char *blk = hw + (long)r * rb + b * 84;
            blk[80] = 0x00; blk[81] = 0x3C; // half 1.0
            blk[82] = 0x00; blk[83] = 0x38; // half 0.5
        }
    signed char *hq8 = (signed char *)malloc((long)batch * cols);
    for (long i = 0; i < (long)batch * cols; i++) hq8[i] = (signed char)(rand() & 0xFF);
    float *hq8d = (float *)malloc((long)batch * (cols / 32) * 4);
    for (int i = 0; i < batch * (cols / 32); i++) hq8d[i] = 0.01f;

    const int NCOPY = 10;
    unsigned char *dws[10];
    unsigned char *dw; signed char *dq8; float *dq8d, *dy;
    for (int c = 0; c < NCOPY; c++) { cudaMalloc(&dws[c], wbytes); cudaMemcpy(dws[c], hw, wbytes, cudaMemcpyHostToDevice); }
    cudaMalloc(&dw, wbytes);
    cudaMalloc(&dq8, (long)batch * cols);
    cudaMalloc(&dq8d, (long)batch * (cols / 32) * 4);
    cudaMalloc(&dy, (long)batch * rows * 4);
    cudaMemcpy(dw, hw, wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dq8, hq8, (long)batch * cols, cudaMemcpyHostToDevice);
    cudaMemcpy(dq8d, hq8d, (long)batch * (cols / 32) * 4, cudaMemcpyHostToDevice);

    dim3 grid((rows + 3) / 4), blk(128);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    for (int variant = 0; variant < 6; variant++) {
        // warmup
        for (int i = 0; i < 3; i++) {
            unsigned char *wcur = dws[i % NCOPY];
            if (variant == 0)
                gemv_q2_k_batchv3<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else if (variant == 1)
                gemv_q2_k_batchv4<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else if (variant == 2)
                gemv_q2_k_batchv5<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else if (variant == 3)
                gemv_q2_k_batchv6<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else if (variant == 4)
                gemv_q2_k_batchv7<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else
                gemv_q2_k_batchv8<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
        }
        cudaDeviceSynchronize();
        cudaError_t e2 = cudaGetLastError();
        if (e2 != cudaSuccess) printf("launch err code %d", (int)e2);
        cudaEventRecord(e0);
        const int iters = 20;
        for (int i = 0; i < iters; i++) {
            unsigned char *wcur = dws[i % NCOPY];
            if (variant == 0)
                gemv_q2_k_batchv3<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else if (variant == 1)
                gemv_q2_k_batchv4<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else if (variant == 2)
                gemv_q2_k_batchv5<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else if (variant == 3)
                gemv_q2_k_batchv6<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else if (variant == 4)
                gemv_q2_k_batchv7<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else
                gemv_q2_k_batchv8<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        ms /= iters;
        double traffic = (double)wbytes / 1e9;
        printf("v%d: %.3f ms/iter  weight-traffic %.1f GB/s  (%.2f TMAC/s)\n",
               variant + 3, ms, traffic / (ms / 1e3),
               (double)rows * cols * (double)batch / (ms / 1e3) / 1e12);
    }
    printf("done\n");
    return 0;
}
