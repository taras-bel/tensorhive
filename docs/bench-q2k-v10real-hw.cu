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
#include <cmath>
#include <cuda_fp16.h>

static inline __device__ float warp_reduce(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}


static inline __device__ float h2fhw(const unsigned char *p) {
    __half_raw hr;
    hr.x = (unsigned short)(p[0] | (p[1] << 8));
    return __half2float(*reinterpret_cast<const __half *>(&hr));
}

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
                const float d = h2fhw(blk + 80);
                const float dmin = h2fhw(blk + 82);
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

// v10real — warp-per-block redesign of q2k batchv3.
// Derivation: q2_K position p (0-255 in block) lives in qs byte (h*32 + s)
// where h = p>>7, r = p&127, j = r>>5 (bit-pair), s = r&31 — consecutive
// positions are contiguous bytes at a FIXED bit-pair within each 8-aligned
// window. Lane L takes positions L*8..L*8+7: never crosses a 32-group or
// 16-scale group, reads 8 contiguous weight bytes + 8 contiguous activation
// bytes, both warp-coalesced.
extern "C" __global__ void gemv_q2_k_batchv10real(const unsigned char *__restrict__ w,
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
    const int posb = lane * 8;
    const int h = posb >> 7;
    const int r = posb & 127;
    const int jshift = 2 * (r >> 5);
    const int byte0 = h * 32 + (r & 31);
    const int scidx = posb >> 4;
    const int davidx = posb >> 5;
    for (int t0 = 0; t0 < batch; t0 += 4) {
        const int nt = min(4, batch - t0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const unsigned char *blk = rp + (long)b * 84;
            const float d = h2fhw(blk + 80);
            const float dmin = h2fhw(blk + 82);
            const unsigned char *scales = blk;
            const unsigned char *qs = blk + 16;
            const long abase = (long)b * 256;
            const int w4a = *reinterpret_cast<const int *>(qs + byte0);
            const int w4b = *reinterpret_cast<const int *>(qs + byte0 + 4);
            const int wv0 = (w4a >> jshift) & 0x03030303;
            const int wv1 = (w4b >> jshift) & 0x03030303;
            const int sc = scales[scidx];
            const float dsc = d * (float)(sc & 0xF);
            const float msc = dmin * (float)(sc >> 4);
#pragma unroll
            for (int tt = 0; tt < 4; ++tt) {
                if (tt >= nt) break;
                const int t = t0 + tt;
                const long srcrow = tidx ? (long)tidx[t] : (long)t;
                const signed char *qa = q8 + srcrow * cols;
                const float *da = q8d + srcrow * nb32;
                const int2 xv = *reinterpret_cast<const int2 *>(qa + abase + posb);
                const int ipa = __dp4a(wv0, xv.x, __dp4a(wv1, xv.y, 0));
                const int qsa = __dp4a(0x01010101, xv.x, __dp4a(0x01010101, xv.y, 0));
                const float dav = da[b * 8 + davidx];
                const float term = (dsc * dav) * (float)ipa - (msc * dav) * (float)qsa;
                if (tt == 0) acc0 += term;
                else if (tt == 1) acc1 += term;
                else if (tt == 2) acc2 += term;
                else acc3 += term;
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


// validation + benchmark harness
int main() {
    const int rows = 16384, cols = 6144, batch = 72;
    const int rb = 2016, nb = 24;
    const long wbytes = (long)rows * rb;
    unsigned char *hw = (unsigned char *)malloc(wbytes);
    srand(42);
    for (long i = 0; i < wbytes; i++) hw[i] = (unsigned char)(rand() ^ (rand() << 3));
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nb; b++) {
            unsigned char *blk = hw + (long)r * rb + b * 84;
            blk[80] = 0x00; blk[81] = 0x3C;
            blk[82] = 0x00; blk[83] = 0x38;
        }
    signed char *hq8 = (signed char *)malloc((long)batch * cols);
    for (long i = 0; i < (long)batch * cols; i++) hq8[i] = (signed char)(rand() & 0xFF);
    float *hq8d = (float *)malloc((long)batch * (cols / 32) * 4);
    for (int i = 0; i < batch * (cols / 32); i++) hq8d[i] = 0.01f;

    const int NCOPY = 10;
    unsigned char *dws[10];
    unsigned char *dw;
    signed char *dq8; float *dq8d, *dy, *dyref;
    for (int c = 0; c < NCOPY; c++) { cudaMalloc(&dws[c], wbytes); cudaMemcpy(dws[c], hw, wbytes, cudaMemcpyHostToDevice); }
    cudaMalloc(&dw, wbytes);
    cudaMemcpy(dw, hw, wbytes, cudaMemcpyHostToDevice);
    cudaMalloc(&dq8, (long)batch * cols);
    cudaMalloc(&dq8d, (long)batch * (cols / 32) * 4);
    cudaMalloc(&dy, (long)batch * rows * 4);
    cudaMalloc(&dyref, (long)batch * rows * 4);
    cudaMemcpy(dq8, hq8, (long)batch * cols, cudaMemcpyHostToDevice);
    cudaMemcpy(dq8d, hq8d, (long)batch * (cols / 32) * 4, cudaMemcpyHostToDevice);

    dim3 grid((rows + 3) / 4), blk(128);

    gemv_q2_k_batchv3<<<grid, blk>>>(dw, dq8, dq8d, dyref, rows, cols, batch, rb, nb, nullptr);
    gemv_q2_k_batchv10real<<<grid, blk>>>(dw, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
    cudaDeviceSynchronize();
    cudaError_t e2 = cudaGetLastError();
    if (e2 != cudaSuccess) { printf("launch err code %d\n", (int)e2); return 1; }
    float *ha = (float *)malloc((long)batch * rows * 4);
    float *hb = (float *)malloc((long)batch * rows * 4);
    cudaMemcpy(ha, dyref, (long)batch * rows * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb, dy, (long)batch * rows * 4, cudaMemcpyDeviceToHost);
    double maxrel = 0.0; long nbad = 0;
    for (long i = 0; i < (long)batch * rows; i++) {
        double a = ha[i], b = hb[i];
        double den = fabs(a) > 1e-6 ? fabs(a) : 1e-6;
        double rel = fabs(a - b) / den;
        if (rel > maxrel) maxrel = rel;
        if (rel > 1e-3 && nbad < 5) printf("mismatch i=%ld ref=%f got=%f\n", i, a, b);
        if (rel > 1e-3) nbad++;
    }
    printf("validation: maxrel %.5f bad %ld / %ld\n", maxrel, nbad, (long)batch * rows);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int variant = 0; variant < 2; variant++) {
        for (int i = 0; i < 3; i++) {
            unsigned char *wcur = dws[i % NCOPY];
            if (variant == 0)
                gemv_q2_k_batchv3<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else
                gemv_q2_k_batchv10real<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
        }
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        const int iters = 20;
        for (int i = 0; i < iters; i++) {
            unsigned char *wcur = dws[i % NCOPY];
            if (variant == 0)
                gemv_q2_k_batchv3<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
            else
                gemv_q2_k_batchv10real<<<grid, blk>>>(wcur, dq8, dq8d, dy, rows, cols, batch, rb, nb, nullptr);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        ms /= iters;
        double traffic = (double)wbytes / 1e9;
        printf("%s: %.3f ms/iter  weight-traffic %.1f GB/s  (%.2f TMAC/s)\n",
               variant == 0 ? "v3-baseline" : "v10-warpblock", ms, traffic / (ms / 1e3),
               (double)rows * cols * batch / (ms / 1e3) / 1e12);
    }
    printf("done\n");
    return 0;
}
