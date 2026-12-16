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
            const float d = h2f(blk + 80);
            const float dmin = h2f(blk + 82);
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
                const int xv0 = *reinterpret_cast<const int *>(qa + abase + posb);
                const int xv1 = *reinterpret_cast<const int *>(qa + abase + posb + 4);
                const int ipa = __dp4a(wv0, xv0, __dp4a(wv1, xv1, 0));
                const int qsa = __dp4a(0x01010101, xv0, __dp4a(0x01010101, xv1, 0));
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
