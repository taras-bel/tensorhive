//! Tiled batch GEMM for Q2_K weights x Q8_K activations, AVX2.
//!
//! Port of llama.cpp's ggml-cpu/tiled engine (tiled.cpp/tiled-kernel.cpp),
//! specialized to SUBBLK=16, HAS_MIN=true, BIAS=0, ACTBIAS=false — the q2_K
//! case. The design: weight quants are unpacked ONCE per (row-window, K-slab)
//! tile into plain u8 bytes with i32 scales/mins arrays, then the microkernel
//! streams each weight vector across 8 activation columns with a
//! maddubs+madd chain — ~4 vector ops per 32 MACs per column vs ~10 in the
//! row-wise vec_dot kernel. Integer math is exact; fp epilogue ordering
//! differs slightly from vec_dot (int sums are converted once per slab).

pub const TILE_K: usize = 256;
pub const MICRO: usize = 16;
pub const WIN_ROWS: usize = 64;
pub const MAXT: usize = 256; // max activation columns per window pass

/// Per-thread tiled workspace. Boxed in thread_local storage.
pub struct WsTiled {
    // weight tile: WIN_ROWS rows x TILE_K
    pub q0: Vec<u8>,      // [WIN_ROWS * TILE_K] unpacked 2-bit codes as u8
    pub d0: Vec<f32>,     // [WIN_ROWS]
    pub dmin0: Vec<f32>,  // [WIN_ROWS]
    pub wscales: Vec<i32>,// [WIN_ROWS * 16] per-16-subblock scales
    pub wmins: Vec<i32>,  // [WIN_ROWS * 16]
    // activation tile: MAXT columns x TILE_K
    pub q1: Vec<i8>,      // [MAXT * TILE_K] row-major natural layout
    pub bsums: Vec<i32>,  // [16 * MAXT] subblock-major: bsums[s*MAXT + row]
    pub d1: Vec<f32>,     // [MAXT]
    // accumulator: WIN_ROWS x MAXT f32, row-major
    pub acc: Vec<f32>,
}

impl WsTiled {
    pub fn new() -> Box<Self> {
        Box::new(WsTiled {
            q0: vec![0; WIN_ROWS * TILE_K],
            d0: vec![0.0; WIN_ROWS],
            dmin0: vec![0.0; WIN_ROWS],
            wscales: vec![0; WIN_ROWS * 16],
            wmins: vec![0; WIN_ROWS * 16],
            q1: vec![0; MAXT * TILE_K],
            bsums: vec![0; 16 * MAXT],
            d1: vec![0.0; MAXT],
            acc: vec![0.0; WIN_ROWS * MAXT],
        })
    }
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    let out = if exp == 0 {
        sign | (mant << 13)
    } else if exp == 31 {
        sign | 0x7F800000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

#[inline]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

/// Unpack one 256-K slab of q2_K weight rows into the tile.
/// rows: raw block_q2_K byte slices (84 bytes each), up to WIN_ROWS rows.
pub fn unpack_q2k_tile(rows: &[&[u8]], ws: &mut WsTiled) {
    for (r, blk) in rows.iter().enumerate() {
        ws.d0[r] = f16_to_f32(rd_u16(blk, 80));
        ws.dmin0[r] = f16_to_f32(rd_u16(blk, 82));
        // 2-bit codes: element e -> half = e>>7, el = e&127;
        // byte = half*32 + (el&31), shift = 2*(el>>5).
        // Deinterleave into 4 x 32-byte groups per half:
        // out[0..32] = shift 0, out[32..64] = shift 2,
        // out[64..96] = shift 4, out[96..128] = shift 6.
        let q = &mut ws.q0[r * TILE_K..(r + 1) * TILE_K];
        for half in 0..2 {
            let s = &blk[16 + 32 * half..16 + 32 * half + 32];
            let out = &mut q[128 * half..128 * half + 128];
            unpack2bit(s, 0, &mut out[0..32]);
            unpack2bit(s, 2, &mut out[32..64]);
            unpack2bit(s, 4, &mut out[64..96]);
            unpack2bit(s, 6, &mut out[96..128]);
        }
        // scale/min packed per 16-element subblock: low nibble scale, high min
        for sb in 0..16 {
            ws.wscales[r * 16 + sb] = (blk[sb] & 0xF) as i32;
            ws.wmins[r * 16 + sb] = (blk[sb] >> 4) as i32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack2bit_avx2(src: *const u8, shift: i32, dst: *mut u8) {
    use std::arch::x86_64::*;
    let v = _mm256_loadu_si256(src as *const __m256i);
    let shifted = match shift {
        0 => v,
        2 => _mm256_srli_epi32(v, 2),
        4 => _mm256_srli_epi32(v, 4),
        _ => _mm256_srli_epi32(v, 6),
    };
    _mm256_storeu_si256(dst as *mut __m256i, _mm256_and_si256(shifted, _mm256_set1_epi8(3)));
}

fn unpack2bit(src: &[u8], shift: i32, dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { unpack2bit_avx2(src.as_ptr(), shift, dst.as_mut_ptr()) };
            return;
        }
    }
    for l in 0..32 {
        dst[l] = (src[l] >> shift) & 3;
    }
}

/// Unpack one 256-K slab of activations into the tile.
/// acts: per-token Q8ActK refs; kblk: superblock index (slab).
/// Pads to a multiple of MICRO rows with zeros.
pub fn unpack_q8_tile(acts: &[&crate::quant::Q8ActK], kblk: usize, ws: &mut WsTiled) {
    let n = acts.len();
    let n_padded = (n + MICRO - 1) & !(MICRO - 1);
    for r in 0..n_padded {
        if r < n {
            let a = acts[r];
            let src = &a.qs[kblk * TILE_K..(kblk + 1) * TILE_K];
            ws.q1[r * TILE_K..(r + 1) * TILE_K].copy_from_slice(src);
            for s in 0..16 {
                ws.bsums[s * MAXT + r] = a.bsums[kblk * 16 + s] as i32;
            }
            ws.d1[r] = a.d[kblk];
        } else {
            ws.q1[r * TILE_K..(r + 1) * TILE_K].fill(0);
            for s in 0..16 {
                ws.bsums[s * MAXT + r] = 0;
            }
            ws.d1[r] = 0.0;
        }
    }
}

/// AVX2 microkernel: 16 weight rows x 16 activation columns over one 256-K
/// slab. Exact port of tiled_run_microtile_avx2<SUBBLK=16, HAS_MIN, BIAS=0>.
/// buf is row-major with stride buf_stride; results accumulate into it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn microtile_q2k_avx2(
    ws: &WsTiled,
    q1base: *const i8,
    q1stride: usize,
    bsbase: *const i32,
    d1base: *const f32,
    i0: usize,
    j0: usize,
    buf: *mut f32,
    buf_stride: usize,
    ntoks: usize,
) {
    use std::arch::x86_64::*;
    const NB: usize = 16; // subblocks per 256-K block (SUBBLK=16)
    for i in 0..MICRO {
        let ar = i0 + i;
        let d0 = ws.d0[ar];
        let dmin0 = ws.dmin0[ar];
        let q0 = ws.q0.as_ptr().add(ar * TILE_K);
        let scales_row = ws.wscales.as_ptr().add(ar * NB);
        let mins_row = ws.wmins.as_ptr().add(ar * NB);
        let mut g = 0usize;
        while g < MICRO {
            if j0 + g >= ntoks {
                break;
            }
            let mut q1_ptr: [*const i8; 8] = [std::ptr::null(); 8];
            for t in 0..8 {
                q1_ptr[t] = q1base.add((j0 + g + t) * q1stride);
            }
            let mut s2 = _mm256_setzero_si256();
            let mut acc: [__m256i; 8] = [_mm256_setzero_si256(); 8];
            let mut sp = 0usize;
            while sp < NB {
                let q0_32 = _mm256_loadu_si256(q0.add(sp * 16) as *const __m256i);
                let scalesv = _mm256_set_m128i(
                    _mm_set1_epi16(*scales_row.add(sp + 1) as i16),
                    _mm_set1_epi16(*scales_row.add(sp) as i16),
                );
                for t in 0..8 {
                    let q1_32 = _mm256_loadu_si256(q1_ptr[t].add(sp * 16) as *const __m256i);
                    acc[t] = _mm256_add_epi32(
                        acc[t],
                        _mm256_madd_epi16(scalesv, _mm256_maddubs_epi16(q0_32, q1_32)),
                    );
                }
                // mins: bsums lanes are per-column i32 at [subblock * MAXT + col]
                let bsums0_v = _mm256_loadu_si256(bsbase.add(sp * MAXT + j0 + g) as *const __m256i);
                let bsums1_v = _mm256_loadu_si256(bsbase.add((sp + 1) * MAXT + j0 + g) as *const __m256i);
                s2 = _mm256_add_epi32(
                    s2,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(bsums0_v, _mm256_set1_epi32(*mins_row.add(sp))),
                        _mm256_mullo_epi32(bsums1_v, _mm256_set1_epi32(*mins_row.add(sp + 1))),
                    ),
                );
                sp += 2;
            }
            // horizontal reduce acc[0..8] to per-column sums (mod 2^32)
            let ab = _mm256_hadd_epi32(acc[0], acc[1]);
            let cd = _mm256_hadd_epi32(acc[2], acc[3]);
            let ef = _mm256_hadd_epi32(acc[4], acc[5]);
            let gh = _mm256_hadd_epi32(acc[6], acc[7]);
            let abcd = _mm256_hadd_epi32(ab, cd);
            let efgh = _mm256_hadd_epi32(ef, gh);
            let lo = _mm256_permute2x128_si256(abcd, efgh, 0x20);
            let hi = _mm256_permute2x128_si256(abcd, efgh, 0x31);
            let s1_vec = _mm256_add_epi32(lo, hi);
            let src1_d_vec = _mm256_loadu_ps(d1base.add(j0 + g));
            let mut res_vec = _mm256_mul_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s1_vec));
            res_vec = _mm256_fnmadd_ps(_mm256_set1_ps(dmin0), _mm256_cvtepi32_ps(s2), res_vec);
            let buf_ptr = buf.add(ar * buf_stride + j0 + g);
            let current = _mm256_loadu_ps(buf_ptr);
            _mm256_storeu_ps(buf_ptr, _mm256_fmadd_ps(res_vec, src1_d_vec, current));
            g += 8;
        }
    }
}

/// VNNI microtile: weights are PRE-SCALED at unpack time (code*scale fits u8:
/// 3*15=45), so the inner loop is a single fused dpbusd per 32 bytes per column.
/// Only the mins correction remains as integer side-work.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "avxvnni")]
pub unsafe fn microtile_q2k_vnni(
    ws: &WsTiled,
    q1base: *const i8,
    q1stride: usize,
    bsbase: *const i32,
    d1base: *const f32,
    i0: usize,
    j0: usize,
    buf: *mut f32,
    buf_stride: usize,
    ntoks: usize,
) {
    use std::arch::x86_64::*;
    const NB: usize = 16;
    for i in 0..MICRO {
        let ar = i0 + i;
        let d0 = ws.d0[ar];
        let dmin0 = ws.dmin0[ar];
        let q0 = ws.q0.as_ptr().add(ar * TILE_K);
        let mins_row = ws.wmins.as_ptr().add(ar * NB);
        let mut g = 0usize;
        while g < MICRO {
            if j0 + g >= ntoks {
                break;
            }
            let mut q1_ptr: [*const i8; 8] = [std::ptr::null(); 8];
            for t in 0..8 {
                q1_ptr[t] = q1base.add((j0 + g + t) * q1stride);
            }
            let mut s2 = _mm256_setzero_si256();
            let mut acc: [__m256i; 8] = [_mm256_setzero_si256(); 8];
            let mut sp = 0usize;
            while sp < NB {
                let w32 = _mm256_loadu_si256(q0.add(sp * 16) as *const __m256i);
                for t in 0..8 {
                    let q1_32 = _mm256_loadu_si256(q1_ptr[t].add(sp * 16) as *const __m256i);
                    acc[t] = _mm256_dpbusd_avx_epi32(acc[t], w32, q1_32);
                }
                let bsums0_v = _mm256_loadu_si256(bsbase.add(sp * MAXT + j0 + g) as *const __m256i);
                let bsums1_v = _mm256_loadu_si256(bsbase.add((sp + 1) * MAXT + j0 + g) as *const __m256i);
                s2 = _mm256_add_epi32(
                    s2,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(bsums0_v, _mm256_set1_epi32(*mins_row.add(sp))),
                        _mm256_mullo_epi32(bsums1_v, _mm256_set1_epi32(*mins_row.add(sp + 1))),
                    ),
                );
                sp += 2;
            }
            let ab = _mm256_hadd_epi32(acc[0], acc[1]);
            let cd = _mm256_hadd_epi32(acc[2], acc[3]);
            let ef = _mm256_hadd_epi32(acc[4], acc[5]);
            let gh = _mm256_hadd_epi32(acc[6], acc[7]);
            let abcd = _mm256_hadd_epi32(ab, cd);
            let efgh = _mm256_hadd_epi32(ef, gh);
            let lo = _mm256_permute2x128_si256(abcd, efgh, 0x20);
            let hi = _mm256_permute2x128_si256(abcd, efgh, 0x31);
            let s1_vec = _mm256_add_epi32(lo, hi);
            let src1_d_vec = _mm256_loadu_ps(d1base.add(j0 + g));
            let mut res_vec = _mm256_mul_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s1_vec));
            res_vec = _mm256_fnmadd_ps(_mm256_set1_ps(dmin0), _mm256_cvtepi32_ps(s2), res_vec);
            let buf_ptr = buf.add(ar * buf_stride + j0 + g);
            let current = _mm256_loadu_ps(buf_ptr);
            _mm256_storeu_ps(buf_ptr, _mm256_fmadd_ps(res_vec, src1_d_vec, current));
            g += 8;
        }
    }
}

/// VNNI-hybrid microtile for q3_K: weights are plain unsigned codes (0..7),
/// dpbusd produces raw per-lane dots which are scaled per-subblock-pair before
/// accumulation. Replaces maddubs+madd+add (4 ops/col/32B) with dpbusd+mullo+add (3).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "avxvnni")]
pub unsafe fn microtile_q3k_vnni(
    ws: &WsTiled,
    q1base: *const i8,
    q1stride: usize,
    bsbase: *const i32,
    d1base: *const f32,
    i0: usize,
    j0: usize,
    buf: *mut f32,
    buf_stride: usize,
    ntoks: usize,
) {
    use std::arch::x86_64::*;
    const NB: usize = 16;
    for i in 0..MICRO {
        let ar = i0 + i;
        let d0 = ws.d0[ar];
        let dmin0 = ws.dmin0[ar];
        let q0 = ws.q0.as_ptr().add(ar * TILE_K);
        let scales_row = ws.wscales.as_ptr().add(ar * NB);
        let mins_row = ws.wmins.as_ptr().add(ar * NB);
        let mut g = 0usize;
        while g < MICRO {
            if j0 + g >= ntoks {
                break;
            }
            let mut q1_ptr: [*const i8; 8] = [std::ptr::null(); 8];
            for t in 0..8 {
                q1_ptr[t] = q1base.add((j0 + g + t) * q1stride);
            }
            let mut s2 = _mm256_setzero_si256();
            let mut acc: [__m256i; 8] = [_mm256_setzero_si256(); 8];
            let mut sp = 0usize;
            while sp < NB {
                let w32 = _mm256_loadu_si256(q0.add(sp * 16) as *const __m256i);
                // lanes 0-3 = subblock sp, lanes 4-7 = subblock sp+1
                let scv = _mm256_set_m128i(
                    _mm_set1_epi32(*scales_row.add(sp + 1)),
                    _mm_set1_epi32(*scales_row.add(sp)),
                );
                for t in 0..8 {
                    let q1_32 = _mm256_loadu_si256(q1_ptr[t].add(sp * 16) as *const __m256i);
                    let raw = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w32, q1_32);
                    acc[t] = _mm256_add_epi32(acc[t], _mm256_mullo_epi32(raw, scv));
                }
                let bsums0_v = _mm256_loadu_si256(bsbase.add(sp * MAXT + j0 + g) as *const __m256i);
                let bsums1_v = _mm256_loadu_si256(bsbase.add((sp + 1) * MAXT + j0 + g) as *const __m256i);
                s2 = _mm256_add_epi32(
                    s2,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(bsums0_v, _mm256_set1_epi32(*mins_row.add(sp))),
                        _mm256_mullo_epi32(bsums1_v, _mm256_set1_epi32(*mins_row.add(sp + 1))),
                    ),
                );
                sp += 2;
            }
            let ab = _mm256_hadd_epi32(acc[0], acc[1]);
            let cd = _mm256_hadd_epi32(acc[2], acc[3]);
            let ef = _mm256_hadd_epi32(acc[4], acc[5]);
            let gh = _mm256_hadd_epi32(acc[6], acc[7]);
            let abcd = _mm256_hadd_epi32(ab, cd);
            let efgh = _mm256_hadd_epi32(ef, gh);
            let lo = _mm256_permute2x128_si256(abcd, efgh, 0x20);
            let hi = _mm256_permute2x128_si256(abcd, efgh, 0x31);
            let s1_vec = _mm256_add_epi32(lo, hi);
            let src1_d_vec = _mm256_loadu_ps(d1base.add(j0 + g));
            let mut res_vec = _mm256_mul_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s1_vec));
            res_vec = _mm256_fnmadd_ps(_mm256_set1_ps(dmin0), _mm256_cvtepi32_ps(s2), res_vec);
            let buf_ptr = buf.add(ar * buf_stride + j0 + g);
            let current = _mm256_loadu_ps(buf_ptr);
            _mm256_storeu_ps(buf_ptr, _mm256_fmadd_ps(res_vec, src1_d_vec, current));
            g += 8;
        }
    }
}

/// Multiply each tile byte by its subblock scale (vnni pre-scaling).
/// q layout: 256 elements in element order; subblock = e/16.
fn prescale_q2k_tile(q: &mut [u8], scales: &[i32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { prescale_q2k_tile_avx2(q, scales) };
            return;
        }
    }
    for sb in 0..16 {
        let sc = scales[sb] as u8;
        for e in 0..16 {
            q[sb * 16 + e] *= sc;
        }
    }
}

/// SIMD prescale: one mullo_epi16 per 32-byte chunk. Byte pairs share a u16 lane
/// and never straddle subblocks (16 is even); since code*scale <= 45 < 256 the low
/// product never carries into the high byte, so a single widening-free multiply
/// scales both bytes at once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prescale_q2k_tile_avx2(q: &mut [u8], scales: &[i32]) {
    use std::arch::x86_64::*;
    for c in 0..8 {
        let s0 = *scales.get_unchecked(2 * c) as i16;
        let s1 = *scales.get_unchecked(2 * c + 1) as i16;
        let sv = _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0));
        let p = q.as_mut_ptr().add(c * 32) as *mut __m256i;
        let v = _mm256_loadu_si256(p);
        _mm256_storeu_si256(p, _mm256_mullo_epi16(v, sv));
    }
}

/// Scalar microtile matching the avx2 kernel math exactly, used as the
/// compile-time fallback on non-x86_64 targets (A05). Never prescaled: the
/// vnni prescale only happens when vnni_available() is true, which is
/// x86-only by construction.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn microtile_q2k_scalar_flat(
    ws: &WsTiled,
    q1base: *const i8,
    q1stride: usize,
    bsbase: *const i32,
    d1base: *const f32,
    i0: usize,
    j0: usize,
    buf: *mut f32,
    buf_stride: usize,
    ntoks: usize,
) {
    const NB: usize = 16;
    for i in 0..MICRO {
        let ar = i0 + i;
        let d0 = ws.d0[ar];
        let dmin0 = ws.dmin0[ar];
        for c in 0..MICRO {
            let col = j0 + c;
            if col >= ntoks {
                break;
            }
            let q1c = q1base.add(col * q1stride);
            let mut s1: i32 = 0;
            let mut s2: i32 = 0;
            for sb in 0..NB {
                let mut raw: i32 = 0;
                for e in 0..16 {
                    let w = ws.q0[ar * TILE_K + sb * 16 + e] as i32;
                    let a = *q1c.add(sb * 16 + e) as i32;
                    raw = raw.wrapping_add(w.wrapping_mul(a));
                }
                s1 = s1.wrapping_add(ws.wscales[ar * NB + sb].wrapping_mul(raw));
                s2 = s2.wrapping_add(ws.wmins[ar * NB + sb].wrapping_mul(*bsbase.add(sb * MAXT + col)));
            }
            let res = d0 * s1 as f32 - dmin0 * s2 as f32;
            *buf.add(ar * buf_stride + col) += res * *d1base.add(col);
        }
    }
}

/// Scalar reference of the microkernel for validation.
pub fn microtile_q2k_scalar(
    ws: &WsTiled,
    i0: usize,
    j0: usize,
    buf: &mut [f32],
    buf_stride: usize,
) {
    const NB: usize = 16;
    for i in 0..MICRO {
        let ar = i0 + i;
        for j in 0..MICRO {
            let br = j0 + j;
            let mut s1: i32 = 0;
            let mut s2acc: i32 = 0;
            for s in 0..NB {
                let mut raw: i32 = 0;
                for e in 0..16 {
                    raw += ws.q0[ar * TILE_K + s * 16 + e] as i32
                        * ws.q1[br * TILE_K + s * 16 + e] as i32;
                }
                s1 = s1.wrapping_add(ws.wscales[ar * NB + s].wrapping_mul(raw));
                s2acc = s2acc.wrapping_add(ws.wmins[ar * NB + s].wrapping_mul(ws.bsums[s * MAXT + br]));
            }
            let res = ws.d0[ar] * s1 as f32 - ws.dmin0[ar] * s2acc as f32;
            buf[ar * buf_stride + j0 + j] += res * ws.d1[br];
        }
    }
}

// ---------------------------------------------------------------------------
// High-level driver: tiled GEMM of a row-range of a q2_K weight matrix
// against a set of quantized activation columns.
// ---------------------------------------------------------------------------

use std::cell::RefCell;

thread_local! {
    static WS_TLS: RefCell<Option<Box<WsTiled>>> = const { RefCell::new(None) };
}

/// Tiled GEMM: rows r0..r1 (multiple of MICRO unless at matrix edge) of a
/// q2_K weight matrix times `acts` activation columns.
///
/// wbase: pointer to the matrix data (rows contiguous, row_bytes per row).
/// out: column-major in the sense that out[t * out_stride + (r - r0)] += result
/// for token t, matrix row r — matching tensorhive's acts_flat/outs_flat layout.
/// Results are written (not accumulated) — caller zeroes or overwrites.
///
/// Safety: wbase must point to at least r1 * row_bytes valid bytes of q2_K
/// data; out must be valid for the writes described above.
pub unsafe fn gemm_q2k_tiled(
    wbase: *const u8,
    row_bytes: usize,
    r0: usize,
    r1: usize,
    k: usize,
    acts: &[&crate::quant::Q8ActK],
    out: *mut f32,
    out_stride: usize,
) {
    let nrows = r1 - r0;
    let ntoks = acts.len();
    let nsb = k / TILE_K;
    WS_TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = Some(WsTiled::new());
        }
        let ws = guard.as_mut().unwrap().as_mut() as *mut WsTiled;
        let ws = unsafe { &mut *ws };
        // zero the acc region we use
        for i in 0..nrows {
            for v in ws.acc[i * MAXT..i * MAXT + ntoks].iter_mut() {
                *v = 0.0;
            }
        }
        let accp = ws.acc.as_mut_ptr();
        for kblk in 0..nsb {
            // unpack this slab of the weight rows straight from the matrix
            let base = wbase.add(r0 * row_bytes + kblk * 84);
            for r in 0..nrows {
                let blk = base.add(r * row_bytes);
                let blk = std::slice::from_raw_parts(blk, 84);
                let w = &mut *ws;
                w.d0[r] = f16_to_f32(rd_u16(blk, 80));
                w.dmin0[r] = f16_to_f32(rd_u16(blk, 82));
                let q = &mut w.q0[r * TILE_K..(r + 1) * TILE_K];
                for half in 0..2 {
                    let s = &blk[16 + 32 * half..16 + 32 * half + 32];
                    let out = &mut q[128 * half..128 * half + 128];
                    unpack2bit(s, 0, &mut out[0..32]);
                    unpack2bit(s, 2, &mut out[32..64]);
                    unpack2bit(s, 4, &mut out[64..96]);
                    unpack2bit(s, 6, &mut out[96..128]);
                }
                for sb in 0..16 {
                    w.wscales[r * 16 + sb] = (blk[sb] & 0xF) as i32;
                    w.wmins[r * 16 + sb] = (blk[sb] >> 4) as i32;
                }
            }
            unpack_q8_tile(acts, kblk, ws);
            let ncols_pad = (ntoks + MICRO - 1) & !(MICRO - 1);
            for j0 in (0..ncols_pad).step_by(MICRO) {
                for i0 in (0..nrows).step_by(MICRO) {
#[cfg(target_arch = "x86_64")]
                    {
                                            microtile_q2k_avx2(ws, ws.q1.as_ptr(), TILE_K, ws.bsums.as_ptr(), ws.d1.as_ptr(), i0, j0, accp, MAXT, ntoks);
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                                            microtile_q2k_scalar_flat(ws, ws.q1.as_ptr(), TILE_K, ws.bsums.as_ptr(), ws.d1.as_ptr(), i0, j0, accp, MAXT, ntoks);
                    }
                }
            }
        }
        // write out: out[t * out_stride + (r - r0)] = acc[r * MAXT + t]
        for r in 0..nrows {
            for t in 0..ntoks {
                unsafe {
                    *out.add(t * out_stride + r) = ws.acc[r * MAXT + t];
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Shared pre-unpacked activation tiles: unpacked ONCE per expert per phase,
// read-only across all row-chunk tasks (the per-task re-unpack was the
// dominant cost — gigabytes of redundant copies per layer).
// ---------------------------------------------------------------------------

pub struct ActTiles {
    /// q codes, row-major per token over the full K: [ntoks][K]
    pub q: Vec<i8>,
    /// bsums, per-slab subblock-major: [(slab*16 + s) * MAXT + tok]
    pub bsums: Vec<i32>,
    /// per-slab scales: [slab * MAXT + tok]
    pub d: Vec<f32>,
    pub ntoks: usize,
    pub k: usize,
}

impl ActTiles {
    pub fn build(acts: &[&crate::quant::Q8ActK], k: usize) -> Box<ActTiles> {
        let ntoks = acts.len();
        let nsb = k / TILE_K;
        let npad = (ntoks + MICRO - 1) & !(MICRO - 1);
        let mut t = Box::new(ActTiles {
            q: vec![0i8; npad * k],
            bsums: vec![0i32; nsb * 16 * MAXT],
            d: vec![0.0f32; nsb * MAXT],
            ntoks,
            k,
        });
        for (r, a) in acts.iter().enumerate() {
            t.q[r * k..r * k + k].copy_from_slice(&a.qs[..k]);
            for slab in 0..nsb {
                for s in 0..16 {
                    t.bsums[(slab * 16 + s) * MAXT + r] = a.bsums[slab * 16 + s] as i32;
                }
                t.d[slab * MAXT + r] = a.d[slab];
            }
        }
        t
    }
}

/// Tiled GEMM over shared activation tiles: the microkernel reads the
/// pre-unpacked shared arrays directly (zero per-task activation copies).
///
/// Safety: same contract as gemm_q2k_tiled.
pub unsafe fn gemm_q2k_tiled_sh(
    wbase: *const u8,
    row_bytes: usize,
    r0: usize,
    r1: usize,
    at: &ActTiles,
    out: *mut f32,
    out_stride: usize,
) {
    gemm_tiled_sh(wbase, row_bytes, r0, r1, at, out, out_stride, false)
}

pub fn vnni_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avxvnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Shared-memory tiled GEMM for Q2_K or Q3_K weight rows.
/// q3k=true selects the Q3_K block layout (110 bytes/slab); the correction for
/// the sign-magnitude codes folds into the min machinery: mins[s] = 4*scales[s],
/// dmin = d, so the same microtile applies verbatim.
pub unsafe fn gemm_tiled_sh(
    wbase: *const u8,
    row_bytes: usize,
    r0: usize,
    r1: usize,
    at: &ActTiles,
    out: *mut f32,
    out_stride: usize,
    q3k: bool,
) {
    let vnni = vnni_available();
    let nrows = r1 - r0;
    let ntoks = at.ntoks;
    let k = at.k;
    let nsb = k / TILE_K;
    WS_TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = Some(WsTiled::new());
        }
        let wsp = guard.as_mut().unwrap().as_mut() as *mut WsTiled;
        let ws = unsafe { &mut *wsp };
        for i in 0..nrows {
            for v in ws.acc[i * MAXT..i * MAXT + ntoks].iter_mut() {
                *v = 0.0;
            }
        }
        let accp = ws.acc.as_mut_ptr();
        let npad = (ntoks + MICRO - 1) & !(MICRO - 1);
        let slab_bytes = if q3k { 110 } else { 84 };
        for kblk in 0..nsb {
            // weight slab unpack (per-task unique work)
            let base = wbase.add(r0 * row_bytes + kblk * slab_bytes);
            for r in 0..nrows {
                let blkp = base.add(r * row_bytes);
                let blk = unsafe { std::slice::from_raw_parts(blkp, slab_bytes) };
                let q = &mut ws.q0[r * TILE_K..(r + 1) * TILE_K];
                if q3k {
                    // block_q3_K: hmask[32] @0, qs[64] @32, scales[12] @96, d fp16 @108
                    let d = f16_to_f32(rd_u16(blk, 108));
                    ws.d0[r] = d;
                    ws.dmin0[r] = d;
                    for half in 0..2 {
                        for group in 0..4 {
                            for l in 0..32 {
                                let low2 = (blk[32 + half * 32 + l] >> (2 * group)) & 3;
                                let high = (blk[l] >> (half * 4 + group)) & 1;
                                q[half * 128 + group * 32 + l] = low2 | (high << 2);
                            }
                        }
                    }
                    // 6-bit scale decode (ggml kmask trick), signed as (v - 32)
                    const KM1: u32 = 0x03030303;
                    const KM2: u32 = 0x0f0f0f0f;
                    let a0 = u32::from_le_bytes([blk[96], blk[97], blk[98], blk[99]]);
                    let a1 = u32::from_le_bytes([blk[100], blk[101], blk[102], blk[103]]);
                    let a2 = u32::from_le_bytes([blk[104], blk[105], blk[106], blk[107]]);
                    let dec: [u32; 4] = [
                        (a0 & KM2) | ((a2 & KM1) << 4),
                        (a1 & KM2) | (((a2 >> 2) & KM1) << 4),
                        ((a0 >> 4) & KM2) | (((a2 >> 4) & KM1) << 4),
                        ((a1 >> 4) & KM2) | (((a2 >> 6) & KM1) << 4),
                    ];
                    let sb8: &[i8] = unsafe { std::slice::from_raw_parts(dec.as_ptr() as *const i8, 16) };
                    // plain unsigned codes; scales signed; mins carry 4*scale so the
                    // (code-4) debias correction rides the standard min channel.
                    for sb in 0..16 {
                        let sc = sb8[sb] as i32 - 32;
                        ws.wscales[r * 16 + sb] = sc;
                        ws.wmins[r * 16 + sb] = 4 * sc;
                    }
                } else {
                    ws.d0[r] = f16_to_f32(rd_u16(blk, 80));
                    ws.dmin0[r] = f16_to_f32(rd_u16(blk, 82));
                    for half in 0..2 {
                        let s = &blk[16 + 32 * half..16 + 32 * half + 32];
                        let out = &mut q[128 * half..128 * half + 128];
                        unpack2bit(s, 0, &mut out[0..32]);
                        unpack2bit(s, 2, &mut out[32..64]);
                        unpack2bit(s, 4, &mut out[64..96]);
                        unpack2bit(s, 6, &mut out[96..128]);
                    }
                    for sb in 0..16 {
                        ws.wscales[r * 16 + sb] = (blk[sb] & 0xF) as i32;
                        ws.wmins[r * 16 + sb] = (blk[sb] >> 4) as i32;
                    }
                    if vnni {
                        // prescale codes by subblock scale: code*scale <= 3*15 = 45 fits u8.
                        // chunk c (32B) spans subblocks 2c (bytes 0..15) and 2c+1 (bytes 16..31)
                        prescale_q2k_tile(q, &ws.wscales[r * 16..r * 16 + 16]);
                    }
                }
            }
            // shared activation arrays, slab-offset pointers, zero copies
            let q1base = at.q.as_ptr().add(kblk * TILE_K);
            let bsbase = at.bsums.as_ptr().add(kblk * 16 * MAXT);
            let d1base = at.d.as_ptr().add(kblk * MAXT);
            for j0 in (0..npad).step_by(MICRO) {
                for i0 in (0..nrows).step_by(MICRO) {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if q3k {
                            if vnni {
                                microtile_q3k_vnni(ws, q1base, k, bsbase, d1base, i0, j0, accp, MAXT, ntoks);
                            } else {
                                microtile_q2k_avx2(ws, q1base, k, bsbase, d1base, i0, j0, accp, MAXT, ntoks);
                            }
                        } else if vnni {
                            microtile_q2k_vnni(ws, q1base, k, bsbase, d1base, i0, j0, accp, MAXT, ntoks);
                        } else {
                            microtile_q2k_avx2(ws, q1base, k, bsbase, d1base, i0, j0, accp, MAXT, ntoks);
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        microtile_q2k_scalar_flat(ws, q1base, k, bsbase, d1base, i0, j0, accp, MAXT, ntoks);
                    }
                }
            }
        }
        for r in 0..nrows {
            for t in 0..ntoks {
                unsafe {
                    *out.add(t * out_stride + r) = ws.acc[r * MAXT + t];
                }
            }
        }
    });
}
