// simd.rs — small hand-written kernels with runtime CPU dispatch.
//
// The engine spends almost all of its time in `dot` (quantized row times
// activation vector). Keeping this file dependency-free means the same code
// builds for x86_64 desktop, aarch64 phones (NEON baseline) and the iOS
// simulator, and the ARM path is exercised by the Android/iOS CI checks.

/// Dot product of two equal-length f32 slices.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // NEON is mandatory in the aarch64 baseline, no runtime probe needed.
        unsafe { dot_neon(a, b) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { dot_avx2(a, b) }
        } else {
            dot_scalar(a, b)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_scalar(a, b)
    }
}

/// Sum of squares, used by RMSNorm.
#[inline]
pub fn sum_sq(a: &[f32]) -> f32 {
    dot(a, a)
}

fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0f32;
    let mut s1 = 0f32;
    let mut s2 = 0f32;
    let mut s3 = 0f32;
    let mut ia = a.chunks_exact(4);
    let mut ib = b.chunks_exact(4);
    for (x, y) in (&mut ia).zip(&mut ib) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut s = s0 + s1 + s2 + s3;
    for (x, y) in ia.remainder().iter().zip(ib.remainder()) {
        s += x * y;
    }
    s
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut c0 = vdupq_n_f32(0.0);
    let mut c1 = vdupq_n_f32(0.0);
    let mut c2 = vdupq_n_f32(0.0);
    let mut c3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        c0 = vfmaq_f32(c0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        c1 = vfmaq_f32(c1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        c2 = vfmaq_f32(c2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
        c3 = vfmaq_f32(c3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
        i += 16;
    }
    let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(c0, c1), vaddq_f32(c2, c3)));
    while i < n {
        s += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        c0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i)),
            _mm256_loadu_ps(pb.add(i)),
            c0,
        );
        c1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            c1,
        );
        i += 16;
    }
    let acc = _mm256_add_ps(c0, c1);
    let mut s = hsum256(acc);
    while i < n {
        s += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_scalar() {
        let a: Vec<f32> = (0..130).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..130).map(|i| (i as f32 * 0.11).cos()).collect();
        let want = dot_scalar(&a, &b);
        assert!((dot(&a, &b) - want).abs() < 1e-2, "dot mismatch");
        assert!(dot(&[], &[]).abs() < 1e-6);
    }
}

/// out += w * v — vector scaling accumulate, the attention output inner loop.
#[inline]
pub fn waxpy(out: &mut [f32], w: f32, v: &[f32]) {
    debug_assert_eq!(out.len(), v.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { waxpy_avx2(out, w, v) }
        } else {
            for (o, x) in out.iter_mut().zip(v.iter()) {
                *o += w * x;
            }
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for (o, x) in out.iter_mut().zip(v.iter()) {
            *o += w * x;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn waxpy_avx2(out: &mut [f32], w: f32, v: &[f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let wv = _mm256_set1_ps(w);
    let mut i = 0;
    while i + 8 <= n {
        let o = _mm256_loadu_ps(out.as_ptr().add(i));
        let x = _mm256_loadu_ps(v.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(wv, x, o));
        i += 8;
    }
    while i < n {
        out[i] += w * v[i];
        i += 1;
    }
}
