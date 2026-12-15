// Ceiling probe: pure maddubs+madd chain throughput on pre-unpacked data,
// single core. This is the irreducible per-token work in the q2_K kernel —
// the number that tells whether weight-side hoisting can help at all.
use tensorhive::quant;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn chain(q2: &[u8], q8: &[u8], iters: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut sumi = _mm256_setzero_si256();
    let mut acc = _mm256_setzero_ps();
    let nblk = q2.len() / 32;
    for _ in 0..iters {
        for b in 0..nblk / 4 {
            let w0 = _mm256_loadu_si256(q2.as_ptr().add(b * 128) as *const __m256i);
            let w1 = _mm256_loadu_si256(q2.as_ptr().add(b * 128 + 32) as *const __m256i);
            let w2 = _mm256_loadu_si256(q2.as_ptr().add(b * 128 + 64) as *const __m256i);
            let w3 = _mm256_loadu_si256(q2.as_ptr().add(b * 128 + 96) as *const __m256i);
            let a0 = _mm256_loadu_si256(q8.as_ptr().add(b * 128) as *const __m256i);
            let a1 = _mm256_loadu_si256(q8.as_ptr().add(b * 128 + 32) as *const __m256i);
            let a2 = _mm256_loadu_si256(q8.as_ptr().add(b * 128 + 64) as *const __m256i);
            let a3 = _mm256_loadu_si256(q8.as_ptr().add(b * 128 + 96) as *const __m256i);
            let p0 = _mm256_maddubs_epi16(w0, a0);
            let p1 = _mm256_maddubs_epi16(w1, a1);
            let p2 = _mm256_maddubs_epi16(w2, a2);
            let p3 = _mm256_maddubs_epi16(w3, a3);
            let s0 = _mm256_madd_epi16(p0, _mm256_set1_epi16(3));
            let s1 = _mm256_madd_epi16(p1, _mm256_set1_epi16(3));
            let s2 = _mm256_madd_epi16(p2, _mm256_set1_epi16(3));
            let s3 = _mm256_madd_epi16(p3, _mm256_set1_epi16(3));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)));
        }
        acc = _mm256_add_ps(acc, _mm256_cvtepi32_ps(sumi));
    }
    let mut tmp = [0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    tmp.iter().sum()
}

fn main() {
    // one superblock worth of weights: 64 bytes packed q2 -> use raw bytes as "pre-unpacked"
    let q2 = vec![7u8; 4096];
    let q8 = vec![3u8; 4096];
    let iters = 200000;
    let t0 = std::time::Instant::now();
    let r = unsafe { chain(&q2, &q8, iters) };
    let dt = t0.elapsed().as_secs_f64();
    // each iteration processes nblk/4 groups of 128 bytes weights = 128 values each maddubs lane-wise...
    // bytes read per iter per lane-pair: 4096 weights + 4096 act; MACs approx = 4096 int8 lanes * 2
    let macs = (iters * 4096 * 2) as f64;
    println!("pure madd chain: {:.1} GMAC/s/core r {r:.1}", macs / 1e9 / dt);
}
