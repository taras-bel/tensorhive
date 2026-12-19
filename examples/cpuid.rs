
use std::arch::asm;
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "avxvnniint8")]
unsafe fn test_asm_dpbusd() -> i32 {
    use std::arch::x86_64::*;
    let a = _mm256_set1_epi8(1);
    let b = _mm256_set1_epi8(2);
    let mut acc = _mm256_setzero_si256();
    unsafe {
        asm!(
            "vpdpbusd {acc}, {a}, {b}",
            acc = inout(ymm_reg) acc,
            a = in(ymm_reg) a,
            b = in(ymm_reg) b,
            options(pure, nomem, preserves_flags)
        );
    }
    let mut out = [0i32; 8];
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc);
    out[0]
}
fn main() {
    let v = unsafe { test_asm_dpbusd() };
    println!("asm dpbusd: {v} (expect 8)");
}
