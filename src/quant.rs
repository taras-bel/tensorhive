// quant.rs — GGML tensor types used by GGUF models.
//
// Only the classic block formats are implemented (F32/F16/Q4/Q5/Q8).
// K-quants/IQ-quants are rejected with a clear message instead of producing
// silent garbage.

use anyhow::{bail, Result};
use half::f16;

use crate::quant_iq_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
};

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q8_1: u32 = 9;
pub const GGML_TYPE_Q2_K: u32 = 10;
pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_Q8_K: u32 = 15;
pub const GGML_TYPE_IQ2_XXS: u32 = 16;
pub const GGML_TYPE_IQ2_XS: u32 = 17;
pub const GGML_TYPE_IQ3_XXS: u32 = 18;
pub const GGML_TYPE_IQ1_S: u32 = 19;
pub const GGML_TYPE_IQ4_NL: u32 = 20;
pub const GGML_TYPE_IQ3_S: u32 = 21;
pub const GGML_TYPE_IQ2_S: u32 = 22;
pub const GGML_TYPE_IQ4_XS: u32 = 23;
pub const GGML_TYPE_IQ1_M: u32 = 29;
pub const GGML_TYPE_BF16: u32 = 30;
pub const GGML_TYPE_TQ1_0: u32 = 34;
pub const GGML_TYPE_TQ2_0: u32 = 35;
pub const GGML_TYPE_Q2_0: u32 = 42;

pub fn needs_q8_requant(t: u32) -> bool {
    matches!(
        t,
        GGML_TYPE_IQ2_XXS
            | GGML_TYPE_IQ2_XS
            | GGML_TYPE_IQ3_XXS
            | GGML_TYPE_IQ1_S
            | GGML_TYPE_IQ4_NL
            | GGML_TYPE_IQ3_S
            | GGML_TYPE_IQ2_S
            | GGML_TYPE_IQ4_XS
            | GGML_TYPE_IQ1_M
            | GGML_TYPE_TQ1_0
            | GGML_TYPE_TQ2_0
            | GGML_TYPE_Q2_0
    )
}

pub fn type_name(t: u32) -> &'static str {
    match t {
        GGML_TYPE_F32 => "F32",
        GGML_TYPE_F16 => "F16",
        GGML_TYPE_Q4_0 => "Q4_0",
        GGML_TYPE_Q4_1 => "Q4_1",
        GGML_TYPE_Q5_0 => "Q5_0",
        GGML_TYPE_Q5_1 => "Q5_1",
        GGML_TYPE_Q8_0 => "Q8_0",
        GGML_TYPE_Q8_1 => "Q8_1",
        GGML_TYPE_Q2_K => "Q2_K",
        GGML_TYPE_Q3_K => "Q3_K",
        GGML_TYPE_Q4_K => "Q4_K",
        GGML_TYPE_Q5_K => "Q5_K",
        GGML_TYPE_Q6_K => "Q6_K",
        GGML_TYPE_Q8_K => "Q8_K",
        GGML_TYPE_IQ2_XXS => "IQ2_XXS",
        GGML_TYPE_IQ2_XS => "IQ2_XS",
        GGML_TYPE_IQ3_XXS => "IQ3_XXS",
        GGML_TYPE_IQ1_S => "IQ1_S",
        GGML_TYPE_IQ4_NL => "IQ4_NL",
        GGML_TYPE_IQ3_S => "IQ3_S",
        GGML_TYPE_IQ2_S => "IQ2_S",
        GGML_TYPE_IQ4_XS => "IQ4_XS",
        GGML_TYPE_IQ1_M => "IQ1_M",
        GGML_TYPE_BF16 => "BF16",
        GGML_TYPE_TQ1_0 => "TQ1_0",
        GGML_TYPE_TQ2_0 => "TQ2_0",
        GGML_TYPE_Q2_0 => "Q2_0",
        _ => "unsupported",
    }
}

pub fn block_size(t: u32) -> Option<usize> {
    Some(match t {
        GGML_TYPE_F32 | GGML_TYPE_F16 => 1,
        GGML_TYPE_Q4_0 | GGML_TYPE_Q4_1 | GGML_TYPE_Q5_0 | GGML_TYPE_Q5_1
        | GGML_TYPE_Q8_0 | GGML_TYPE_Q8_1 => 32,
        GGML_TYPE_Q2_K | GGML_TYPE_Q3_K | GGML_TYPE_Q4_K | GGML_TYPE_Q5_K
        | GGML_TYPE_Q6_K | GGML_TYPE_Q8_K | GGML_TYPE_IQ2_XXS | GGML_TYPE_IQ2_XS
        | GGML_TYPE_IQ3_XXS | GGML_TYPE_IQ1_S | GGML_TYPE_IQ3_S | GGML_TYPE_IQ2_S
        | GGML_TYPE_IQ1_M | GGML_TYPE_TQ1_0 | GGML_TYPE_TQ2_0 => 256,
        GGML_TYPE_Q2_0 => 64,
        GGML_TYPE_IQ4_NL => 32,
        GGML_TYPE_IQ4_XS => 256,
        GGML_TYPE_BF16 => 1,
        _ => return None,
    })
}

pub fn type_size(t: u32) -> Option<usize> {
    Some(match t {
        GGML_TYPE_F32 => 4,
        GGML_TYPE_F16 => 2,
        GGML_TYPE_Q4_0 => 18,
        GGML_TYPE_Q4_1 => 20,
        GGML_TYPE_Q5_0 => 22,
        GGML_TYPE_Q5_1 => 24,
        GGML_TYPE_Q8_0 => 34,
        GGML_TYPE_Q8_1 => 40,
        GGML_TYPE_Q2_K => 84,
        GGML_TYPE_Q3_K => 110,
        GGML_TYPE_Q4_K => 144,
        GGML_TYPE_Q5_K => 176,
        GGML_TYPE_Q6_K => 210,
        GGML_TYPE_Q8_K => 292,
        GGML_TYPE_IQ2_XXS => 66,
        GGML_TYPE_IQ2_XS => 74,
        GGML_TYPE_IQ3_XXS => 98,
        GGML_TYPE_IQ1_S => 50,
        GGML_TYPE_IQ3_S => 110,
        GGML_TYPE_IQ2_S => 82,
        GGML_TYPE_IQ1_M => 56,
        GGML_TYPE_IQ4_NL => 18,
        GGML_TYPE_IQ4_XS => 136,
        GGML_TYPE_BF16 => 2,
        GGML_TYPE_TQ1_0 => 54,
        GGML_TYPE_TQ2_0 => 66,
        GGML_TYPE_Q2_0 => 18,
        _ => return None,
    })
}

/// Bytes occupied by `n` values of type `t` (n must be a multiple of the
/// block size for block formats).
pub fn nbytes(t: u32, n: usize) -> Result<usize> {
    let bs = block_size(t).ok_or_else(|| anyhow::anyhow!("unsupported tensor type {t}"))?;
    if n % bs != 0 {
        bail!("value count {n} is not a multiple of block size {bs} for {}", type_name(t));
    }
    let ts = type_size(t).unwrap();
    (n / bs)
        .checked_mul(ts)
        .ok_or_else(|| anyhow::anyhow!("tensor byte size overflow"))
}

fn f16_at(b: &[u8], off: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

fn u16_at(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

const IQ1S_DELTA: f32 = 0.125;

#[inline]
fn sign_mask(v: u8, bit: usize) -> f32 {
    if v & (1u8 << bit) != 0 {
        -1.0
    } else {
        1.0
    }
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

fn dequant_block(t: u32, b: &[u8], out: &mut [f32]) {
    match t {
        GGML_TYPE_F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
            }
        }
        GGML_TYPE_F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f16_at(b, i * 2);
            }
        }
        GGML_TYPE_Q8_0 => {
            let d = f16_at(b, 0);
            for i in 0..32 {
                *out.get_mut(i).unwrap() = d * (b[2 + i] as i8) as f32;
            }
        }
        GGML_TYPE_Q8_1 => {
            let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            for i in 0..32 {
                *out.get_mut(i).unwrap() = d * (b[8 + i] as i8) as f32;
            }
        }
        GGML_TYPE_Q4_0 => {
            let d = f16_at(b, 0);
            let qs = &b[2..18];
            for j in 0..16 {
                out[j] = d * ((qs[j] & 0x0F) as f32 - 8.0);
                out[j + 16] = d * ((qs[j] >> 4) as f32 - 8.0);
            }
        }
        GGML_TYPE_Q4_1 => {
            let d = f16_at(b, 0);
            let m = f16_at(b, 2);
            let qs = &b[4..20];
            for j in 0..16 {
                out[j] = d * (qs[j] & 0x0F) as f32 + m;
                out[j + 16] = d * (qs[j] >> 4) as f32 + m;
            }
        }
        GGML_TYPE_Q5_0 => {
            let d = f16_at(b, 0);
            let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
            let qs = &b[6..22];
            for j in 0..16 {
                let lo = ((qs[j] & 0x0F) as u32) | (((qh >> j) & 1) << 4);
                let hi = ((qs[j] >> 4) as u32) | (((qh >> (j + 16)) & 1) << 4);
                out[j] = d * (lo as f32 - 16.0);
                out[j + 16] = d * (hi as f32 - 16.0);
            }
        }
        GGML_TYPE_Q5_1 => {
            let d = f16_at(b, 0);
            let m = f16_at(b, 2);
            let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            let qs = &b[8..24];
            for j in 0..16 {
                let lo = ((qs[j] & 0x0F) as u32) | (((qh >> j) & 1) << 4);
                let hi = ((qs[j] >> 4) as u32) | (((qh >> (j + 16)) & 1) << 4);
                out[j] = d * lo as f32 + m;
                out[j + 16] = d * hi as f32 + m;
            }
        }
        GGML_TYPE_Q2_K => {
            let d = f16_at(b, 80);
            let dmin = f16_at(b, 82);
            let scales = &b[0..16];
            let mut is = 0;
            for n in (0..256).step_by(128) {
                let q = &b[16 + n / 4..16 + n / 4 + 32];
                let mut shift = 0;
                let mut pos = n;
                for _j in 0..4 {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0xF) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for l in 0..16 {
                        out[pos + l] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                    }
                    pos += 16;
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0xF) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for l in 0..16 {
                        out[pos + l] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                    }
                    pos += 16;
                    shift += 2;
                }
            }
        }
        GGML_TYPE_Q3_K => {
            let d = f16_at(b, 108);
            let hmask = &b[0..32];
            let qs = &b[32..96];
            let scales_raw = &b[96..108];
            let mut sc = [0i32; 16];
            for j in 0..16 {
                let low = if j < 8 {
                    (scales_raw[j] & 0xF) as i32
                } else {
                    (scales_raw[j - 8] >> 4) as i32
                };
                let high = ((scales_raw[8 + j % 4] >> (2 * (j / 4))) & 3) as i32;
                sc[j] = (low | (high << 4)) - 32;
            }
            let mut is = 0;
            let mut m: u8 = 1;
            for n in (0..256).step_by(128) {
                let q = &qs[n / 4..n / 4 + 32];
                let mut shift = 0;
                let mut pos = n;
                for _j in 0..4 {
                    let dl = d * sc[is] as f32;
                    is += 1;
                    for l in 0..16 {
                        let v = ((q[l] >> shift) & 3) as i32
                            - if hmask[l] & m != 0 { 0 } else { 4 };
                        out[pos + l] = dl * v as f32;
                    }
                    pos += 16;
                    let dl = d * sc[is] as f32;
                    is += 1;
                    for l in 0..16 {
                        let v = ((q[l + 16] >> shift) & 3) as i32
                            - if hmask[l + 16] & m != 0 { 0 } else { 4 };
                        out[pos + l] = dl * v as f32;
                    }
                    pos += 16;
                    shift += 2;
                    m <<= 1;
                }
            }
        }
        GGML_TYPE_Q4_K => {
            let d = f16_at(b, 0);
            let min = f16_at(b, 2);
            let scales = &b[4..16];
            let qs = &b[16..144];
            let mut is = 0;
            for j in (0..256).step_by(64) {
                let q = &qs[j / 2..j / 2 + 32];
                let (sc1, m1) = scale_min_k4(is, scales);
                let (sc2, m2) = scale_min_k4(is + 1, scales);
                let d1 = d * sc1 as f32;
                let mm1 = min * m1 as f32;
                let d2 = d * sc2 as f32;
                let mm2 = min * m2 as f32;
                let mut pos = j;
                for l in 0..32 {
                    out[pos + l] = d1 * (q[l] & 0xF) as f32 - mm1;
                }
                pos += 32;
                for l in 0..32 {
                    out[pos + l] = d2 * (q[l] >> 4) as f32 - mm2;
                }
                is += 2;
            }
        }
        GGML_TYPE_Q5_K => {
            let d = f16_at(b, 0);
            let min = f16_at(b, 2);
            let scales = &b[4..16];
            let qh = &b[16..48];
            let qs = &b[48..176];
            let mut is = 0;
            let mut u1: u8 = 1;
            let mut u2: u8 = 2;
            for j in (0..256).step_by(64) {
                let q = &qs[j / 2..j / 2 + 32];
                let (sc1, m1) = scale_min_k4(is, scales);
                let (sc2, m2) = scale_min_k4(is + 1, scales);
                let d1 = d * sc1 as f32;
                let mm1 = min * m1 as f32;
                let d2 = d * sc2 as f32;
                let mm2 = min * m2 as f32;
                let mut pos = j;
                for l in 0..32 {
                    let qv = (q[l] & 0xF) as u8 + if qh[l] & u1 != 0 { 16 } else { 0 };
                    out[pos + l] = d1 * qv as f32 - mm1;
                }
                pos += 32;
                for l in 0..32 {
                    let qv = (q[l] >> 4) as u8 + if qh[l] & u2 != 0 { 16 } else { 0 };
                    out[pos + l] = d2 * qv as f32 - mm2;
                }
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        GGML_TYPE_Q6_K => {
            let d = f16_at(b, 208);
            let ql = &b[0..128];
            let qh = &b[128..192];
            let sc = &b[192..208];
            for n in (0..256).step_by(128) {
                let ql = &ql[n / 2..n / 2 + 64];
                let qh = &qh[n / 4..n / 4 + 32];
                let sc = &sc[n / 16..n / 16 + 8];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    out[n + l] = d * sc[is] as i8 as f32 * q1 as f32;
                    out[n + l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                    out[n + l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                    out[n + l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
                }
            }
        }
        GGML_TYPE_Q8_K => {
            let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            for i in 0..256 {
                out[i] = d * (b[4 + i] as i8) as f32;
            }
        }
        GGML_TYPE_IQ4_NL => {
            // llama.cpp kvalues_iq4nl: non-uniform 4-bit grid.
            const GRID: [i8; 16] = [
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
            ];
            let d = f16_at(b, 0);
            let qs = &b[2..18];
            for j in 0..16 {
                out[j] = d * GRID[(qs[j] & 0x0F) as usize] as f32;
                out[j + 16] = d * GRID[(qs[j] >> 4) as usize] as f32;
            }
        }
        GGML_TYPE_IQ4_XS => {
            // llama.cpp dequantize_row_iq4_xs: superblock of 256 values in
            // 8 sub-blocks of 32. fp16 super-scale, 6-bit sub-scales (low
            // nibble in scales_l, high 2 bits in scales_h), offset -32,
            // values from the shared non-linear 4-bit grid.
            const GRID: [i8; 16] = [
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
            ];
            let d = f16_at(b, 0);
            let scales_h = u16::from_le_bytes([b[2], b[3]]);
            let scales_l = &b[4..8];
            let qs = &b[8..136];
            for ib in 0..8 {
                let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32
                    | (((scales_h >> (2 * ib)) & 3) as i32) << 4;
                let dl = d * (ls - 32) as f32;
                let qrow = &qs[ib * 16..ib * 16 + 16];
                for j in 0..16 {
                    out[ib * 32 + j] = dl * GRID[(qrow[j] & 0x0F) as usize] as f32;
                    out[ib * 32 + j + 16] = dl * GRID[(qrow[j] >> 4) as usize] as f32;
                }
            }
        }
        GGML_TYPE_Q2_0 => {
            let d = f16_at(b, 0);
            let qs = &b[2..18];
            for j in 0..64 {
                let q = (qs[j / 4] >> ((j % 4) * 2)) & 3;
                out[j] = d * (q as i32 - 1) as f32;
            }
        }
        GGML_TYPE_IQ2_XXS => {
            let d = f16_at(b, 0);
            for ib32 in 0..8 {
                let q = &b[2 + ib32 * 8..2 + ib32 * 8 + 8];
                let aux32 = u32_at(q, 4);
                let db = d * (0.5 + (aux32 >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                    let grid = IQ2XXS_GRID[q[l] as usize].to_le_bytes();
                    for j in 0..8 {
                        out[ib32 * 32 + l * 8 + j] = db * grid[j] as f32 * sign_mask(signs, j);
                    }
                }
            }
        }
        GGML_TYPE_IQ2_XS => {
            let d = f16_at(b, 0);
            let scales = &b[66..74];
            for ib32 in 0..8 {
                let db0 = d * (0.5 + (scales[ib32] & 0x0f) as f32) * 0.25;
                let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
                let db = [db0, db1];
                for l in 0..4 {
                    let qoff = 2 + ib32 * 8 + l * 2;
                    let qv = u16_at(b, qoff);
                    let grid = IQ2XS_GRID[(qv & 511) as usize].to_le_bytes();
                    let signs = KSIGNS_IQ2XS[(qv >> 9) as usize];
                    let dl = db[l / 2];
                    for j in 0..8 {
                        out[ib32 * 32 + l * 8 + j] = dl * grid[j] as f32 * sign_mask(signs, j);
                    }
                }
            }
        }
        GGML_TYPE_IQ2_S => {
            let d = f16_at(b, 0);
            let qs = &b[2..34];
            let signs_qs = &b[34..66];
            let qh = &b[66..74];
            let scales = &b[74..82];
            for ib32 in 0..8 {
                let db0 = d * (0.5 + (scales[ib32] & 0x0f) as f32) * 0.25;
                let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
                let db = [db0, db1];
                for l in 0..4 {
                    let idx =
                        qs[ib32 * 4 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                    let grid = IQ2S_GRID[idx].to_le_bytes();
                    let signs = signs_qs[ib32 * 4 + l];
                    let dl = db[l / 2];
                    for j in 0..8 {
                        out[ib32 * 32 + l * 8 + j] = dl * grid[j] as f32 * sign_mask(signs, j);
                    }
                }
            }
        }
        GGML_TYPE_IQ3_XXS => {
            let d = f16_at(b, 0);
            for ib32 in 0..8 {
                let aux32 = u32_at(b, 2 + 64 + ib32 * 4);
                let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[b[2 + ib32 * 8 + 2 * l] as usize].to_le_bytes();
                    let g2 = IQ3XXS_GRID[b[2 + ib32 * 8 + 2 * l + 1] as usize].to_le_bytes();
                    for j in 0..4 {
                        out[ib32 * 32 + l * 8 + j] = db * g1[j] as f32 * sign_mask(signs, j);
                        out[ib32 * 32 + l * 8 + j + 4] =
                            db * g2[j] as f32 * sign_mask(signs, j + 4);
                    }
                }
            }
        }
        GGML_TYPE_IQ3_S => {
            let d = f16_at(b, 0);
            let qs = &b[2..66];
            let qh = &b[66..74];
            let signs = &b[74..106];
            let scales = &b[106..110];
            for ibpair in 0..4 {
                let ib32 = ibpair * 2;
                let db1 = d * (1 + 2 * (scales[ibpair] & 0x0f) as i32) as f32;
                let db2 = d * (1 + 2 * (scales[ibpair] >> 4) as i32) as f32;
                for half in 0..2 {
                    let ib = ib32 + half;
                    let db = if half == 0 { db1 } else { db2 };
                    let qhb = qh[ib] as usize;
                    let qsbase = ib * 8;
                    let sgbase = ib * 4;
                    for l in 0..4 {
                        let idx1 = qs[qsbase + 2 * l] as usize | ((qhb << (8 - 2 * l)) & 256);
                        let idx2 = qs[qsbase + 2 * l + 1] as usize | ((qhb << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[idx1].to_le_bytes();
                        let g2 = IQ3S_GRID[idx2].to_le_bytes();
                        let sg = signs[sgbase + l];
                        for j in 0..4 {
                            out[ib * 32 + l * 8 + j] = db * g1[j] as f32 * sign_mask(sg, j);
                            out[ib * 32 + l * 8 + j + 4] = db * g2[j] as f32 * sign_mask(sg, j + 4);
                        }
                    }
                }
            }
        }
        GGML_TYPE_IQ1_S => {
            let d = f16_at(b, 0);
            let qs = &b[2..34];
            let qh = &b[34..50];
            for ib in 0..8 {
                let qhv = u16_at(qh, ib * 2) as usize;
                let dl = d * (2 * ((qhv >> 12) & 7) + 1) as f32;
                let delta = if qhv & 0x8000 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                };
                for l in 0..4 {
                    let idx = qs[ib * 4 + l] as usize | (((qhv >> (3 * l)) & 7) << 8);
                    let grid = IQ1S_GRID[idx].to_le_bytes();
                    for j in 0..8 {
                        out[ib * 32 + l * 8 + j] = dl * ((grid[j] as i8) as f32 + delta);
                    }
                }
            }
        }
        GGML_TYPE_IQ1_M => {
            let qs = &b[0..32];
            let qh = &b[32..48];
            let scales = &b[48..56];
            let sc0 = u16_at(scales, 0) as u32;
            let sc1 = u16_at(scales, 2) as u32;
            let sc2 = u16_at(scales, 4) as u32;
            let sc3 = u16_at(scales, 6) as u32;
            let scale_bits =
                ((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000))
                    as u16;
            let d = f16::from_bits(scale_bits).to_f32();
            for ib in 0..8 {
                let scv = u16_at(scales, ib & !1) as usize;
                let shift = 6 * (ib % 2);
                let dl1 = d * (2 * ((scv >> shift) & 7) + 1) as f32;
                let dl2 = d * (2 * ((scv >> (shift + 3)) & 7) + 1) as f32;
                let qh0 = qh[ib * 2] as usize;
                let qh1 = qh[ib * 2 + 1] as usize;
                let idx = [
                    qs[ib * 4] as usize | ((qh0 << 8) & 0x700),
                    qs[ib * 4 + 1] as usize | ((qh0 << 4) & 0x700),
                    qs[ib * 4 + 2] as usize | ((qh1 << 8) & 0x700),
                    qs[ib * 4 + 3] as usize | ((qh1 << 4) & 0x700),
                ];
                let delta = [
                    if qh0 & 0x08 != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    },
                    if qh0 & 0x80 != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    },
                    if qh1 & 0x08 != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    },
                    if qh1 & 0x80 != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    },
                ];
                for l in 0..4 {
                    let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                    let dl = if l < 2 { dl1 } else { dl2 };
                    for j in 0..8 {
                        out[ib * 32 + l * 8 + j] = dl * ((grid[j] as i8) as f32 + delta[l]);
                    }
                }
            }
        }
        GGML_TYPE_TQ1_0 => {
            const POW3: [u8; 5] = [1, 3, 9, 27, 81];
            let d = f16_at(b, 52);
            let qs = &b[0..48];
            let qh = &b[48..52];
            let mut pos = 0usize;
            for j in (0..32).step_by(32) {
                for n in 0..5 {
                    for m in 0..32 {
                        let q = qs[j + m].wrapping_mul(POW3[n]);
                        let xi = ((q as u16 * 3) >> 8) as i32;
                        out[pos] = (xi - 1) as f32 * d;
                        pos += 1;
                    }
                }
            }
            for n in 0..5 {
                for m in 0..16 {
                    let q = qs[32 + m].wrapping_mul(POW3[n]);
                    let xi = ((q as u16 * 3) >> 8) as i32;
                    out[pos] = (xi - 1) as f32 * d;
                    pos += 1;
                }
            }
            for n in 0..4 {
                for j in 0..4 {
                    let q = qh[j].wrapping_mul(POW3[n]);
                    let xi = ((q as u16 * 3) >> 8) as i32;
                    out[pos] = (xi - 1) as f32 * d;
                    pos += 1;
                }
            }
        }
        GGML_TYPE_TQ2_0 => {
            let d = f16_at(b, 64);
            let qs = &b[0..64];
            let mut pos = 0usize;
            for j in (0..64).step_by(32) {
                for l in 0..4 {
                    for m in 0..32 {
                        let q = (qs[j + m] >> (l * 2)) & 3;
                        out[pos] = (q as i32 - 1) as f32 * d;
                        pos += 1;
                    }
                }
            }
        }
        GGML_TYPE_BF16 => {
            for (i, o) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]) as u32;
                *o = f32::from_bits(bits << 16);
            }
        }
        _ => {}
    }
}

/// Dequantize `n` values into `out` (which must have length n).
pub fn dequant(t: u32, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    let bs = block_size(t).ok_or_else(|| anyhow::anyhow!("unsupported tensor type {t}"))?;
    let ts = type_size(t).unwrap();
    if out.len() % bs != 0 {
        bail!("output length is not a multiple of the block size");
    }
    let need = out.len() / bs * ts;
    if bytes.len() < need {
        bail!("tensor data is truncated ({} < {})", bytes.len(), need);
    }
    let mut block = vec![0f32; bs];
    for (bi, chunk) in out.chunks_mut(bs).enumerate() {
        let src = &bytes[bi * ts..(bi + 1) * ts];
        dequant_block(t, src, &mut block[..bs]);
        chunk.copy_from_slice(&block[..bs]);
    }
    Ok(())
}

/// Requantize a matrix row-major from any dequantizable type into Q8_0 rows.
/// Used to lift IQ4_XS expert matrices into a format the device gemv kernels
/// cover; conversion happens once per expert inside the upload workers.
/// `cols` is the row length in values; input is rows*cols values in `src`.
pub fn requant_to_q8_0(src_dtype: u32, src: &[u8], cols: usize) -> Result<Vec<u8>> {
    let bs = block_size(src_dtype).ok_or_else(|| anyhow::anyhow!("bad type"))?;
    let ts = type_size(src_dtype).unwrap();
    if cols % bs != 0 || cols % 32 != 0 {
        bail!("cols {cols} not a multiple of block size");
    }
    let row_src_bytes = cols / bs * ts;
    if src.len() % row_src_bytes != 0 {
        bail!("src len {} not a multiple of row bytes {row_src_bytes}", src.len());
    }
    let rows = src.len() / row_src_bytes;
    let row_out_bytes = cols / 32 * 34;
    let mut out = vec![0u8; rows * row_out_bytes];
    // Rows are independent: parallel conversion. Upload workers otherwise
    // spend tens of milliseconds per expert piece on a single core.
    use rayon::prelude::*;
    out.par_chunks_mut(row_out_bytes)
        .enumerate()
        .try_for_each(|(r, dst)| -> Result<()> {
            let mut f32buf = vec![0f32; cols];
            dequant(src_dtype, &src[r * row_src_bytes..(r + 1) * row_src_bytes], &mut f32buf)?;
            for (bi, chunk) in f32buf.chunks(32).enumerate() {
                let mut amax = 0f32;
                for &v in chunk {
                    amax = amax.max(v.abs());
                }
                let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                let inv = 1.0 / d;
                let hb = half::f16::from_f32(d).to_bits().to_le_bytes();
                dst[bi * 34] = hb[0];
                dst[bi * 34 + 1] = hb[1];
                for (j, &v) in chunk.iter().enumerate() {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i32;
                    dst[bi * 34 + 2 + j] = q as i8 as u8;
                }
            }
            Ok(())
        })?;
    Ok(out)
}

/// Quantized activation vector for the integer dot path.
///
/// The activation is quantized once per matvec and reused for every row, which
/// is where the CPU win comes from: the old path dequantized each weight block
/// to f32 and then did a float dot.
pub struct Q8Act {
    /// Per-32-block scale.
    pub d: Vec<f32>,
    /// Quantized values, 32 per block.
    pub qs: Vec<i8>,
    /// Sum of `qs` per block (needed for the min/zero-point terms).
    pub sum: Vec<i32>,
    /// Sum of `qs` per 16-value half-block (Q2_K min terms). Precomputed once
    /// per activation instead of inside every row's inner loop.
    pub sum16: Vec<i32>,
}

/// Q8_K-format activation: one fp scale per 256-value superblock, matching
/// ggml's block_q8_K. The single scale per superblock is what allows the
/// K-quant dot kernels to accumulate the integer products across the whole
/// superblock and touch floating point once per 256 values instead of once
/// per 32 — most of the inner loop then runs in the integer pipe.
pub struct Q8ActK {
    /// Per-superblock scale (signed, following ggml's -127/max convention).
    pub d: Vec<f32>,
    /// Quantized values, 256 contiguous per superblock.
    pub qs: Vec<i8>,
    /// Sum of `qs` per 16-value group, 16 per superblock.
    pub bsums: Vec<i16>,
}

/// Quantize into Q8_K superblocks; x.len() must be a multiple of 256.
pub fn quantize_act_k256(x: &[f32]) -> Q8ActK {
    let nb = x.len() / 256;
    let mut d = Vec::with_capacity(nb);
    let mut qs = vec![0i8; nb * 256];
    let mut bsums = vec![0i16; nb * 16];
    for b in 0..nb {
        let src = &x[b * 256..(b + 1) * 256];
        let mut max = 0f32;
        let mut amax = 0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
                max = v;
            }
        }
        if amax == 0.0 {
            d.push(0.0);
            continue;
        }
        let iscale = -127.0 / max;
        for j in 0..256 {
            let v = (iscale * src[j]).round() as i32;
            qs[b * 256 + j] = v.min(127) as i8;
        }
        for g in 0..16 {
            let mut s = 0i32;
            for ii in 0..16 {
                s += qs[b * 256 + g * 16 + ii] as i32;
            }
            bsums[b * 16 + g] = s as i16;
        }
        d.push(1.0 / iscale);
    }
    Q8ActK { d, qs, bsums }
}

/// Quantize an f32 activation vector into 32-value Q8 blocks.
pub fn quantize_act(x: &[f32]) -> Q8Act {
    let nblocks = x.len() / 32;
    let mut d = Vec::with_capacity(nblocks);
    let mut qs = vec![0i8; nblocks * 32];
    let mut sum = Vec::with_capacity(nblocks);
    let mut sum16 = Vec::with_capacity(nblocks * 2);
    for b in 0..nblocks {
        let src = &x[b * 32..(b + 1) * 32];
        let mx = src.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        let mut acc = 0i32;
        let mut acc16 = [0i32; 2];
        for i in 0..32 {
            let q = (src[i] / scale).round().clamp(-127.0, 127.0) as i8;
            qs[b * 32 + i] = q;
            acc += q as i32;
            acc16[i / 16] += q as i32;
        }
        d.push(scale);
        sum.push(acc);
        sum16.extend_from_slice(&acc16);
    }
    Q8Act { d, qs, sum, sum16 }
}

/// Whether an integer dot path exists for this tensor type.
pub fn has_int_path(t: u32) -> bool {
    // Cached for the same reason as dot_q8: env lookups lock globally.
    static FLOAT_MATVEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FLOAT_MATVEC.get_or_init(|| std::env::var_os("TENSORHIVE_FLOAT_MATVEC").is_some()) {
        return false;
    }
    matches!(
        t,
        GGML_TYPE_Q4_0 | GGML_TYPE_Q8_0 | GGML_TYPE_Q4_K | GGML_TYPE_Q5_K | GGML_TYPE_Q6_K
        | GGML_TYPE_Q2_K | GGML_TYPE_Q3_K
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum_epi32(p32: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(p32);
    let hi = _mm256_extracti128_si256(p32, 1);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b00_01_00_01));
    _mm_cvtsi128_si32(s)
}

/// Horizontal sum of eight f32 lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

/// Horizontal sum of four i32 lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum128_epi32(v: std::arch::x86_64::__m128i) -> i32 {
    use std::arch::x86_64::*;
    let s = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b00_01_00_01));
    _mm_cvtsi128_si32(s)
}

/// Sum of 32 products of unsigned weight bytes and signed activation values.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn dot32_u8_i8(w: &[u8], q8: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let wv = _mm256_loadu_si256(w.as_ptr() as *const __m256i);
    let qv = _mm256_loadu_si256(q8.as_ptr() as *const __m256i);
    let p16 = _mm256_maddubs_epi16(wv, qv);
    hsum_epi32(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)))
}

/// Signed variant for Q8_0 weights.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn dot32_i8_i8(w: &[i8], q8: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let wv = _mm256_loadu_si256(w.as_ptr() as *const __m256i);
    let qv = _mm256_loadu_si256(q8.as_ptr() as *const __m256i);
    let aw = _mm256_sign_epi8(wv, wv);
    let sq = _mm256_sign_epi8(qv, wv);
    let p16 = _mm256_maddubs_epi16(aw, sq);
    hsum_epi32(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)))
}

/// Sum of 16 products of unsigned weight bytes and signed activation values.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn dot16_u8_i8(w: &[u8], q8: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let wv = _mm_loadu_si128(w.as_ptr() as *const __m128i);
    let qv = _mm_loadu_si128(q8.as_ptr() as *const __m128i);
    let p16 = _mm_maddubs_epi16(wv, qv);
    let p32 = _mm_madd_epi16(p16, _mm_set1_epi16(1));
    let s = _mm_add_epi32(p32, _mm_shuffle_epi32(p32, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b00_01_00_01));
    _mm_cvtsi128_si32(s)
}

/// Sum of 16 signed activation values.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn sum16_i8(q8: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let qv = _mm_loadu_si128(q8.as_ptr() as *const __m128i);
    let p16 = _mm_maddubs_epi16(_mm_set1_epi8(1), qv);
    let p32 = _mm_madd_epi16(p16, _mm_set1_epi16(1));
    let s = _mm_add_epi32(p32, _mm_shuffle_epi32(p32, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b00_01_00_01));
    _mm_cvtsi128_si32(s)
}

/// Expand 32 packed nibble bytes, taking the low or high nibble of each.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn unpack32(qs: &[u8], high: bool) -> [u8; 32] {
    use std::arch::x86_64::*;
    let a = _mm256_loadu_si256(qs.as_ptr() as *const __m256i);
    let mask = _mm256_set1_epi8(0x0F);
    let v = if high {
        _mm256_and_si256(_mm256_srli_epi16(a, 4), mask)
    } else {
        _mm256_and_si256(a, mask)
    };
    let mut out = [0u8; 32];
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, v);
    out
}

/// Integer dot product of one quantized row with the Q8 activation.
///
/// Mirrors the dequantization in `dot_buf`; only the arithmetic differs
/// (integer multiply-accumulate instead of f32 conversion).
pub fn dot_q8(t: u32, bytes: &[u8], act: &Q8Act) -> Result<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        // The env override is cached: reading the environment takes a global
        // lock on some platforms, and this function runs once per matrix row
        // on every worker thread — an uncached lookup measured as a total
        // convoy (parallel throughput below single-threaded).
        static USE_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_avx2 = *USE_AVX2.get_or_init(|| {
            std::env::var_os("TENSORHIVE_SCALAR_Q8").is_none() && std::is_x86_feature_detected!("avx2")
        });
        if use_avx2 {
            // SAFETY: the AVX2 feature was detected at initialization.
            return unsafe { dot_q8_avx2(t, bytes, act) };
        }
    }
    dot_q8_scalar(t, bytes, act)
}

fn dot_q8_scalar(t: u32, bytes: &[u8], act: &Q8Act) -> Result<f32> {
    let bs = block_size(t).ok_or_else(|| anyhow::anyhow!("unsupported tensor type {t}"))?;
    let ts = type_size(t).unwrap();
    let mut block = vec![0f32; bs];
    let mut sum = 0f64;
    let per_block = (bs / 32).max(1);
    for (bi, chunk) in act.qs.chunks(bs).enumerate() {
        let src = &bytes[bi * ts..(bi + 1) * ts];
        dequant_block(t, src, &mut block[..bs]);
        for i in 0..bs {
            // Q8 activation scales are per 32 values, even inside 256-value K blocks.
            let d = act.d[bi * per_block + i / 32];
            sum += block[i] as f64 * chunk[i] as f64 * d as f64;
        }
    }
    Ok(sum as f32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q8_avx2(t: u32, bytes: &[u8], act: &Q8Act) -> Result<f32> {
    let mut acc = 0f64;
    match t {
        GGML_TYPE_Q4_0 => {
            if act.qs.len() < (bytes.len() / 18) * 32 {
                return dot_q8_scalar(t, bytes, act);
            }
            for (bi, blk) in bytes.chunks_exact(18).enumerate() {
                let d = f16_at(blk, 0);
                let lo = unpack32(&blk[2..18], false);
                let hi = unpack32(&blk[2..18], true);
                let q8 = &act.qs[bi * 32..bi * 32 + 32];
                // Values 0..16 are the low nibbles, 16..32 the high nibbles.
                let mut w = [0u8; 32];
                w[..16].copy_from_slice(&lo[..16]);
                w[16..].copy_from_slice(&hi[..16]);
                let ip = dot32_u8_i8(&w, q8);
                acc += d as f64 * act.d[bi] as f64 * (ip - 8 * act.sum[bi]) as f64;
            }
        }
        GGML_TYPE_Q8_0 => {
            if act.qs.len() < (bytes.len() / 34) * 32 {
                return dot_q8_scalar(t, bytes, act);
            }
            for (bi, blk) in bytes.chunks_exact(34).enumerate() {
                let d = f16_at(blk, 0);
                let w: &[i8] = std::slice::from_raw_parts(blk[2..34].as_ptr() as *const i8, 32);
                let q8 = &act.qs[bi * 32..bi * 32 + 32];
                acc += d as f64 * act.d[bi] as f64 * dot32_i8_i8(w, q8) as f64;
            }
        }
        GGML_TYPE_Q3_K => {
            // 110 bytes per 256 values: hmask[32] | qs[64] | scales[12] | d f16.
            // Same positional layout as Q2_K; values are 2-bit plus a sign bit
            // in hmask: v = q2 + 4*bit - 4, so the maddubs input is the unsigned
            // u = q2 + 4*bit in 0..7 and the uniform -4 bias corrects through
            // the per-32 activation sums. Scales are signed (offset -32).
            if act.qs.len() < (bytes.len() / 110) * 256 {
                return dot_q8_scalar(t, bytes, act);
            }
            use std::arch::x86_64::*;
            let m3 = _mm256_set1_epi8(0x03);
            let four = _mm256_set1_epi8(4);
            for (bi, blk) in bytes.chunks_exact(110).enumerate() {
                let d = f16_at(blk, 108) as f64;
                let hm = &blk[0..32];
                let qs = &blk[32..96];
                let scales_raw = &blk[96..108];
                let mut sc = [0i32; 16];
                for j in 0..16 {
                    let low = if j < 8 {
                        (scales_raw[j] & 0xF) as i32
                    } else {
                        (scales_raw[j - 8] >> 4) as i32
                    };
                    let high = ((scales_raw[8 + j % 4] >> (2 * (j / 4))) & 3) as i32;
                    sc[j] = (low | (high << 4)) - 32;
                }
                let raw0 = _mm256_loadu_si256(qs[0..32].as_ptr() as *const __m256i);
                let raw1 = _mm256_loadu_si256(qs[32..64].as_ptr() as *const __m256i);
                let mut vacc = _mm256_setzero_ps();
                let mut corr = 0f64;
                for c in 0..8usize {
                    let h = c / 4;
                    let it = c % 4;
                    let shift = 2 * it as i32;
                    let raw = if h == 0 { raw0 } else { raw1 };
                    let w2 = match shift {
                        0 => raw,
                        2 => _mm256_srli_epi16(raw, 2),
                        4 => _mm256_srli_epi16(raw, 4),
                        _ => _mm256_srli_epi16(raw, 6),
                    };
                    let w2 = _mm256_and_si256(w2, m3);
                    // hmask byte index: positions within the 32-byte group map
                    // directly; the bit tested is `it` within the half, offset
                    // by 4 per half (m doubles per iteration across both halves
                    // in the scalar reference).
                    let mbit = _mm256_set1_epi8((1u8 << (it + 4 * h)) as i8);
                    // The same 32 hmask bytes serve both halves; only the
                    // tested bit differs (it + 4*h).
                    let hmv = _mm256_loadu_si256(hm[0..32].as_ptr() as *const __m256i);
                    let tst = _mm256_and_si256(hmv, mbit);
                    let is_clear = _mm256_cmpeq_epi8(tst, _mm256_setzero_si256());
                    let add4 = _mm256_andnot_si256(is_clear, four);
                    let w = _mm256_add_epi8(w2, add4);
                    let q8 = &act.qs[bi * 256 + c * 32..bi * 256 + c * 32 + 32];
                    let qv = _mm256_loadu_si256(q8.as_ptr() as *const __m256i);
                    let p16 = _mm256_maddubs_epi16(w, qv);
                    let p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
                    // Two 16-value groups per chunk: scales 2c and 2c+1, same
                    // 128-bit lane split as Q2_K.
                    let sc0 = sc[2 * c] as f32;
                    let sc1 = sc[2 * c + 1] as f32;
                    let dx = act.d[bi * 8 + c] as f64;
                    let scv = _mm256_insertf128_ps(
                        _mm256_castps128_ps256(_mm_set1_ps(sc0)),
                        _mm_set1_ps(sc1),
                        1,
                    );
                    let scf = _mm256_mul_ps(scv, _mm256_set1_ps((d * dx) as f32));
                    let pf = _mm256_cvtepi32_ps(p32);
                    vacc = _mm256_fmadd_ps(pf, scf, vacc);
                    // Uniform -4 bias correction per 16-value group.
                    corr -= 4.0 * d * dx
                        * (sc0 as f64 * act.sum16[bi * 16 + 2 * c] as f64
                            + sc1 as f64 * act.sum16[bi * 16 + 2 * c + 1] as f64);
                }
                acc += hsum_ps(vacc) as f64 + corr;
            }
        }
        GGML_TYPE_Q4_K => {
            if act.qs.len() < (bytes.len() / 144) * 256 {
                return dot_q8_scalar(t, bytes, act);
            }
            use std::arch::x86_64::*;
            let m4mask = _mm256_set1_epi8(0x0F);
            for (bi, blk) in bytes.chunks_exact(144).enumerate() {
                let d = f16_at(blk, 0) as f64;
                let mn = f16_at(blk, 2) as f64;
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                // Integer accumulation of scale*dot per 4-position lane; the
                // horizontal reduction happens once per block. Lane values are
                // bounded by 4*15*127*63*8 = 3.8M, far inside i32.
                let mut vacc = _mm256_setzero_ps();
                let mut corr = 0f64;
                for pair in 0..4usize {
                    let v = _mm256_loadu_si256(qs[pair * 32..pair * 32 + 32].as_ptr() as *const __m256i);
                    let wlo = _mm256_and_si256(v, m4mask);
                    let whi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4mask);
                    for (w, s) in [(wlo, 2 * pair), (whi, 2 * pair + 1)] {
                        let q8 = &act.qs[bi * 256 + s * 32..bi * 256 + s * 32 + 32];
                        let qv = _mm256_loadu_si256(q8.as_ptr() as *const __m256i);
                        let p16 = _mm256_maddubs_epi16(w, qv);
                        let p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
                        let (sc, m) = scale_min_k4(s, scales);
                        let dx = act.d[bi * 8 + s] as f64;
                        // Mixed accumulation: integer dot scaled in fp, but the
                        // horizontal sum deferred by accumulating lane-wise in
                        // fp via cvt - values are exact in f32 (< 2^24).
                        let scf = _mm256_set1_ps((d * dx * sc as f64) as f32);
                        let pf = _mm256_cvtepi32_ps(p32);
                        vacc = _mm256_fmadd_ps(pf, scf, vacc);
                        corr -= mn * m as f64 * dx * act.sum[bi * 8 + s] as f64;
                    }
                }
                acc += hsum_ps(vacc) as f64 + corr;
            }
        }
        GGML_TYPE_Q5_K => {
            let ts = 176;
            if act.qs.len() < (bytes.len() / ts) * 256 {
                return dot_q8_scalar(t, bytes, act);
            }
            for (bi, blk) in bytes.chunks_exact(ts).enumerate() {
                let d = f16_at(blk, 0);
                let mn = f16_at(blk, 2);
                let scales = &blk[4..16];
                let qh = if t == GGML_TYPE_Q5_K { Some(&blk[16..48]) } else { None };
                let qs = if t == GGML_TYPE_Q5_K { &blk[48..176] } else { &blk[16..144] };
                for s in 0..8 {
                    let dx = act.d[bi * 8 + s];
                    let (sc, m) = scale_min_k4(s, scales);
                    let mut w = unpack32(&qs[(s >> 1) * 32..(s >> 1) * 32 + 32], s & 1 == 1);
                    if let Some(qh) = qh {
                        let bit = 1u8 << s;
                        for (l, wv) in w.iter_mut().enumerate() {
                            if qh[l] & bit != 0 {
                                *wv += 16;
                            }
                        }
                    }
                    let q8 = &act.qs[bi * 256 + s * 32..bi * 256 + s * 32 + 32];
                    let sx = act.sum[bi * 256 / 32 + s];
                    let ip = dot32_u8_i8(&w, q8);
                    acc += (d as f64 * sc as f64 * dx as f64) * ip as f64
                        - (mn as f64 * m as f64 * dx as f64) * sx as f64;
                }
            }
        }
        GGML_TYPE_Q6_K => {
            if act.qs.len() < (bytes.len() / 210) * 256 {
                return dot_q8_scalar(t, bytes, act);
            }
            use std::arch::x86_64::*;
            let m4 = _mm256_set1_epi8(0x0F);
            let m3 = _mm256_set1_epi8(0x03);
            let one16 = _mm256_set1_epi16(1);
            for (bi, blk) in bytes.chunks_exact(210).enumerate() {
                let d = f16_at(blk, 208);
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc: &[i8] =
                    std::slice::from_raw_parts(blk[192..208].as_ptr() as *const i8, 16);
                let q8 = &act.qs[bi * 256..bi * 256 + 256];
                // vectorized scale application: lanes 0..3 of the madd
                // accumulator cover bytes 0..15 (scale s0), lanes 4..7 cover
                // bytes 16..31 (scale s1). Values are exact in f32 — multiply
                // by the per-lane scale vector and defer the horizontal sum
                let mut vacc = _mm256_setzero_ps();
                let mut corr = 0f64;
                for n in (0..256).step_by(128) {
                    let qlo0 = _mm256_loadu_si256(ql[n / 2..].as_ptr() as *const __m256i);
                    let qlo1 = _mm256_loadu_si256(ql[n / 2 + 32..].as_ptr() as *const __m256i);
                    let qhi = _mm256_loadu_si256(qh[n / 4..].as_ptr() as *const __m256i);
                    let lo0 = _mm256_and_si256(qlo0, m4);
                    let lo1 = _mm256_and_si256(qlo1, m4);
                    let hi0 = _mm256_and_si256(_mm256_srli_epi16(qlo0, 4), m4);
                    let hi1 = _mm256_and_si256(_mm256_srli_epi16(qlo1, 4), m4);
                    let h0 = _mm256_slli_epi16(_mm256_and_si256(qhi, m3), 4);
                    let h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhi, 2), m3), 4);
                    let h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhi, 4), m3), 4);
                    let h3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhi, 6), m3), 4);
                    let w0 = _mm256_or_si256(lo0, h0);
                    let w1 = _mm256_or_si256(lo1, h1);
                    let w2 = _mm256_or_si256(hi0, h2);
                    let w3 = _mm256_or_si256(hi1, h3);
                    let ws = [w0, w1, w2, w3];
                    for g in 0..4usize {
                        let base = n + g * 32;
                        let q8g = _mm256_loadu_si256(q8[base..].as_ptr() as *const __m256i);
                        let p16 = _mm256_maddubs_epi16(ws[g], q8g);
                        let p32 = _mm256_madd_epi16(p16, one16);
                        let s0 = sc[n / 16 + 2 * g] as i32;
                        let s1 = sc[n / 16 + 2 * g + 1] as i32;
                        let sv = _mm256_cvtepi32_ps(_mm256_setr_epi32(s0, s0, s0, s0, s1, s1, s1, s1));
                        let pf = _mm256_cvtepi32_ps(p32);
                        let dxg = act.d[bi * 8 + n / 32 + g];
                        let scf = _mm256_set1_ps((d * dxg) as f32);
                        vacc = _mm256_fmadd_ps(_mm256_mul_ps(pf, sv), scf, vacc);
                        // bias correction: stored weights are value+32, so the
                        // maddubs dot overcounts by 32*sum(q8) per scale group
                        let qsum0 = sum16_i8(&q8[base..base + 16]) as i32;
                        let qsum1 = sum16_i8(&q8[base + 16..base + 32]) as i32;
                        corr -= d as f64 * dxg as f64 * 32.0 * (s0 * qsum0 + s1 * qsum1) as f64;
                    }
                }
                let accf = hsum_ps(vacc) as f64 + corr;
                acc += accf;
            }
        }
        GGML_TYPE_Q2_K => {
            // 84 bytes per 256 values: scales[16] | qs[64] | d f16 | dmin f16.
            // Positions 0..127 come from qs[0..32], positions 128..255 from
            // qs[32..64]; each 32-byte half is reused at shifts 0/2/4/6. Group
            // j (16 values at pos 16j) takes scales[j]; chunk c (32 activations)
            // aligns with groups 2c/2c+1, which share one shift and 32
            // contiguous quant bytes - and the group split is exactly the
            // 128-bit lane split after madd.
            if act.qs.len() < (bytes.len() / 84) * 256 {
                return dot_q8_scalar(t, bytes, act);
            }
            use std::arch::x86_64::*;
            let m3 = _mm256_set1_epi8(0x03);
            for (bi, blk) in bytes.chunks_exact(84).enumerate() {
                let d = f16_at(blk, 80) as f64;
                let dmin = f16_at(blk, 82) as f64;
                let scales = &blk[0..16];
                let q8 = &act.qs[bi * 256..bi * 256 + 256];
                // Lane-wise fp accumulation: the scale vector carries group 2c's
                // scale in the low 128 lanes and group 2c+1's in the high lanes,
                // so the horizontal reduction happens once per block.
                let mut vacc = _mm256_setzero_ps();
                let mut corr = 0f64;
                let raw0 = _mm256_loadu_si256(blk[16..48].as_ptr() as *const __m256i);
                let raw1 = _mm256_loadu_si256(blk[48..80].as_ptr() as *const __m256i);
                for c in 0..8usize {
                    let h = c / 4;
                    let shift = 2 * (c % 4) as i32;
                    let raw = if h == 0 { raw0 } else { raw1 };
                    let w = match shift {
                        0 => raw,
                        2 => _mm256_srli_epi16(raw, 2),
                        4 => _mm256_srli_epi16(raw, 4),
                        _ => _mm256_srli_epi16(raw, 6),
                    };
                    let w = _mm256_and_si256(w, m3);
                    let q8c = &q8[c * 32..c * 32 + 32];
                    let qv = _mm256_loadu_si256(q8c.as_ptr() as *const __m256i);
                    let p16 = _mm256_maddubs_epi16(w, qv);
                    let p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
                    let sc0 = (scales[2 * c] & 0xF) as f32;
                    let m0 = (scales[2 * c] >> 4) as i32;
                    let sc1 = (scales[2 * c + 1] & 0xF) as f32;
                    let m1 = (scales[2 * c + 1] >> 4) as i32;
                    let dx = act.d[bi * 8 + c] as f64;
                    let scv = _mm256_insertf128_ps(
                        _mm256_castps128_ps256(_mm_set1_ps(sc0)),
                        _mm_set1_ps(sc1),
                        1,
                    );
                    let scf = _mm256_mul_ps(scv, _mm256_set1_ps((d * dx) as f32));
                    let pf = _mm256_cvtepi32_ps(p32);
                    vacc = _mm256_fmadd_ps(pf, scf, vacc);
                    corr -= dmin * dx
                        * (m0 as f64 * act.sum16[bi * 16 + 2 * c] as f64
                            + m1 as f64 * act.sum16[bi * 16 + 2 * c + 1] as f64);
                }
                acc += hsum_ps(vacc) as f64 + corr;
            }
        }
        _ => return dot_q8_scalar(t, bytes, act),
    }
    Ok(acc as f32)
}


// ---------------------------------------------------------------------------
// Fast K-quant x Q8ActK dots (decode-CPU-path). llama.cpp/stride-style integer
// kernels: scales applied in integer domain, fp touched once per superblock.
// ---------------------------------------------------------------------------

/// q4_K row x Q8ActK activation, AVX2+VNNI. bytes = one row (K/256 * 144).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4k_q8k_vnni_impl(bytes: &[u8], act: &Q8ActK) -> f32 {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(0x0F);
    let mut accf = 0f32;
    for (bi, blk) in bytes.chunks_exact(144).enumerate() {
        let d = act.d[bi] * f16_at(blk, 0);
        let dmn = act.d[bi] * f16_at(blk, 2);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut sc = [0i32; 8];
        let mut mn = [0i32; 8];
        for j in 0..8 {
            let (s, m) = scale_min_k4(j, scales);
            sc[j] = s as i32;
            mn[j] = m as i32;
        }
        let q8 = act.qs.as_ptr().add(bi * 256);
        let mut sumi = _mm256_setzero_si256();
        for pair in 0..4usize {
            let v = _mm256_loadu_si256(qs[pair * 32..].as_ptr() as *const __m256i);
            let wlo = _mm256_and_si256(v, m4);
            let whi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            let qa = _mm256_loadu_si256(q8.add(pair * 64) as *const __m256i);
            let qb = _mm256_loadu_si256(q8.add(pair * 64 + 32) as *const __m256i);
            // maddubs: u8 weights x i8 acts -> i16 pairs (no saturation: <= 2*15*127)
            let plo16 = _mm256_maddubs_epi16(wlo, qa);
            let phi16 = _mm256_maddubs_epi16(whi, qb);
            // scale in integer domain: madd pairs x broadcast scale -> i32
            let plo32 = _mm256_madd_epi16(plo16, _mm256_set1_epi16(sc[2 * pair] as i16));
            let phi32 = _mm256_madd_epi16(phi16, _mm256_set1_epi16(sc[2 * pair + 1] as i16));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(plo32, phi32));
        }
        let mut corr = 0i32;
        for g in 0..8 {
            corr += mn[g] * (act.bsums[bi * 16 + 2 * g] as i32 + act.bsums[bi * 16 + 2 * g + 1] as i32);
        }
        accf += d * hsum_epi32(sumi) as f32 - dmn * corr as f32;
    }
    accf
}

/// q4_K x Q8ActK dispatch with feature detection.
#[cfg(target_arch = "x86_64")]
pub fn dot_q4k_q8k(bytes: &[u8], act: &Q8ActK) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        static VNNI: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let vnni = *VNNI.get_or_init(|| {
            std::is_x86_feature_detected!("avx2")
        });
        if vnni {
            return unsafe { dot_q4k_q8k_vnni_impl(bytes, act) };
        }
    }
    dot_q4k_q8k_fallback(bytes, act)
}

#[cfg(not(target_arch = "x86_64"))]
pub fn dot_q4k_q8k(bytes: &[u8], act: &Q8ActK) -> f32 {
    dot_q4k_q8k_fallback(bytes, act)
}

/// Test hook: (vnni, fallback) pair for validation benches.
pub fn dot_q4k_q8k_pubtest(bytes: &[u8], act: &Q8ActK) -> f32 {
    dot_q4k_q8k(bytes, act)
}

// ---- q6_K x Q8ActK: values (v-32) stored as unsigned 0..63, bias via bsums
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q6k_q8k_avx2_impl(bytes: &[u8], act: &Q8ActK) -> f32 {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(0x0F);
    let m3 = _mm256_set1_epi8(0x03);
    let mut accf = 0f32;
    for (bi, blk) in bytes.chunks_exact(210).enumerate() {
        let d = act.d[bi] * f16_at(blk, 208);
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc: &[i8] = std::slice::from_raw_parts(blk[192..208].as_ptr() as *const i8, 16);
        let q8 = act.qs.as_ptr().add(bi * 256);
        let mut sumi = _mm256_setzero_si256();
        let mut corr = 0i32;
        for n in (0..256usize).step_by(128) {
            let qlo0 = _mm256_loadu_si256(ql[n / 2..].as_ptr() as *const __m256i);
            let qlo1 = _mm256_loadu_si256(ql[n / 2 + 32..].as_ptr() as *const __m256i);
            let qhi = _mm256_loadu_si256(qh[n / 4..].as_ptr() as *const __m256i);
            let lo0 = _mm256_and_si256(qlo0, m4);
            let lo1 = _mm256_and_si256(qlo1, m4);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(qlo0, 4), m4);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16(qlo1, 4), m4);
            let h0 = _mm256_slli_epi16(_mm256_and_si256(qhi, m3), 4);
            let h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhi, 2), m3), 4);
            let h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhi, 4), m3), 4);
            let h3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhi, 6), m3), 4);
            let ws = [
                _mm256_or_si256(lo0, h0),
                _mm256_or_si256(lo1, h1),
                _mm256_or_si256(hi0, h2),
                _mm256_or_si256(hi1, h3),
            ];
            for g in 0..4usize {
                let base = n + g * 32;
                let q8g = _mm256_loadu_si256(q8.add(base) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(ws[g], q8g);
                let s0 = sc[n / 16 + 2 * g] as i16;
                let s1 = sc[n / 16 + 2 * g + 1] as i16;
                let sv = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_set1_epi16(s0)),
                    _mm_set1_epi16(s1),
                    1,
                );
                let p32 = _mm256_madd_epi16(p16, sv);
                sumi = _mm256_add_epi32(sumi, p32);
                corr += (s0 as i32) * act.bsums[bi * 16 + base / 16] as i32
                    + (s1 as i32) * act.bsums[bi * 16 + base / 16 + 1] as i32;
            }
        }
        // stored weights are (value + 32): subtract 32 * sc * sumq8 per group
        accf += d * (hsum_epi32(sumi) - 32 * corr) as f32;
    }
    accf
}

#[cfg(target_arch = "x86_64")]
pub fn dot_q6k_q8k(bytes: &[u8], act: &Q8ActK) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::env::var_os("TENSORHIVE_SCALAR_Q8").is_none() && std::is_x86_feature_detected!("avx2") {
            return unsafe { dot_q6k_q8k_avx2_impl(bytes, act) };
        }
    }
    dot_q6k_q8k_fallback(bytes, act)
}

#[cfg(not(target_arch = "x86_64"))]
pub fn dot_q6k_q8k(bytes: &[u8], act: &Q8ActK) -> f32 {
    dot_q6k_q8k_fallback(bytes, act)
}

fn dot_q6k_q8k_fallback(bytes: &[u8], act: &Q8ActK) -> f32 {
    // scalar oracle following the exact ggml q6_K positional layout
    let mut acc = 0f64;
    for (bi, blk) in bytes.chunks_exact(210).enumerate() {
        let d = f16_at(blk, 208) as f64;
        let dx = act.d[bi] as f64;
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc: &[i8] = unsafe { std::slice::from_raw_parts(blk[192..208].as_ptr() as *const i8, 16) };
        for n in (0..256usize).step_by(128) {
            for g in 0..4usize {
                for lane in 0..32usize {
                    // mirror simd structure: within a 128-half, w0=lo0|h0 covers
                    // lanes of ql[n/2], w1=lo1|h1 ql[n/2+32], w2=hi0|h2, w3=hi1|h3
                    let (loff, hshift, nibsel) = match g {
                        0 => (n / 2, 0, false),
                        1 => (n / 2 + 32, 2, false),
                        2 => (n / 2, 4, true),
                        _ => (n / 2 + 32, 6, true),
                    };
                    let qb = ql[loff + lane];
                    let nib = if nibsel { qb >> 4 } else { qb & 15 } as i32;
                    let hval = ((qh[n / 4 + lane] >> hshift) & 3) as i32;
                    let w = (nib | (hval << 4)) - 32;
                    let sidx = n / 16 + 2 * g + lane / 16;
                    let xv = act.qs[bi * 256 + n + g * 32 + lane] as i32;
                    acc += d * sc[sidx] as f64 * dx * (w * xv) as f64;
                }
            }
        }
    }
    acc as f32
}

pub fn dot_q6k_q8k_pubtest(bytes: &[u8], act: &Q8ActK) -> f32 { dot_q6k_q8k(bytes, act) }
pub fn dot_q6k_q8k_oracle(bytes: &[u8], act: &Q8ActK) -> f32 { dot_q6k_q8k_fallback(bytes, act) }

// ---- q5_K x Q8ActK: nibble + high-bit plane, min correction like q4k
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q5k_q8k_avx2_impl(bytes: &[u8], act: &Q8ActK) -> f32 {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(0x0F);
    let mut accf = 0f32;
    for (bi, blk) in bytes.chunks_exact(176).enumerate() {
        let d = act.d[bi] * f16_at(blk, 0);
        let dmn = act.d[bi] * f16_at(blk, 2);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut sc = [0i32; 8];
        let mut mn = [0i32; 8];
        for j in 0..8 {
            let (s, m) = scale_min_k4(j, scales);
            sc[j] = s as i32;
            mn[j] = m as i32;
        }
        let q8 = act.qs.as_ptr().add(bi * 256);
        let mut sumi = _mm256_setzero_si256();
        let hv = _mm256_loadu_si256(qh.as_ptr() as *const __m256i);
        for pair in 0..4usize {
            let v = _mm256_loadu_si256(qs[pair * 32..].as_ptr() as *const __m256i);
            let wlo = _mm256_and_si256(v, m4);
            let whi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            for (w, grp) in [(wlo, 2 * pair), (whi, 2 * pair + 1)] {
                let mbit = _mm256_set1_epi8((1u8 << grp) as i8);
                let tst = _mm256_and_si256(hv, mbit);
                let is_zero = _mm256_cmpeq_epi8(tst, _mm256_setzero_si256());
                let add = _mm256_andnot_si256(is_zero, _mm256_set1_epi8(16));
                let wa = _mm256_add_epi8(w, add);
                let qa = _mm256_loadu_si256(q8.add(grp * 32) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(wa, qa);
                let p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(sc[grp] as i16));
                sumi = _mm256_add_epi32(sumi, p32);
            }
        }
        let mut corr = 0i32;
        for g in 0..8 {
            corr += mn[g] * (act.bsums[bi * 16 + 2 * g] as i32 + act.bsums[bi * 16 + 2 * g + 1] as i32);
        }
        accf += d * hsum_epi32(sumi) as f32 - dmn * corr as f32;
    }
    accf
}

#[cfg(target_arch = "x86_64")]
pub fn dot_q5k_q8k(bytes: &[u8], act: &Q8ActK) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::env::var_os("TENSORHIVE_SCALAR_Q8").is_none() && std::is_x86_feature_detected!("avx2") {
            return unsafe { dot_q5k_q8k_avx2_impl(bytes, act) };
        }
    }
    dot_q5k_q8k_fallback(bytes, act)
}

#[cfg(not(target_arch = "x86_64"))]
pub fn dot_q5k_q8k(bytes: &[u8], act: &Q8ActK) -> f32 {
    dot_q5k_q8k_fallback(bytes, act)
}

fn dot_q5k_q8k_fallback(bytes: &[u8], act: &Q8ActK) -> f32 {
    let mut acc = 0f64;
    for (bi, blk) in bytes.chunks_exact(176).enumerate() {
        let d = f16_at(blk, 0) as f64;
        let mn = f16_at(blk, 2) as f64;
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let dx = act.d[bi] as f64;
        for s in 0..8 {
            let (sc, m) = scale_min_k4(s, scales);
            let pair = s >> 1;
            let high = s & 1 == 1;
            let bit = 1u8 << s;
            let mut ip = 0i64;
            let mut sm = 0i64;
            for i in 0..32 {
                let qv = qs[pair * 32 + i];
                let mut w = (if high { qv >> 4 } else { qv & 15 }) as i32;
                if qh[i] & bit != 0 {
                    w += 16;
                }
                let xv = act.qs[bi * 256 + s * 32 + i] as i32;
                ip += w as i64 * xv as i64;
                sm += xv as i64;
            }
            acc += d * sc as f64 * dx * ip as f64 - mn * m as f64 * dx * sm as f64;
        }
    }
    acc as f32
}

pub fn dot_q5k_q8k_pubtest(bytes: &[u8], act: &Q8ActK) -> f32 { dot_q5k_q8k(bytes, act) }
pub fn dot_q5k_q8k_oracle(bytes: &[u8], act: &Q8ActK) -> f32 { dot_q5k_q8k_fallback(bytes, act) }

/// Test hook: scalar oracle.
pub fn dot_q4k_q8k_oracle(bytes: &[u8], act: &Q8ActK) -> f32 {
    dot_q4k_q8k_fallback(bytes, act)
}

/// Scalar reference for the q4k x q8k dot (also correctness oracle).
fn dot_q4k_q8k_fallback(bytes: &[u8], act: &Q8ActK) -> f32 {
    let mut acc = 0f64;
    for (bi, blk) in bytes.chunks_exact(144).enumerate() {
        let d = f16_at(blk, 0) as f64;
        let mn = f16_at(blk, 2) as f64;
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let dx = act.d[bi] as f64;
        for s in 0..8 {
            let (sc, m) = scale_min_k4(s, scales);
            let pair = s >> 1;
            let high = s & 1 == 1;
            let mut ip = 0i64;
            let mut sm = 0i64;
            for i in 0..32 {
                let qv = qs[pair * 32 + i];
                let w = if high { qv >> 4 } else { qv & 15 } as i32;
                let xv = act.qs[bi * 256 + s * 32 + i] as i32;
                ip += w as i64 * xv as i64;
                sm += xv as i64;
            }
            acc += d * sc as f64 * dx * ip as f64 - mn * m as f64 * dx * sm as f64;
        }
    }
    acc as f32
}

/// Dot product of a quantized row and an f32 vector.
pub fn dot(t: u32, bytes: &[u8], x: &[f32]) -> Result<f32> {
    let mut block = vec![0f32; block_size(t).unwrap_or(1)];
    dot_buf(t, bytes, x, &mut block)
}

/// Dot product reusing a caller-provided dequantization buffer.
///
/// The matvec loop calls this once per output row, so the per-row allocation
/// (and the 64-bit scalar inner loop) was the main CPU bottleneck. The
/// per-block accumulation stays f64; the inner 32/256-value product runs
/// through `simd::dot` (NEON on ARM, AVX2/FMA on x86 when available).
pub fn dot_buf(t: u32, bytes: &[u8], x: &[f32], block: &mut [f32]) -> Result<f32> {
    let bs = block_size(t).ok_or_else(|| anyhow::anyhow!("unsupported tensor type {t}"))?;
    let ts = type_size(t).unwrap();
    if x.len() % bs != 0 {
        bail!("vector length is not a multiple of the block size");
    }
    let need = x.len() / bs * ts;
    if bytes.len() < need {
        bail!("tensor data is truncated");
    }
    if block.len() < bs {
        bail!("dequantization buffer too small ({} < {bs})", block.len());
    }
    // Dense f32 fast path: the generic block loop dequantizes one element at
    // a time (block size 1) with two call boundaries per element, which is
    // an order of magnitude slower than a straight simd dot over the row.
    if t == GGML_TYPE_F32 && x.len() * 4 <= bytes.len() {
        let w = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr() as *const f32, x.len())
        };
        return Ok(crate::simd::dot(w, x));
    }
    let mut sum = 0f64;
    for (bi, xchunk) in x.chunks(bs).enumerate() {
        let src = &bytes[bi * ts..(bi + 1) * ts];
        dequant_block(t, src, &mut block[..bs]);
        sum += crate::simd::dot(&block[..bs], xchunk) as f64;
    }
    Ok(sum as f32)
}

/// Dequantize a whole tensor into f32 in parallel (OpenCL weight upload).
pub fn dequant_par(t: u32, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    use rayon::prelude::*;
    let bs = block_size(t).ok_or_else(|| anyhow::anyhow!("unsupported tensor type {t}"))?;
    let ts = type_size(t).unwrap();
    if out.len() % bs != 0 {
        bail!("output length is not a multiple of the block size");
    }
    let need = out.len() / bs * ts;
    if bytes.len() < need {
        bail!("tensor data is truncated ({} < {})", bytes.len(), need);
    }
    let blocks_per_chunk = 1024usize;
    out.par_chunks_mut(bs * blocks_per_chunk)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let first = ci * blocks_per_chunk;
            for (i, piece) in chunk.chunks_mut(bs).enumerate() {
                let bi = first + i;
                dequant_block(t, &bytes[bi * ts..(bi + 1) * ts], piece);
            }
        });
    Ok(())
}

/// Dequantize a whole tensor into f16, in parallel, for device upload.
///
/// Rows are independent blocks, so the work splits perfectly across cores.
/// This is what feeds the CUDA/OpenCL weight cache; it never mutates the mmap.
pub fn dequant_to_f16_par(t: u32, bytes: &[u8], out: &mut [f16]) -> Result<()> {
    use rayon::prelude::*;
    let bs = block_size(t).ok_or_else(|| anyhow::anyhow!("unsupported tensor type {t}"))?;
    let ts = type_size(t).unwrap();
    if out.len() % bs != 0 {
        bail!("output length is not a multiple of the block size");
    }
    let need = out.len() / bs * ts;
    if bytes.len() < need {
        bail!("tensor data is truncated ({} < {})", bytes.len(), need);
    }
    let blocks_per_chunk = 1024usize;
    let chunk_vals = bs * blocks_per_chunk;
    out.par_chunks_mut(chunk_vals)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let mut tmp = vec![0f32; bs];
            let first_block = ci * blocks_per_chunk;
            for (i, piece) in chunk.chunks_mut(bs).enumerate() {
                let bi = first_block + i;
                dequant_block(t, &bytes[bi * ts..(bi + 1) * ts], &mut tmp);
                for (o, v) in piece.iter_mut().zip(tmp.iter()) {
                    *o = f16::from_f32(*v);
                }
            }
        });
    Ok(())
}

#[cfg(test)]
mod tests {

    #[test]
    fn kernel_vs_scalar_exact() {
        // Isolates AVX2 kernel bugs: same q8 activations, scalar int8 reference vs avx2.
        // Any difference beyond float reassociation noise is a kernel bug.
        for (t, name) in [(GGML_TYPE_Q4_K, "q4k"), (GGML_TYPE_Q2_K, "q2k"), (GGML_TYPE_Q3_K, "q3k")] {
            let n = 6144;
            let mut seed = 5u32;
            let mut rng = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed };
            let x: Vec<f32> = (0..n).map(|_| (rng() % 2000) as f32 / 1000.0 - 1.0).collect();
            let act = quantize_act(&x);
            let per = nbytes(t, n).unwrap();
            let mut data = vec![0u8; per];
            for b in data.iter_mut() { *b = rng() as u8; }
            let ts = type_size(t).unwrap();
            for blk in data.chunks_mut(ts) {
                let d = f16::from_f32(0.02).to_le_bytes();
                match t {
                    GGML_TYPE_Q4_K => { blk[0..2].copy_from_slice(&d); blk[2..4].copy_from_slice(&d); }
                    GGML_TYPE_Q2_K => { blk[80..82].copy_from_slice(&d); blk[82..84].copy_from_slice(&d); }
                    GGML_TYPE_Q3_K => { blk[108..110].copy_from_slice(&d); }
                    _ => {}
                }
            }
            let want = dot_q8_scalar(t, &data, &act).unwrap();
            let got = unsafe { dot_q8_avx2(t, &data, &act) }.unwrap();
            let diff = (got - want).abs();
            let rel = diff / want.abs().max(1e-6);
            println!("{name}: scalar={want} avx2={got} rel={rel}");
            assert!(rel < 1e-3, "{name} kernel mismatch: scalar={want} avx2={got} rel={rel}");
        }
    }

    use super::*;

    /// Test case at real expert dims: rows of 6144 values, random weights
    /// with realistic fp16 scales. Shared by the fidelity and loss audits.
    fn realdim_case(t: u32, seed: u32) -> (Vec<u8>, Vec<f32>, Q8Act) {
        let n = 6144;
        let mut seed = seed;
        let mut rng = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed };
        let x: Vec<f32> = (0..n).map(|_| (rng() % 2000) as f32 / 1000.0 - 1.0).collect();
        let act = quantize_act(&x);
        let per = nbytes(t, n).unwrap();
        let mut data = vec![0u8; per];
        for b in data.iter_mut() { *b = rng() as u8; }
        let ts = type_size(t).unwrap();
        for blk in data.chunks_mut(ts) {
            let d = f16::from_f32(0.02).to_le_bytes();
            match t {
                GGML_TYPE_Q2_K => { blk[80..82].copy_from_slice(&d); blk[82..84].copy_from_slice(&d); }
                GGML_TYPE_Q3_K => { blk[108..110].copy_from_slice(&d); }
                _ => { blk[0..2].copy_from_slice(&d); blk[2..4].copy_from_slice(&d); }
            }
        }
        (data, x, act)
    }

    /// Dequantize a Q8Act back to floats: xh[i] = d[i/32]*qs[i]. This is the
    /// exactly representable input of every integer dot kernel.
    fn dequant_act(act: &Q8Act) -> Vec<f32> {
        act.qs.iter().enumerate().map(|(i, &q)| act.d[i / 32] * q as f32).collect()
    }

    /// Kernel fidelity (A14): with the SAME dequantized activation the integer
    /// dot path must match the float dequant reference to fp rounding. This
    /// isolates kernel math from activation-quantization loss; the pre-split
    /// test conflated the two and failed at 2.18% on Q2_K through no fault of
    /// the kernel (kernel-vs-xh agreement was ~1e-6 relative).
    #[test]
    fn audit_kernel_fidelity_q8path() {
        for (t, seed) in [(GGML_TYPE_Q2_K, 11u32), (GGML_TYPE_Q3_K, 11), (GGML_TYPE_Q4_K, 7)] {
            let (data, _x, act) = realdim_case(t, seed);
            let xq = dequant_act(&act);
            let mut buf = vec![0f32; block_size(t).unwrap()];
            let want = dot_buf(t, &data, &xq, &mut buf).unwrap();
            let got = dot_q8(t, &data, &act).unwrap();
            let rel = (got - want).abs() / want.abs().max(1e-3);
            println!("{} kernel fidelity: want={want} got={got} rel={rel}", type_name(t));
            assert!(rel < 1e-3, "{} kernel mismatch vs dequantized-input reference rel={rel}", type_name(t));
        }
    }

    /// Activation-quantization loss (A14): the x-to-xh substitution must stay
    /// inside the triangle-inequality bound sum(|wi|*|xi-xhi|), and the
    /// per-element error must satisfy round-to-nearest |err| <= scale/2. The
    /// ratio is printed so a quality regression is visible in logs rather
    /// than hidden in a threshold.
    #[test]
    fn audit_actquant_loss_bounded() {
        for (t, seed) in [(GGML_TYPE_Q2_K, 11u32), (GGML_TYPE_Q3_K, 11), (GGML_TYPE_Q4_K, 7)] {
            let (data, x, act) = realdim_case(t, seed);
            let n = x.len();
            let xq = dequant_act(&act);
            let mut buf = vec![0f32; block_size(t).unwrap()];
            let wantx = dot_buf(t, &data, &x, &mut buf).unwrap();
            let wantq = dot_buf(t, &data, &xq, &mut buf).unwrap();
            let loss = (wantx - wantq).abs();
            let mut w = vec![0f32; n];
            dequant(t, &data, &mut w).unwrap();
            let bound: f32 = w.iter().zip(x.iter().zip(xq.iter()))
                .map(|(wi, (xi, xqi))| wi.abs() * (xi - xqi).abs()).sum();
            for (i, &xi) in x.iter().enumerate() {
                let err = (xi - xq[i]).abs();
                let sc = act.d[i / 32];
                assert!(err <= sc * 0.5 + 1e-5,
                    "{} round-to-nearest violated at {i}: err={err} scale/2={}", type_name(t), sc * 0.5);
            }
            println!("{} actquant: loss={loss} bound={bound} ratio={:.4} rel={:.4}",
                type_name(t), loss / bound.max(1e-9), loss / wantx.abs().max(1e-3));
            assert!(loss <= bound * 1.5 + 1e-4,
                "{} activation loss beyond triangle bound: loss={loss} bound={bound}", type_name(t));
        }
    }

    #[test]
    fn dequant_f16_matches_f32() {
        for dtype in [GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0] {
            let n = 4096usize;
            let ts = type_size(dtype).unwrap();
            let bs = block_size(dtype).unwrap();
            let mut data = vec![0u8; n / bs * ts];
            let mut seed = 1234u32;
            for b in data.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = seed as u8;
            }
            let one = half::f16::from_f32(0.02).to_le_bytes();
            for blk in data.chunks_mut(ts) {
                if dtype == GGML_TYPE_Q6_K {
                    blk[208..210].copy_from_slice(&one);
                } else if dtype == GGML_TYPE_Q8_0 {
                    blk[..2].copy_from_slice(&one);
                } else {
                    blk[..2].copy_from_slice(&one);
                    blk[2..4].copy_from_slice(&one);
                }
            }
            let mut a = vec![0f32; n];
            let mut b = vec![half::f16::ZERO; n];
            dequant(dtype, &data, &mut a).unwrap();
            dequant_to_f16_par(dtype, &data, &mut b).unwrap();
            let mut worst = 0.0f32;
            for i in 0..n {
                worst = worst.max((a[i] - b[i].to_f32()).abs() / a[i].abs().max(0.01));
            }
            eprintln!("DBG f16 {} worst rel={worst}", type_name(dtype));
            assert!(worst < 2e-3, "f16 dequant mismatch for {}", type_name(dtype));
        }
    }

    #[test]
    fn q4_0_roundtrip_values() {
        // d=0.5, nibbles: element0=0, element16=15, others 8 => 0
        let mut b = vec![0u8; 18];
        let d = f16::from_f32(0.5).to_bits().to_le_bytes();
        b[0] = d[0];
        b[1] = d[1];
        b[2] = 0x00; // low 0, high 0
        b[3] = 0x8F; // low 15, high 8
        let mut out = vec![0f32; 32];
        dequant(GGML_TYPE_Q4_0, &b, &mut out).unwrap();
        assert!((out[0] + 4.0).abs() < 1e-6); // low nibble 0 => (0-8)*0.5
        assert!((out[16] + 4.0).abs() < 1e-6); // high nibble of qs[0] = 0
        assert!((out[1] - 3.5).abs() < 1e-6); // low nibble 15 => (15-8)*0.5
        assert!((out[17] - 0.0).abs() < 1e-6); // high nibble 8 => 0
        assert!((out[2] + 4.0).abs() < 1e-6); // untouched low nibble 0
    }

    #[test]
    fn q8_0_dot() {
        let mut b = vec![0u8; 34];
        let d = f16::from_f32(0.25).to_bits().to_le_bytes();
        b[0] = d[0];
        b[1] = d[1];
        for i in 0..32 {
            b[2 + i] = (i as i8 - 16) as u8;
        }
        let x = vec![1f32; 32];
        let got = dot(GGML_TYPE_Q8_0, &b, &x).unwrap();
        let expected: f32 = (0..32).map(|i| 0.25 * (i as f32 - 16.0)).sum();
        assert!((got - expected).abs() < 1e-4);
    }

    #[test]
    fn rejects_unknown_types() {
        assert!(nbytes(999, 32).is_err());
        assert!(dequant(999, &[], &mut [0f32; 32]).is_err());
    }

    #[test]
    fn int_path_matches_float_path() {
        let types = [
            GGML_TYPE_Q4_0,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q5_K,
            GGML_TYPE_Q6_K,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        ];
        let x: Vec<f32> = (0..512).map(|i| (i as f32 * 0.05).sin()).collect();
        let act = quantize_act(&x);
        let mut seed = 99u32;
        for t in types {
            let per = nbytes(t, 512).unwrap();
            let mut data = vec![0u8; per];
            for b in data.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = seed as u8;
            }
            // Random bytes make NaN f16 scales; use small finite ones.
            let ts = type_size(t).unwrap();
            let one = f16::from_f32(0.02).to_le_bytes();
            for blk in data.chunks_mut(ts) {
                blk[..2].copy_from_slice(&one);
                if t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K {
                    blk[2..4].copy_from_slice(&one);
                }
                if t == GGML_TYPE_Q2_K {
                    blk[80..82].copy_from_slice(&one);
                    blk[82..84].copy_from_slice(&one);
                }
                if t == GGML_TYPE_Q3_K {
                    blk[108..110].copy_from_slice(&one);
                }
            }
            let mut buf = vec![0f32; block_size(t).unwrap()];
            let want = dot_buf(t, &data, &x, &mut buf).unwrap();
            let got = dot_q8(t, &data, &act).unwrap();
            assert!(
                // The only difference is the Q8 activation itself (~0.4% per
                // value), and dot sums can cancel, so allow 5% relative.
                (got - want).abs() < want.abs().max(1.0) * 5e-2,
                "{}: int {got} vs float {want}",
                type_name(t)
            );
        }
    }
}

/// Dot product of a Q2_K row with a Q8_K activation, mirroring ggml's AVX2
/// kernel: the 2-bit weights are multiplied into the int8 activations and
/// accumulated in integer pipes across the whole superblock — floating point
/// is touched once per 256 values instead of once per 32. On the mixin-sized
/// rows this is several times faster than the per-chunk fp path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q2k_q8k_avx2(bytes: &[u8], act: &Q8ActK) -> f32 {
    use std::arch::x86_64::*;
    // Scale-pair shuffles (ggml get_scale_shuffle_q3k rows 0..3): row i fills
    // the low lane with scale 2i and the high lane with scale 2i+1 of the
    // active half, so one madd applies the group scales in integer domain.
    #[rustfmt::skip]
    static K_SHUFFLE: [u8; 128] = [
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    ];
    let m3 = _mm256_set1_epi8(3);
    let m4 = _mm_set1_epi8(0xF);
    let mut acc = _mm256_setzero_ps();
    for (i, blk) in bytes.chunks_exact(84).enumerate() {
        if pf_enabled() {
            let pfp = blk.as_ptr().wrapping_add(pf_dist() * 84);
            _mm_prefetch(pfp as *const i8, _MM_HINT_T0);
            _mm_prefetch(pfp.add(64) as *const i8, _MM_HINT_T0);
        }
        let d = act.d[i] * f16_at(blk, 80);
        let dmin = -act.d[i] * f16_at(blk, 82);
        let scales128 = _mm_loadu_si128(blk.as_ptr() as *const __m128i);
        let scales8 = _mm_and_si128(scales128, m4);
        let mins8 = _mm_and_si128(_mm_srli_epi16(scales128, 4), m4);
        let mins = _mm256_cvtepi8_epi16(mins8);
        let bsums = _mm256_loadu_si256(act.bsums.as_ptr().add(i * 16) as *const __m256i);
        let prod = _mm256_madd_epi16(mins, bsums);
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&dmin), _mm256_cvtepi32_ps(prod), acc);
        let all_scales = _mm256_cvtepi8_epi16(scales8);
        let l_scales = _mm256_extracti128_si256(all_scales, 0);
        let h_scales = _mm256_extracti128_si256(all_scales, 1);
        let scales = [
            _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
            _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
        ];
        let q2 = blk[16..80].as_ptr();
        let q8 = act.qs.as_ptr().add(i * 256);
        let mut sumi = _mm256_setzero_si256();
        for j in 0..2usize {
            let q2bits = _mm256_loadu_si256(q2.add(j * 32) as *const __m256i);
            let q8_0 = _mm256_loadu_si256(q8.add(j * 128) as *const __m256i);
            let q8_1 = _mm256_loadu_si256(q8.add(j * 128 + 32) as *const __m256i);
            let q8_2 = _mm256_loadu_si256(q8.add(j * 128 + 64) as *const __m256i);
            let q8_3 = _mm256_loadu_si256(q8.add(j * 128 + 96) as *const __m256i);
            let q2_0 = _mm256_and_si256(q2bits, m3);
            let q2_1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
            let q2_2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
            let q2_3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);
            let mut p0 = _mm256_maddubs_epi16(q2_0, q8_0);
            let mut p1 = _mm256_maddubs_epi16(q2_1, q8_1);
            let mut p2 = _mm256_maddubs_epi16(q2_2, q8_2);
            let mut p3 = _mm256_maddubs_epi16(q2_3, q8_3);
            let sh = |r: usize| _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(r * 32) as *const __m256i);
            p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(0)), p0);
            p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(1)), p1);
            p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(2)), p2);
            p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(3)), p3);
            let p02 = _mm256_add_epi32(p0, p1);
            let p23 = _mm256_add_epi32(p2, p3);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p02, p23));
        }
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_ps(acc)
}

/// Four-token fused Q2_K x Q8_K dot: the weight-side unpacking (scale
/// decode and shuffles, 2-bit extraction) is hoisted out of the token loop,
/// so it is paid once per row instead of once per row per token. Bit-exact
/// with the single-token kernel: identical integer and fp operation order
/// per token.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q2k_q8k_x4_avx2(bytes: &[u8], acts: [&Q8ActK; 4], out: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    #[rustfmt::skip]
    static K_SHUFFLE: [u8; 128] = [
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    ];
    let m3 = _mm256_set1_epi8(3);
    let m4 = _mm_set1_epi8(0xF);
    let mut accs = [_mm256_setzero_ps(); 4];
    for (i, blk) in bytes.chunks_exact(84).enumerate() {
        let dw = f16_at(blk, 80);
        let dwmin = f16_at(blk, 82);
        let scales128 = _mm_loadu_si128(blk.as_ptr() as *const __m128i);
        let scales8 = _mm_and_si128(scales128, m4);
        let mins8 = _mm_and_si128(_mm_srli_epi16(scales128, 4), m4);
        let mins = _mm256_cvtepi8_epi16(mins8);
        let all_scales = _mm256_cvtepi8_epi16(scales8);
        let l_scales = _mm256_extracti128_si256(all_scales, 0);
        let h_scales = _mm256_extracti128_si256(all_scales, 1);
        let scales = [
            _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
            _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
        ];
        // Hoisted scale shuffles: weight-only, shared by all four tokens.
        let sh = |r: usize| _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(r * 32) as *const __m256i);
        let mut ssh = [[_mm256_setzero_si256(); 4]; 2];
        for j in 0..2usize {
            for r in 0..4usize {
                ssh[j][r] = _mm256_shuffle_epi8(scales[j], sh(r));
            }
        }
        // Hoisted 2-bit weight extraction for both halves.
        let q2 = blk[16..80].as_ptr();
        let mut q2u = [[_mm256_setzero_si256(); 4]; 2];
        for j in 0..2usize {
            let q2bits = _mm256_loadu_si256(q2.add(j * 32) as *const __m256i);
            q2u[j][0] = _mm256_and_si256(q2bits, m3);
            q2u[j][1] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
            q2u[j][2] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
            q2u[j][3] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);
        }
        for t in 0..4usize {
            let act = acts[t];
            let d = act.d[i] * dw;
            let dmin = -act.d[i] * dwmin;
            let bsums = _mm256_loadu_si256(act.bsums.as_ptr().add(i * 16) as *const __m256i);
            let prod = _mm256_madd_epi16(mins, bsums);
            accs[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&dmin), _mm256_cvtepi32_ps(prod), accs[t]);
            let q8 = act.qs.as_ptr().add(i * 256);
            let mut sumi = _mm256_setzero_si256();
            for j in 0..2usize {
                let q8_0 = _mm256_loadu_si256(q8.add(j * 128) as *const __m256i);
                let q8_1 = _mm256_loadu_si256(q8.add(j * 128 + 32) as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8.add(j * 128 + 64) as *const __m256i);
                let q8_3 = _mm256_loadu_si256(q8.add(j * 128 + 96) as *const __m256i);
                let mut p0 = _mm256_maddubs_epi16(q2u[j][0], q8_0);
                let mut p1 = _mm256_maddubs_epi16(q2u[j][1], q8_1);
                let mut p2 = _mm256_maddubs_epi16(q2u[j][2], q8_2);
                let mut p3 = _mm256_maddubs_epi16(q2u[j][3], q8_3);
                p0 = _mm256_madd_epi16(ssh[j][0], p0);
                p1 = _mm256_madd_epi16(ssh[j][1], p1);
                p2 = _mm256_madd_epi16(ssh[j][2], p2);
                p3 = _mm256_madd_epi16(ssh[j][3], p3);
                let p02 = _mm256_add_epi32(p0, p1);
                let p23 = _mm256_add_epi32(p2, p3);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p02, p23));
            }
            accs[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), accs[t]);
        }
    }
    for t in 0..4usize {
        out[t] = hsum_ps(accs[t]);
    }
}


/// Multi-token fused Q2_K x Q8_K row dot, generic over width: weight-side
/// unpacking paid once per row regardless of how many token lanes are live.
/// Bit-exact per lane with the single-row kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q2k_q8k_xn_avx2<const N: usize>(bytes: &[u8], acts: [&Q8ActK; N], out: &mut [f32; N]) {
    use std::arch::x86_64::*;
    #[rustfmt::skip]
    static K_SHUFFLE: [u8; 128] = [
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    ];
    let m3 = _mm256_set1_epi8(3);
    let m4 = _mm_set1_epi8(0xF);
    let mut accs = [_mm256_setzero_ps(); N];
    for (i, blk) in bytes.chunks_exact(84).enumerate() {
        let dw = f16_at(blk, 80);
        let dwmin = f16_at(blk, 82);
        let scales128 = _mm_loadu_si128(blk.as_ptr() as *const __m128i);
        let scales8 = _mm_and_si128(scales128, m4);
        let mins8 = _mm_and_si128(_mm_srli_epi16(scales128, 4), m4);
        let mins = _mm256_cvtepi8_epi16(mins8);
        let all_scales = _mm256_cvtepi8_epi16(scales8);
        let l_scales = _mm256_extracti128_si256(all_scales, 0);
        let h_scales = _mm256_extracti128_si256(all_scales, 1);
        let scales = [
            _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
            _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
        ];
        let sh = |r: usize| _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(r * 32) as *const __m256i);
        let mut ssh = [[_mm256_setzero_si256(); 4]; 2];
        for j in 0..2usize {
            for r in 0..4usize {
                ssh[j][r] = _mm256_shuffle_epi8(scales[j], sh(r));
            }
        }
        let q2 = blk[16..80].as_ptr();
        let mut q2u = [[_mm256_setzero_si256(); 4]; 2];
        for j in 0..2usize {
            let q2bits = _mm256_loadu_si256(q2.add(j * 32) as *const __m256i);
            q2u[j][0] = _mm256_and_si256(q2bits, m3);
            q2u[j][1] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
            q2u[j][2] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
            q2u[j][3] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);
        }
        for t in 0..N {
            let act = acts[t];
            let d = act.d[i] * dw;
            let dmin = -act.d[i] * dwmin;
            let bsums = _mm256_loadu_si256(act.bsums.as_ptr().add(i * 16) as *const __m256i);
            let prod = _mm256_madd_epi16(mins, bsums);
            accs[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&dmin), _mm256_cvtepi32_ps(prod), accs[t]);
            let q8 = act.qs.as_ptr().add(i * 256);
            let mut sumi = _mm256_setzero_si256();
            for j in 0..2usize {
                let q8_0 = _mm256_loadu_si256(q8.add(j * 128) as *const __m256i);
                let q8_1 = _mm256_loadu_si256(q8.add(j * 128 + 32) as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8.add(j * 128 + 64) as *const __m256i);
                let q8_3 = _mm256_loadu_si256(q8.add(j * 128 + 96) as *const __m256i);
                let mut p0 = _mm256_maddubs_epi16(q2u[j][0], q8_0);
                let mut p1 = _mm256_maddubs_epi16(q2u[j][1], q8_1);
                let mut p2 = _mm256_maddubs_epi16(q2u[j][2], q8_2);
                let mut p3 = _mm256_maddubs_epi16(q2u[j][3], q8_3);
                p0 = _mm256_madd_epi16(ssh[j][0], p0);
                p1 = _mm256_madd_epi16(ssh[j][1], p1);
                p2 = _mm256_madd_epi16(ssh[j][2], p2);
                p3 = _mm256_madd_epi16(ssh[j][3], p3);
                let p02 = _mm256_add_epi32(p0, p1);
                let p23 = _mm256_add_epi32(p2, p3);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p02, p23));
            }
            accs[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), accs[t]);
        }
    }
    for t in 0..N {
        out[t] = hsum_ps(accs[t]);
    }
}

/// Runtime-width multi-token q2k row dot: dispatches to the widest unrolled
/// kernel fitting the lane count, sharing one weight decode across all lanes.
pub fn dot_q2k_q8k_multi(bytes: &[u8], acts: &[&Q8ActK], out: &mut [f32]) {
    debug_assert_eq!(acts.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            match acts.len() {
                1 => {
                    out[0] = dot_q2k_q8k(bytes, acts[0]);
                    return;
                }
                2 => {
                    let mut o = [0f32; 2];
                    unsafe { dot_q2k_q8k_xn_avx2::<2>(bytes, [acts[0], acts[1]], &mut o) };
                    out.copy_from_slice(&o);
                    return;
                }
                3 => {
                    let mut o = [0f32; 3];
                    unsafe { dot_q2k_q8k_xn_avx2::<3>(bytes, [acts[0], acts[1], acts[2]], &mut o) };
                    out.copy_from_slice(&o);
                    return;
                }
                _ => {
                    let mut o = [0f32; 4];
                    unsafe { dot_q2k_q8k_xn_avx2::<4>(bytes, [acts[0], acts[1], acts[2], acts[3]], &mut o) };
                    out[..4].copy_from_slice(&o);
                    return;
                }
            }
        }
    }
    for (t, a) in acts.iter().enumerate() {
        out[t] = dot_q2k_q8k(bytes, a);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn dot_q2k_q8k_pf_avx2(bytes: &[u8], act: &Q8ActK) -> f32 {
    use std::arch::x86_64::*;
    // Scale-pair shuffles (ggml get_scale_shuffle_q3k rows 0..3): row i fills
    // the low lane with scale 2i and the high lane with scale 2i+1 of the
    // active half, so one madd applies the group scales in integer domain.
    #[rustfmt::skip]
    static K_SHUFFLE: [u8; 128] = [
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    ];
    let m3 = _mm256_set1_epi8(3);
    let m4 = _mm_set1_epi8(0xF);
    let mut acc = _mm256_setzero_ps();
    for (i, blk) in bytes.chunks_exact(84).enumerate() {
        // SW prefetch ~6 superblocks (504B) ahead — covers DRAM latency at
        // decode streaming rates; T0 hint, cheap when already resident.
        let pfptr = blk.as_ptr().wrapping_add(6 * 84);
        if (pfptr as usize) < (bytes.as_ptr() as usize) + bytes.len() {
            _mm_prefetch(pfptr as *const i8, _MM_HINT_T0);
            _mm_prefetch(pfptr.add(64) as *const i8, _MM_HINT_T0);
        }
        let d = act.d[i] * f16_at(blk, 80);
        let dmin = -act.d[i] * f16_at(blk, 82);
        let scales128 = _mm_loadu_si128(blk.as_ptr() as *const __m128i);
        let scales8 = _mm_and_si128(scales128, m4);
        let mins8 = _mm_and_si128(_mm_srli_epi16(scales128, 4), m4);
        let mins = _mm256_cvtepi8_epi16(mins8);
        let bsums = _mm256_loadu_si256(act.bsums.as_ptr().add(i * 16) as *const __m256i);
        let prod = _mm256_madd_epi16(mins, bsums);
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&dmin), _mm256_cvtepi32_ps(prod), acc);
        let all_scales = _mm256_cvtepi8_epi16(scales8);
        let l_scales = _mm256_extracti128_si256(all_scales, 0);
        let h_scales = _mm256_extracti128_si256(all_scales, 1);
        let scales = [
            _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
            _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
        ];
        let q2 = blk[16..80].as_ptr();
        let q8 = act.qs.as_ptr().add(i * 256);
        let mut sumi = _mm256_setzero_si256();
        for j in 0..2usize {
            let q2bits = _mm256_loadu_si256(q2.add(j * 32) as *const __m256i);
            let q8_0 = _mm256_loadu_si256(q8.add(j * 128) as *const __m256i);
            let q8_1 = _mm256_loadu_si256(q8.add(j * 128 + 32) as *const __m256i);
            let q8_2 = _mm256_loadu_si256(q8.add(j * 128 + 64) as *const __m256i);
            let q8_3 = _mm256_loadu_si256(q8.add(j * 128 + 96) as *const __m256i);
            let q2_0 = _mm256_and_si256(q2bits, m3);
            let q2_1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
            let q2_2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
            let q2_3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);
            let mut p0 = _mm256_maddubs_epi16(q2_0, q8_0);
            let mut p1 = _mm256_maddubs_epi16(q2_1, q8_1);
            let mut p2 = _mm256_maddubs_epi16(q2_2, q8_2);
            let mut p3 = _mm256_maddubs_epi16(q2_3, q8_3);
            let sh = |r: usize| _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(r * 32) as *const __m256i);
            p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(0)), p0);
            p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(1)), p1);
            p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(2)), p2);
            p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(3)), p3);
            let p02 = _mm256_add_epi32(p0, p1);
            let p23 = _mm256_add_epi32(p2, p3);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p02, p23));
        }
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_ps(acc)
}



/// Prefetch distance in superblocks, runtime-tunable for the production
/// sweep: TENSORHIVE_PF_DIST (default 6).
#[inline(always)]
fn pf_dist() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CACHE: AtomicUsize = AtomicUsize::new(0);
    let v = CACHE.load(Ordering::Relaxed);
    if v != 0 {
        return v;
    }
    let d = std::env::var("TENSORHIVE_PF_DIST")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(6)
        .max(1);
    CACHE.store(d, Ordering::Relaxed);
    d
}

/// Runtime kill-switch for the software prefetch in decode row kernels
/// (A/B measurement discipline): set TENSORHIVE_NO_PF=1 to disable.
#[inline(always)]
fn pf_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHE: AtomicU8 = AtomicU8::new(0);
    match CACHE.load(Ordering::Relaxed) {
        0 => {
            let v = if std::env::var_os("TENSORHIVE_NO_PF").is_some() { 1 } else { 2 };
            CACHE.store(v, Ordering::Relaxed);
            v == 2
        }
        1 => false,
        _ => true,
    }
}

/// Prefetch variant of dot_q2k_q8k for bench iteration.
pub unsafe fn dot_q2k_q8k_pf(bytes: &[u8], act: &Q8ActK) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        return dot_q2k_q8k_pf_avx2(bytes, act);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        dot_q2k_q8k(bytes, act)
    }
}

/// Four-ROW fused Q2_K x Q8_K dot, single activation. The per-superblock
/// integer pipeline is one serial dependency chain (unpack -> maddubs ->
/// scale-madd -> accumulate) which leaves most of the SIMD width idle at
/// ~16 GMAC/s/core while the pure chain sustains 133. Four independent rows
/// interleave four chains so the latencies overlap; the activation vectors
/// are loaded once per superblock and shared by all four rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q2k_q8k_rows4_avx2(rows: [&[u8]; 4], act: &Q8ActK, out: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    #[rustfmt::skip]
    static K_SHUFFLE: [u8; 128] = [
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    ];
    let m3 = _mm256_set1_epi8(3);
    let m4 = _mm_set1_epi8(0xF);
    let nsb = rows[0].len() / 84;
    // Hoisted scale-shuffle constants: loop-invariant, and the compiler does
    // not always prove it across the row loop — 8 loads per row per
    // superblock otherwise.
    let sh0 = _mm256_loadu_si256(K_SHUFFLE.as_ptr() as *const __m256i);
    let sh1 = _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(32) as *const __m256i);
    let sh2 = _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(64) as *const __m256i);
    let sh3 = _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(96) as *const __m256i);
    let mut accs = [_mm256_setzero_ps(); 4];
    for i in 0..nsb {
        let q8 = act.qs.as_ptr().add(i * 256);
        let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
        let q8_1 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
        let q8_2 = _mm256_loadu_si256(q8.add(64) as *const __m256i);
        let q8_3 = _mm256_loadu_si256(q8.add(96) as *const __m256i);
        let q8_4 = _mm256_loadu_si256(q8.add(128) as *const __m256i);
        let q8_5 = _mm256_loadu_si256(q8.add(160) as *const __m256i);
        let q8_6 = _mm256_loadu_si256(q8.add(192) as *const __m256i);
        let q8_7 = _mm256_loadu_si256(q8.add(224) as *const __m256i);
        let bsums = _mm256_loadu_si256(act.bsums.as_ptr().add(i * 16) as *const __m256i);
        let ad = act.d[i];
        for t in 0..4usize {
            let blk = &rows[t][i * 84..];
            // SW prefetch ~6 superblocks ahead: rows are contiguous in the
            // tier arena, so overshoot at the row tail lands in the next row
            // (needed soon anyway); prefetch never faults on x86.
            if pf_enabled() {
                let pfp = blk.as_ptr().wrapping_add(pf_dist() * 84);
                _mm_prefetch(pfp as *const i8, _MM_HINT_T0);
                _mm_prefetch(pfp.add(64) as *const i8, _MM_HINT_T0);
            }
            let d = ad * f16_at(blk, 80);
            let dmin = -ad * f16_at(blk, 82);
            let scales128 = _mm_loadu_si128(blk.as_ptr() as *const __m128i);
            let scales8 = _mm_and_si128(scales128, m4);
            let mins8 = _mm_and_si128(_mm_srli_epi16(scales128, 4), m4);
            let mins = _mm256_cvtepi8_epi16(mins8);
            let prod = _mm256_madd_epi16(mins, bsums);
            accs[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&dmin), _mm256_cvtepi32_ps(prod), accs[t]);
            let all_scales = _mm256_cvtepi8_epi16(scales8);
            let l_scales = _mm256_extracti128_si256(all_scales, 0);
            let h_scales = _mm256_extracti128_si256(all_scales, 1);
            let scales = [
                _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
                _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
            ];
            let q2 = blk[16..80].as_ptr();
            let mut sumi = _mm256_setzero_si256();
            for j in 0..2usize {
                let q2bits = _mm256_loadu_si256(q2.add(j * 32) as *const __m256i);
                let q2_0 = _mm256_and_si256(q2bits, m3);
                let q2_1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
                let q2_2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
                let q2_3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);
                let (a0, a1, a2, a3) = if j == 0 { (q8_0, q8_1, q8_2, q8_3) } else { (q8_4, q8_5, q8_6, q8_7) };
                let mut p0 = _mm256_maddubs_epi16(q2_0, a0);
                let mut p1 = _mm256_maddubs_epi16(q2_1, a1);
                let mut p2 = _mm256_maddubs_epi16(q2_2, a2);
                let mut p3 = _mm256_maddubs_epi16(q2_3, a3);
                let (shl0, shl1, shl2, shl3) = (sh0, sh1, sh2, sh3);
                p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], shl0), p0);
                p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], shl1), p1);
                p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], shl2), p2);
                p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], shl3), p3);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
            }
            accs[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), accs[t]);
        }
    }
    for t in 0..4usize {
        out[t] = hsum_ps(accs[t]);
    }
}

/// Runtime-dispatched four-row Q2_K dot with a single activation.
pub fn dot_q2k_q8k_rows4(rows: [&[u8]; 4], act: &Q8ActK) -> [f32; 4] {
    let mut out = [0f32; 4];
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { dot_q2k_q8k_rows4_avx2(rows, act, &mut out) };
            return out;
        }
    }
    for t in 0..4 {
        out[t] = dot_q2k_q8k(rows[t], act);
    }
    out
}

/// Runtime-dispatched four-token Q2_K dot./// Runtime-dispatched four-token Q2_K dot.
pub fn dot_q2k_q8k_x4(bytes: &[u8], acts: [&Q8ActK; 4]) -> [f32; 4] {
    let mut out = [0f32; 4];
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { dot_q2k_q8k_x4_avx2(bytes, acts, &mut out) };
            return out;
        }
    }
    for t in 0..4 {
        out[t] = dot_q2k_q8k(bytes, acts[t]);
    }
    out
}

/// Q2_K row . Q8_K activation entry point with runtime dispatch.
pub fn dot_q2k_q8k(bytes: &[u8], act: &Q8ActK) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was just detected.
            return unsafe { dot_q2k_q8k_avx2(bytes, act) };
        }
    }
    // Portable fallback: dequant-and-multiply in f32.
    let mut block = [0f32; 256];
    let mut acc = 0f64;
    for (i, blk) in bytes.chunks_exact(84).enumerate() {
        dequant_block(GGML_TYPE_Q2_K, blk, &mut block);
        let d = act.d[i] as f64;
        for j in 0..256 {
            acc += block[j] as f64 * act.qs[i * 256 + j] as f64 * d;
        }
    }
    acc as f32
}

/// Dot product of a Q3_K row with a Q8_K activation (ggml AVX2 structure):
/// the high-bit sign trick keeps everything in integer pipes until the
/// single per-superblock fp scaling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q3k_q8k_avx2(bytes: &[u8], act: &Q8ActK) -> f32 {
    use std::arch::x86_64::*;
    #[rustfmt::skip]
    static K_SHUFFLE: [u8; 128] = [
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    ];
    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;
    let m3 = _mm256_set1_epi8(3);
    let mone = _mm256_set1_epi8(1);
    let m32 = _mm_set1_epi8(32);
    let mut acc = _mm256_setzero_ps();
    for (i, blk) in bytes.chunks_exact(110).enumerate() {
        if pf_enabled() {
            let pfp = blk.as_ptr().wrapping_add(pf_dist() * 88);
            _mm_prefetch(pfp as *const i8, _MM_HINT_T0);
            _mm_prefetch(pfp.add(64) as *const i8, _MM_HINT_T0);
        }
        let d = act.d[i] * f16_at(blk, 108);
        // 12 packed scale bytes -> 16 signed 6-bit scales.
        let aux0 = u32::from_le_bytes([blk[96], blk[97], blk[98], blk[99]]);
        let aux1 = u32::from_le_bytes([blk[100], blk[101], blk[102], blk[103]]);
        let aux2 = u32::from_le_bytes([blk[104], blk[105], blk[106], blk[107]]);
        let scales128 = _mm_set_epi32(
            (((aux1 >> 4) & KMASK2) | (((aux2 >> 6) & KMASK1) << 4)) as i32,
            (((aux0 >> 4) & KMASK2) | (((aux2 >> 4) & KMASK1) << 4)) as i32,
            ((aux1 & KMASK2) | (((aux2 >> 2) & KMASK1) << 4)) as i32,
            ((aux0 & KMASK2) | ((aux2 & KMASK1) << 4)) as i32,
        );
        let scales128 = _mm_sub_epi8(scales128, m32);
        let all_scales = _mm256_cvtepi8_epi16(scales128);
        let l_scales = _mm256_extracti128_si256(all_scales, 0);
        let h_scales = _mm256_extracti128_si256(all_scales, 1);
        let scales = [
            _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
            _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
        ];
        let hbits = _mm256_loadu_si256(blk.as_ptr() as *const __m256i);
        let q3 = blk[32..96].as_ptr();
        let q8 = act.qs.as_ptr().add(i * 256);
        let mut sumi = _mm256_setzero_si256();
        let mut bit = 0i32;
        for j in 0..2usize {
            let q3bits = _mm256_loadu_si256(q3.add(j * 32) as *const __m256i);
            let mut hi = |b: i32| {
                let cnt = _mm_cvtsi32_si128(b);
                let m = _mm256_sll_epi16(mone, cnt);
                let v = _mm256_andnot_si256(hbits, m);
                _mm256_slli_epi16(_mm256_srl_epi16(v, cnt), 2)
            };
            let q3l_0 = _mm256_and_si256(q3bits, m3);
            let q3h_0 = hi(bit);
            bit += 1;
            let q3l_1 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2), m3);
            let q3h_1 = hi(bit);
            bit += 1;
            let q3l_2 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 4), m3);
            let q3h_2 = hi(bit);
            bit += 1;
            let q3l_3 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 6), m3);
            let q3h_3 = hi(bit);
            bit += 1;
            let q8_0 = _mm256_loadu_si256(q8.add(j * 128) as *const __m256i);
            let q8_1 = _mm256_loadu_si256(q8.add(j * 128 + 32) as *const __m256i);
            let q8_2 = _mm256_loadu_si256(q8.add(j * 128 + 64) as *const __m256i);
            let q8_3 = _mm256_loadu_si256(q8.add(j * 128 + 96) as *const __m256i);
            let q8s_0 = _mm256_maddubs_epi16(q3h_0, q8_0);
            let q8s_1 = _mm256_maddubs_epi16(q3h_1, q8_1);
            let q8s_2 = _mm256_maddubs_epi16(q3h_2, q8_2);
            let q8s_3 = _mm256_maddubs_epi16(q3h_3, q8_3);
            let mut p0 = _mm256_maddubs_epi16(q3l_0, q8_0);
            let mut p1 = _mm256_maddubs_epi16(q3l_1, q8_1);
            let mut p2 = _mm256_maddubs_epi16(q3l_2, q8_2);
            let mut p3 = _mm256_maddubs_epi16(q3l_3, q8_3);
            p0 = _mm256_sub_epi16(p0, q8s_0);
            p1 = _mm256_sub_epi16(p1, q8s_1);
            p2 = _mm256_sub_epi16(p2, q8s_2);
            p3 = _mm256_sub_epi16(p3, q8s_3);
            let sh = |r: usize| _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(r * 32) as *const __m256i);
            p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(0)), p0);
            p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(1)), p1);
            p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(2)), p2);
            p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh(3)), p3);
            let p02 = _mm256_add_epi32(p0, p1);
            let p23 = _mm256_add_epi32(p2, p3);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p02, p23));
        }
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_ps(acc)
}


/// Four-row interleaved Q3_K dot with a single activation (the down-projection
/// kernel): activation loads hoisted, four independent integer pipelines,
/// software prefetch per row. Bit-exact per-row with the single-row kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q3k_q8k_rows4_avx2(rows: [&[u8]; 4], act: &Q8ActK, out: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    #[rustfmt::skip]
    static K_SHUFFLE: [u8; 128] = [
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    ];
    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;
    let m3 = _mm256_set1_epi8(3);
    let mone = _mm256_set1_epi8(1);
    let m32 = _mm_set1_epi8(32);
    let nsb = rows[0].len() / 110;
    let sh0 = _mm256_loadu_si256(K_SHUFFLE.as_ptr() as *const __m256i);
    let sh1 = _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(32) as *const __m256i);
    let sh2 = _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(64) as *const __m256i);
    let sh3 = _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(96) as *const __m256i);
    let mut accs = [_mm256_setzero_ps(); 4];
    for i in 0..nsb {
        let q8 = act.qs.as_ptr().add(i * 256);
        let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
        let q8_1 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
        let q8_2 = _mm256_loadu_si256(q8.add(64) as *const __m256i);
        let q8_3 = _mm256_loadu_si256(q8.add(96) as *const __m256i);
        let q8_4 = _mm256_loadu_si256(q8.add(128) as *const __m256i);
        let q8_5 = _mm256_loadu_si256(q8.add(160) as *const __m256i);
        let q8_6 = _mm256_loadu_si256(q8.add(192) as *const __m256i);
        let q8_7 = _mm256_loadu_si256(q8.add(224) as *const __m256i);
        let ad = act.d[i];
        for t in 0..4usize {
            let blk = &rows[t][i * 110..];
            if pf_enabled() {
                let pfp = blk.as_ptr().wrapping_add(pf_dist() * 88);
                _mm_prefetch(pfp as *const i8, _MM_HINT_T0);
                _mm_prefetch(pfp.add(64) as *const i8, _MM_HINT_T0);
            }
            let d = ad * f16_at(blk, 108);
            let aux0 = u32::from_le_bytes([blk[96], blk[97], blk[98], blk[99]]);
            let aux1 = u32::from_le_bytes([blk[100], blk[101], blk[102], blk[103]]);
            let aux2 = u32::from_le_bytes([blk[104], blk[105], blk[106], blk[107]]);
            let scales128 = _mm_set_epi32(
                (((aux1 >> 4) & KMASK2) | (((aux2 >> 6) & KMASK1) << 4)) as i32,
                (((aux0 >> 4) & KMASK2) | (((aux2 >> 4) & KMASK1) << 4)) as i32,
                ((aux1 & KMASK2) | (((aux2 >> 2) & KMASK1) << 4)) as i32,
                ((aux0 & KMASK2) | ((aux2 & KMASK1) << 4)) as i32,
            );
            let scales128 = _mm_sub_epi8(scales128, m32);
            let all_scales = _mm256_cvtepi8_epi16(scales128);
            let l_scales = _mm256_extracti128_si256(all_scales, 0);
            let h_scales = _mm256_extracti128_si256(all_scales, 1);
            let scales = [
                _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
                _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
            ];
            let hbits = _mm256_loadu_si256(blk.as_ptr() as *const __m256i);
            let q3 = blk[32..96].as_ptr();
            let mut sumi = _mm256_setzero_si256();
            let mut bit = 0i32;
            for j in 0..2usize {
                let q3bits = _mm256_loadu_si256(q3.add(j * 32) as *const __m256i);
                let mut hi = |b: i32| {
                    let cnt = _mm_cvtsi32_si128(b);
                    let m = _mm256_sll_epi16(mone, cnt);
                    let v = _mm256_andnot_si256(hbits, m);
                    _mm256_slli_epi16(_mm256_srl_epi16(v, cnt), 2)
                };
                let q3l_0 = _mm256_and_si256(q3bits, m3);
                let q3h_0 = hi(bit);
                bit += 1;
                let q3l_1 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2), m3);
                let q3h_1 = hi(bit);
                bit += 1;
                let q3l_2 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 4), m3);
                let q3h_2 = hi(bit);
                bit += 1;
                let q3l_3 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 6), m3);
                let q3h_3 = hi(bit);
                bit += 1;
                let (a0, a1, a2, a3) = if j == 0 { (q8_0, q8_1, q8_2, q8_3) } else { (q8_4, q8_5, q8_6, q8_7) };
                let q8s_0 = _mm256_maddubs_epi16(q3h_0, a0);
                let q8s_1 = _mm256_maddubs_epi16(q3h_1, a1);
                let q8s_2 = _mm256_maddubs_epi16(q3h_2, a2);
                let q8s_3 = _mm256_maddubs_epi16(q3h_3, a3);
                let mut p0 = _mm256_maddubs_epi16(q3l_0, a0);
                let mut p1 = _mm256_maddubs_epi16(q3l_1, a1);
                let mut p2 = _mm256_maddubs_epi16(q3l_2, a2);
                let mut p3 = _mm256_maddubs_epi16(q3l_3, a3);
                p0 = _mm256_sub_epi16(p0, q8s_0);
                p1 = _mm256_sub_epi16(p1, q8s_1);
                p2 = _mm256_sub_epi16(p2, q8s_2);
                p3 = _mm256_sub_epi16(p3, q8s_3);
                p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh0), p0);
                p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh1), p1);
                p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh2), p2);
                p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], sh3), p3);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
            }
            accs[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), accs[t]);
        }
    }
    for t in 0..4usize {
        out[t] = hsum_ps(accs[t]);
    }
}


/// Multi-token fused Q3_K x Q8_K row dot, generic over width: weight-side
/// unpacking (scales + hi-bit expansion) paid once per row for all lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q3k_q8k_xn_avx2<const N: usize>(bytes: &[u8], acts: [&Q8ActK; N], out: &mut [f32; N]) {
    use std::arch::x86_64::*;
    #[rustfmt::skip]
    static K_SHUFFLE: [u8; 128] = [
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    ];
    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;
    let m3 = _mm256_set1_epi8(3);
    let mone = _mm256_set1_epi8(1);
    let m32 = _mm_set1_epi8(32);
    let mut accs = [_mm256_setzero_ps(); N];
    for (i, blk) in bytes.chunks_exact(110).enumerate() {
        let dw = f16_at(blk, 108);
        let aux0 = u32::from_le_bytes([blk[96], blk[97], blk[98], blk[99]]);
        let aux1 = u32::from_le_bytes([blk[100], blk[101], blk[102], blk[103]]);
        let aux2 = u32::from_le_bytes([blk[104], blk[105], blk[106], blk[107]]);
        let scales128 = _mm_set_epi32(
            (((aux1 >> 4) & KMASK2) | (((aux2 >> 6) & KMASK1) << 4)) as i32,
            (((aux0 >> 4) & KMASK2) | (((aux2 >> 4) & KMASK1) << 4)) as i32,
            ((aux1 & KMASK2) | (((aux2 >> 2) & KMASK1) << 4)) as i32,
            ((aux0 & KMASK2) | ((aux2 & KMASK1) << 4)) as i32,
        );
        let scales128 = _mm_sub_epi8(scales128, m32);
        let all_scales = _mm256_cvtepi8_epi16(scales128);
        let l_scales = _mm256_extracti128_si256(all_scales, 0);
        let h_scales = _mm256_extracti128_si256(all_scales, 1);
        let scales = [
            _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
            _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
        ];
        let sh = |r: usize| _mm256_loadu_si256(K_SHUFFLE.as_ptr().add(r * 32) as *const __m256i);
        let mut ssh = [[_mm256_setzero_si256(); 4]; 2];
        for j in 0..2usize {
            for r in 0..4usize {
                ssh[j][r] = _mm256_shuffle_epi8(scales[j], sh(r));
            }
        }
        let hbits = _mm256_loadu_si256(blk.as_ptr() as *const __m256i);
        let q3 = blk[32..96].as_ptr();
        // Hoisted hi-bit expansion + low extraction: weight-only, shared by lanes.
        let mut q3l = [[_mm256_setzero_si256(); 4]; 2];
        let mut q3h = [[_mm256_setzero_si256(); 4]; 2];
        let mut bit = 0i32;
        for j in 0..2usize {
            let q3bits = _mm256_loadu_si256(q3.add(j * 32) as *const __m256i);
            for p in 0..4usize {
                let cnt = _mm_cvtsi32_si128(bit);
                let m = _mm256_sll_epi16(mone, cnt);
                let v = _mm256_andnot_si256(hbits, m);
                q3h[j][p] = _mm256_slli_epi16(_mm256_srl_epi16(v, cnt), 2);
                bit += 1;
                q3l[j][p] = match p {
                    0 => _mm256_and_si256(q3bits, m3),
                    1 => _mm256_and_si256(_mm256_srli_epi16(q3bits, 2), m3),
                    2 => _mm256_and_si256(_mm256_srli_epi16(q3bits, 4), m3),
                    _ => _mm256_and_si256(_mm256_srli_epi16(q3bits, 6), m3),
                };
            }
        }
        for t in 0..N {
            let act = acts[t];
            let d = act.d[i] * dw;
            let q8 = act.qs.as_ptr().add(i * 256);
            let mut sumi = _mm256_setzero_si256();
            for j in 0..2usize {
                let q8_0 = _mm256_loadu_si256(q8.add(j * 128) as *const __m256i);
                let q8_1 = _mm256_loadu_si256(q8.add(j * 128 + 32) as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8.add(j * 128 + 64) as *const __m256i);
                let q8_3 = _mm256_loadu_si256(q8.add(j * 128 + 96) as *const __m256i);
                let q8s_0 = _mm256_maddubs_epi16(q3h[j][0], q8_0);
                let q8s_1 = _mm256_maddubs_epi16(q3h[j][1], q8_1);
                let q8s_2 = _mm256_maddubs_epi16(q3h[j][2], q8_2);
                let q8s_3 = _mm256_maddubs_epi16(q3h[j][3], q8_3);
                let mut p0 = _mm256_maddubs_epi16(q3l[j][0], q8_0);
                let mut p1 = _mm256_maddubs_epi16(q3l[j][1], q8_1);
                let mut p2 = _mm256_maddubs_epi16(q3l[j][2], q8_2);
                let mut p3 = _mm256_maddubs_epi16(q3l[j][3], q8_3);
                p0 = _mm256_sub_epi16(p0, q8s_0);
                p1 = _mm256_sub_epi16(p1, q8s_1);
                p2 = _mm256_sub_epi16(p2, q8s_2);
                p3 = _mm256_sub_epi16(p3, q8s_3);
                p0 = _mm256_madd_epi16(ssh[j][0], p0);
                p1 = _mm256_madd_epi16(ssh[j][1], p1);
                p2 = _mm256_madd_epi16(ssh[j][2], p2);
                p3 = _mm256_madd_epi16(ssh[j][3], p3);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
            }
            accs[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), accs[t]);
        }
    }
    for t in 0..N {
        out[t] = hsum_ps(accs[t]);
    }
}

/// Runtime-width multi-token q3k row dot.
pub fn dot_q3k_q8k_multi(bytes: &[u8], acts: &[&Q8ActK], out: &mut [f32]) {
    debug_assert_eq!(acts.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            match acts.len() {
                1 => {
                    out[0] = dot_q3k_q8k(bytes, acts[0]);
                    return;
                }
                2 => {
                    let mut o = [0f32; 2];
                    unsafe { dot_q3k_q8k_xn_avx2::<2>(bytes, [acts[0], acts[1]], &mut o) };
                    out.copy_from_slice(&o);
                    return;
                }
                3 => {
                    let mut o = [0f32; 3];
                    unsafe { dot_q3k_q8k_xn_avx2::<3>(bytes, [acts[0], acts[1], acts[2]], &mut o) };
                    out.copy_from_slice(&o);
                    return;
                }
                _ => {
                    let mut o = [0f32; 4];
                    unsafe { dot_q3k_q8k_xn_avx2::<4>(bytes, [acts[0], acts[1], acts[2], acts[3]], &mut o) };
                    out[..4].copy_from_slice(&o);
                    return;
                }
            }
        }
    }
    for (t, a) in acts.iter().enumerate() {
        out[t] = dot_q3k_q8k(bytes, a);
    }
}

/// Runtime-dispatched four-row Q3_K dot with a single activation.
pub fn dot_q3k_q8k_rows4(rows: [&[u8]; 4], act: &Q8ActK) -> [f32; 4] {
    let mut out = [0f32; 4];
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was just detected; rows share activation geometry.
            unsafe { dot_q3k_q8k_rows4_avx2(rows, act, &mut out) };
            return out;
        }
    }
    for t in 0..4 {
        out[t] = dot_q3k_q8k(rows[t], act);
    }
    out
}

/// Q3_K row . Q8_K activation entry point with runtime dispatch.
pub fn dot_q3k_q8k(bytes: &[u8], act: &Q8ActK) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was just detected.
            return unsafe { dot_q3k_q8k_avx2(bytes, act) };
        }
    }
    let mut block = [0f32; 256];
    let mut acc = 0f64;
    for (i, blk) in bytes.chunks_exact(110).enumerate() {
        dequant_block(GGML_TYPE_Q3_K, blk, &mut block);
        let d = act.d[i] as f64;
        for j in 0..256 {
            acc += block[j] as f64 * act.qs[i * 256 + j] as f64 * d;
        }
    }
    acc as f32
}


// ---------------------------------------------------------------------------
// Repacked row-interleaved q2_K layout and tiled batch GEMM.
//
// Port of llama.cpp's block_q2_Kx8 / ggml_gemm_q2_K_8x8_q8_K: eight rows are
// interleaved so that one SIMD register spans the same column chunk of all
// eight rows. The vectorization dimension becomes the ROW dimension, which
// eliminates every shuffle_epi8 and horizontal reduction of the row-wise
// kernel — the bottleneck that caps it at ~17 GMAC/s/core while the pure
// madd chain sustains 133. This is how llama.cpp reaches 44 tok/s CPU
// prefill on this machine; our batch expert path measured 4.4.
// ---------------------------------------------------------------------------

/// Bytes per interleaved superblock tile: d/dmin fp16 x8, scales 128, qs 512.
pub const Q2K_X8_TILE: usize = 32 + 128 + 512;

/// Repack `nrows` consecutive q2_K rows (must be a multiple of 8) of `cols`
/// columns into x8-interleaved tiles. Output tile order: row-group major,
/// then superblock index within the row.
pub fn repack_q2k_x8(data: &[u8], nrows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(nrows % 8, 0);
    assert_eq!(cols % 256, 0);
    let nb = cols / 256; // superblocks per row
    let rb = 84 * nb; // bytes per row
    assert_eq!(data.len(), nrows * rb);
    let mut out = vec![0u8; nrows * rb]; // same total size, rearranged
    for rg in 0..nrows / 8 {
        for x in 0..nb {
            // gather the 8 source superblocks: row r, superblock x
            let tile = rg * nb * Q2K_X8_TILE + x * Q2K_X8_TILE;
            // d / dmin: fp16 at offset 80/82 of each 84-byte block
            for i in 0..8 {
                let sb = (rg * 8 + i) * rb + x * 84;
                out[tile + i * 2] = data[sb + 80];
                out[tile + i * 2 + 1] = data[sb + 81];
                out[tile + 16 + i * 2] = data[sb + 82];
                out[tile + 16 + i * 2 + 1] = data[sb + 83];
            }
            // scales: out.scales[i] = in[src1].scales[src2]
            //   src1 = (i % 16) / 2, src2 = (i / 16) * 2 + (i % 2)
            for i in 0..128 {
                let src1 = (i % 16) / 2;
                let src2 = (i / 16) * 2 + (i % 2);
                let sb = (rg * 8 + src1) * rb + x * 84;
                out[tile + 32 + i] = data[sb + src2];
            }
            // qs: interleave 8 bytes at a time rotating across rows.
            // end = QK_K*2/8 = 64 iterations over the 512 output bytes
            let qs_out = tile + 32 + 128;
            for i in 0..64 {
                let src_id = i % 8;
                let src_offset = (i / 8) * 8;
                let sb = (rg * 8 + src_id) * rb + x * 84 + 16;
                out[qs_out + i * 8..qs_out + i * 8 + 8]
                    .copy_from_slice(&data[sb + src_offset..sb + src_offset + 8]);
            }
        }
    }
    out

}

/// Tiled q2_K x q8_K GEMM over x8-interleaved weights, validation port of
/// ggml_gemm_q2_K_8x8_q8_K_generic. Processes 8 rows x `ntok` tokens per
/// call. `tiles` is the repack_q2k_x8 output for the 8 rows; `cols` is the
/// row length. `acts` are per-token Q8ActK activations, indexed directly
/// (no q8x4 interleave yet — correctness first, vectorization after).
/// Output: `out[token][row 0..8]` accumulation order follows the reference.
pub fn gemm_q2k_x8_tile_scalar(
    tiles: &[u8],
    tile_row_group: usize,
    cols: usize,
    acts: &[&Q8ActK],
    out: &mut [Vec<f32>],
) {
    let nb = cols / 256;
    let ntok = acts.len();
    let base = tile_row_group * nb * Q2K_X8_TILE;
    for m in 0..ntok {
        let act = acts[m];
        for j in 0..8usize {
            let mut sumf = 0f32;
            let mut sum_minf = 0f32;
            for l in 0..nb {
                let tile = base + l * Q2K_X8_TILE;
                let d = f16_val(tiles[tile + j * 2], tiles[tile + j * 2 + 1]);
                let dmin = f16_val(tiles[tile + 16 + j * 2], tiles[tile + 16 + j * 2 + 1]);
                let scales = &tiles[tile + 32..tile + 32 + 128];
                let qs = &tiles[tile + 160..tile + 160 + 512];
                let mut acc_sb = 0i32;
                for k in 0..8usize {
                    let offset = ((k / 2) % 2) + j * 2;
                    let sc_base = (k / 4) * 64;
                    let s0 = (scales[sc_base + offset] & 0xF) as i32;
                    let s1 = (scales[sc_base + 16 + offset] & 0xF) as i32;
                    let s2 = (scales[sc_base + 32 + offset] & 0xF) as i32;
                    let s3 = (scales[sc_base + 48 + offset] & 0xF) as i32;
                    let mut sumi = 0i32;
                    for i in 0..8usize {
                        let byte = qs[k * 64 + j * 8 + i];
                        // column mapping for this superblock half:
                        // byte b=k*8+i; v0 col in half = (b/32)*128 + (b%32)
                        // within the 256-superblock. The activation index is
                        // direct: superblock l, column c.
                        let b = k * 8 + i;
                        let c0 = (b / 32) * 128 + (b % 32);
                        let v0 = (byte & 3) as i32;
                        let v1 = ((byte >> 2) & 3) as i32;
                        let v2 = ((byte >> 4) & 3) as i32;
                        let v3 = ((byte >> 6) & 3) as i32;
                        let a0 = act.qs[l * 256 + c0] as i32;
                        let a1 = act.qs[l * 256 + c0 + 32] as i32;
                        let a2 = act.qs[l * 256 + c0 + 64] as i32;
                        let a3 = act.qs[l * 256 + c0 + 96] as i32;
                        sumi += s0 * v0 * a0 + s1 * v1 * a1 + s2 * v2 * a2 + s3 * v3 * a3;
                    }
                    acc_sb = acc_sb.wrapping_add(sumi);
                }
                sumf += acc_sb as f32 * d * act.d[l];
                // mins: sum over the 16 subblock groups; original kernel
                // folds them as bsums pairs per scale byte.
                let mut mp = 0i32;
                for sb in 0..16usize {
                    let byte = scales[sb / 2 * 16 + (sb % 2) + j * 2];
                    let mn = (byte >> 4) as i32;
                    mp += mn * act.bsums[l * 16 + sb] as i32;
                }
                sum_minf += mp as f32 * dmin * act.d[l];
            }
            out[m][j] += sumf - sum_minf;
        }
    }
}

fn f16_val(lo: u8, hi: u8) -> f32 {
    f16::from_bits(u16::from_le_bytes([lo, hi])).to_f32()
}
