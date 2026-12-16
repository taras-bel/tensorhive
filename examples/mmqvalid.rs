// mmqvalid — numeric validation of the Rust driver-API MMQ path (mmq_q2k +
// mmq_quantize_d2s6) against an exact host reference. Mirrors the methodology
// of docs/bench-mmq-q2k.cu: random valid q2_K weights, dense random activations,
// reference uses quantized-dequantized activations (the kernel mathematically
// computes against int8-quantized inputs).

use std::ffi::c_void;

fn fp32_to_fp16(f: f32) -> u16 {
    // round-to-nearest-even fp16 conversion, sufficient for test data generation
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let man = bits & 0x7fffff;
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp < -14 {
        return sign;
    }
    let h = sign | (((exp + 15) as u16) << 10) | ((man >> 13) as u16);
    h
}

fn fp16_to_fp32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as u32;
    if exp == 0 {
        return f32::from_bits(sign) * (man as f32) * 2f32.powi(-24);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f800000);
    }
    f32::from_bits(sign | (((exp + 112) as u32) << 23) | (man << 13))
}

// block_q2_K: scales[16], qs[64], d fp16, dmin fp16 (84 bytes)
fn dequant_q2k(block: &[u8], out: &mut [f32]) {
    let d = fp16_to_fp32(u16::from_le_bytes([block[80], block[81]]));
    let min = fp16_to_fp32(u16::from_le_bytes([block[82], block[83]]));
    let scales = &block[0..16];
    let q = &block[16..80];
    let mut is = 0usize;
    let mut pos = 0usize;
    for half in 0..2 {
        let qbase = half * 32;
        let mut shift = 0u32;
        for _j in 0..4 {
            for sub in 0..2 {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = min * (sc >> 4) as f32;
                for l in 0..16 {
                    let byte = q[qbase + sub * 16 + l];
                    out[pos] = dl * ((byte >> shift) & 3) as f32 - ml;
                    pos += 1;
                }
            }
            shift += 2;
        }
    }
}

fn main() {
    let cu = match tensorhive::cuda::Cuda::load() {
        Some(c) => c,
        None => {
            println!("no cuda");
            return;
        }
    };
    println!("[+] cuda loaded, mmq_available={}", cu.mmq_available());
    if !cu.mmq_available() {
        println!("[!] MMQ kernels not loaded — FAIL");
        std::process::exit(1);
    }

    let rows = 512usize; // multiple of 128
    let cols = 1024usize; // multiple of 256, padded to 512 multiple already
    let width = 12usize; // exercises J16 with tile padding

    // random valid q2_K weights
    let mut rng: u64 = 0xabcdef;
    let mut rnd = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % 256) as u8
    };
    let blocks_per_row = cols / 256;
    let mut w = vec![0u8; rows * blocks_per_row * 84];
    for chunk in w.chunks_exact_mut(84) {
        for b in chunk.iter_mut().take(80) {
            *b = rnd();
        }
        let d = fp32_to_fp16(0.05f32).to_le_bytes();
        let dm = fp32_to_fp16(0.01f32).to_le_bytes();
        chunk[80] = d[0];
        chunk[81] = d[1];
        chunk[82] = dm[0];
        chunk[83] = dm[1];
    }

    // reference dequant
    let mut wref = vec![0f32; rows * cols];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * 84;
            let mut tmp = [0f32; 256];
            dequant_q2k(&w[off..off + 84], &mut tmp);
            wref[r * cols + b * 256..r * cols + b * 256 + 256].copy_from_slice(&tmp);
        }
    }

    // dense random activations, width x cols row-major
    let mut act = vec![0f32; width * cols];
    for v in act.iter_mut() {
        let r = (rnd() as f32 / 255.0) - 0.5;
        *v = r * 0.6;
    }

    // upload
    let dx = cu.alloc_buf(w.len()).expect("dx alloc");
    let dact = cu.alloc_buf(width * cols * 4).expect("dact alloc");
    let cols_padded = (cols + 511) & !511;
    let width_padded = 16usize; // ntj*J for width 12 with J16
    let yq_bytes = (cols_padded / 128) * width_padded * 144;
    let dyq = cu.alloc_buf(yq_bytes).expect("dyq alloc");
    let ddst = cu.alloc_buf(rows * width_padded * 4).expect("ddst alloc");
    if !cu.upload_bytes(&dx, &w) {
        println!("[!] weight upload failed");
        std::process::exit(1);
    }
    let act_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(act.as_ptr() as *const u8, act.len() * 4)
    };
    if !cu.upload_bytes(&dact, act_bytes) {
        println!("[!] act upload failed");
        std::process::exit(1);
    }

    // dense quantize (no ids) then gemm
    if !cu.mmq_quantize_d2s6(dact.ptr(), std::ptr::null_mut(), dyq.ptr(), cols, width, cols) {
        println!("[!] mmq_quantize_d2s6 launch failed");
        std::process::exit(1);
    }
    if !cu.mmq_q2k(dx.ptr(), dyq.ptr(), ddst.ptr(), rows, cols, width) {
        println!("[!] mmq_q2k launch failed");
        std::process::exit(1);
    }
    if !cu.sync_stream(cu.raw_stream()) {
        println!("[!] stream sync failed");
        std::process::exit(1);
    }

    // download dst — width columns token-major
    let mut out = vec![0u8; rows * width_padded * 4];
    if !cu.download_ptr(ddst.ptr(), &mut out) {
        println!("[!] download failed");
        std::process::exit(1);
    }
    let outf: &[f32] = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const f32, rows * width_padded) };

    // reference: quantize-dequantize activations per 64-value groups, fp32 matmul
    let mut bad = 0usize;
    let mut total = 0usize;
    let mut maxrel = 0.0f64;
    for c in 0..width {
        let mut aq = vec![0f32; cols];
        for kb in 0..cols / 128 {
            for half in 0..2 {
                let v0 = kb * 128 + half * 64;
                let mut amax = 0.0f32;
                for v in v0..v0 + 64 {
                    amax = amax.max(act[c * cols + v].abs());
                }
                if amax == 0.0 {
                    amax = 1.0;
                }
                let d_inv = 127.0 / amax;
                let d = 1.0 / d_inv;
                for v in v0..v0 + 64 {
                    let q = (act[c * cols + v] * d_inv).round() as i32;
                    aq[v] = q as f32 * d;
                }
            }
        }
        for r in (0..rows).step_by(7) {
            let mut acc = 0.0f64;
            for k in 0..cols {
                acc += wref[r * cols + k] as f64 * aq[k] as f64;
            }
            let got = outf[c * rows + r] as f64;
            let denom = if acc.abs() > 1.0 { acc.abs() } else { 1.0 };
            let rel = (got - acc).abs() / denom;
            if rel > maxrel {
                maxrel = rel;
            }
            if rel > 0.02 {
                bad += 1;
                if bad < 5 {
                    println!("  c{c} r{r}: got {got:+.4} exp {acc:+.4}");
                }
            }
            total += 1;
        }
    }
    println!(
        "[+] validation: {bad}/{total} bad, maxrel {maxrel:.4} {}",
        if bad == 0 { "PASS" } else { "FAIL" }
    );
    let _ = fp32_to_fp16(0.0); // silence unused in case of conditional compilation
    std::process::exit(if bad == 0 { 0 } else { 1 });
}

fn _unused(_: *mut c_void) {}
