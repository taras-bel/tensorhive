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
    // round-to-nearest-even on the 13 dropped mantissa bits
    let mut h = sign | (((exp + 15) as u16) << 10) | ((man >> 13) as u16);
    let dropped = man & 0x1fff;
    if dropped > 0x1000 || (dropped == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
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
        "[+] q2k validation: {bad}/{total} bad, maxrel {maxrel:.4} {}",
        if bad == 0 { "PASS" } else { "FAIL" }
    );
    let q2k_ok = bad == 0;

    // ------------------------------------------------------------------
    // q3_K down-projection validation: rows x cols q3_K weights, dense
    // activation, D4 reference (amax per 32 values).
    // block_q3_K: hmask[32], qs[64], scales[12], d fp16 — 110 bytes/256 vals.
    // ------------------------------------------------------------------
    let q3k_ok = if !cu.mmq3_available() {
        println!("[!] q3k MMQ kernels not loaded — FAIL");
        false
    } else {
        let rows = 512usize;
        let cols = 1024usize;
        let width = 12usize;
        let blocks_per_row = cols / 256;
        let mut w = vec![0u8; rows * blocks_per_row * 110];
        for chunk in w.chunks_exact_mut(110) {
            for b in chunk.iter_mut().take(109) {
                *b = rnd();
            }
            let d = fp32_to_fp16(0.05f32).to_le_bytes();
            chunk[108] = d[0];
            chunk[109] = d[1];
        }
        let mut wref = vec![0f32; rows * cols];
        for r in 0..rows {
            let rowb = &w[r * blocks_per_row * 110..(r + 1) * blocks_per_row * 110];
            let mut tmp = vec![0f32; cols];
            tensorhive::quant::dequant(11, rowb, &mut tmp).expect("q3k dequant");
            wref[r * cols..(r + 1) * cols].copy_from_slice(&tmp);
        }

        let mut act = vec![0f32; width * cols];
        for v in act.iter_mut() {
            let r = (rnd() as f32 / 255.0) - 0.5;
            *v = r * 0.6;
        }

        let dx = cu.alloc_buf(w.len()).expect("dx alloc");
        let dact = cu.alloc_buf(width * cols * 4).expect("dact alloc");
        let cols_padded = (cols + 511) & !511;
        let width_padded = 16usize;
        let yq_bytes = (cols_padded / 128) * width_padded * 144;
        let dyq = cu.alloc_buf(yq_bytes).expect("dyq alloc");
        let ddst = cu.alloc_buf(rows * width_padded * 4).expect("ddst alloc");
        if !cu.upload_bytes(&dx, &w) || !cu.upload_bytes(&dact, unsafe {
            std::slice::from_raw_parts(act.as_ptr() as *const u8, act.len() * 4)
        }) {
            println!("[!] q3k upload failed");
            std::process::exit(1);
        }
        if !cu.mmq_quantize_d4(dact.ptr(), std::ptr::null_mut(), dyq.ptr(), cols, width, cols) {
            println!("[!] mmq_quantize_d4 launch failed");
            std::process::exit(1);
        }
        if !cu.mmq_q3k(dx.ptr(), dyq.ptr(), ddst.ptr(), rows, cols, width) {
            println!("[!] mmq_q3k launch failed");
            std::process::exit(1);
        }
        if !cu.sync_stream(cu.raw_stream()) {
            println!("[!] stream sync failed");
            std::process::exit(1);
        }
        let mut out = vec![0u8; rows * width_padded * 4];
        if !cu.download_ptr(ddst.ptr(), &mut out) {
            println!("[!] download failed");
            std::process::exit(1);
        }
        let outf: &[f32] = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const f32, rows * width_padded) };

        // reference with per-32 quantized-dequantized activations (D4 layout)
        let mut bad = 0usize;
        let mut total = 0usize;
        let mut maxrel = 0.0f64;
        for c in 0..width {
            let mut aq = vec![0f32; cols];
            for kb in 0..cols / 32 {
                let v0 = kb * 32;
                let mut amax = 0.0f32;
                for v in v0..v0 + 32 {
                    amax = amax.max(act[c * cols + v].abs());
                }
                if amax == 0.0 {
                    amax = 1.0;
                }
                let d_inv = 127.0 / amax;
                let d = 1.0 / d_inv;
                for v in v0..v0 + 32 {
                    let q = (act[c * cols + v] * d_inv).round() as i32;
                    aq[v] = q as f32 * d;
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
                        println!("  q3k c{c} r{r}: got {got:+.4} exp {acc:+.4}");
                    }
                }
                total += 1;
            }
        }
        println!(
            "[+] q3k validation: {bad}/{total} bad, maxrel {maxrel:.4} {}",
            if bad == 0 { "PASS" } else { "FAIL" }
        );
        bad == 0
    };

    // ------------------------------------------------------------------
    // ids-gather validation (the production MoE path): activations live in a
    // batch slab, each expert sees a gathered subset. quantize_d2s6 with a
    // device ids array must produce rows matching the gathered reference.
    // ------------------------------------------------------------------
    let gather_ok = {
        let rows = 512usize;
        let cols = 1024usize;
        let slab_rows = 32usize; // batch slab rows
        let width = 12usize;     // gathered expert width
        // ids: shuffled subset with stride 2 plus a repeat — non-trivial gather
        let ids_h: Vec<i32> = vec![0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 20];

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
        let mut wref = vec![0f32; rows * cols];
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let off = (r * blocks_per_row + b) * 84;
                let mut tmp = [0f32; 256];
                dequant_q2k(&w[off..off + 84], &mut tmp);
                wref[r * cols + b * 256..r * cols + b * 256 + 256].copy_from_slice(&tmp);
            }
        }
        // slab activations: slab_rows distinct rows
        let mut slab = vec![0f32; slab_rows * cols];
        for v in slab.iter_mut() {
            let r = (rnd() as f32 / 255.0) - 0.5;
            *v = r * 0.6;
        }

        let dx = cu.alloc_buf(w.len()).expect("dx alloc");
        let dslab = cu.alloc_buf(slab_rows * cols * 4).expect("dslab alloc");
        let dids = cu.alloc_buf(width * 4).expect("dids alloc");
        let cols_padded = (cols + 511) & !511;
        let width_padded = 16usize;
        let yq_bytes = (cols_padded / 128) * width_padded * 144;
        let dyq = cu.alloc_buf(yq_bytes).expect("dyq alloc");
        let ddst = cu.alloc_buf(rows * width_padded * 4).expect("ddst alloc");
        let okup = cu.upload_bytes(&dx, &w)
            && cu.upload_bytes(&dslab, unsafe {
                std::slice::from_raw_parts(slab.as_ptr() as *const u8, slab.len() * 4)
            })
            && cu.upload_bytes(&dids, unsafe {
                std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, width * 4)
            });
        if !okup {
            println!("[!] gather upload failed");
            std::process::exit(1);
        }
        if !cu.mmq_quantize_d2s6(dslab.ptr(), dids.ptr(), dyq.ptr(), cols, width, cols) {
            println!("[!] gather quantize launch failed");
            std::process::exit(1);
        }
        if !cu.mmq_q2k(dx.ptr(), dyq.ptr(), ddst.ptr(), rows, cols, width) {
            println!("[!] gather mmq launch failed");
            std::process::exit(1);
        }
        if !cu.sync_stream(cu.raw_stream()) {
            println!("[!] stream sync failed");
            std::process::exit(1);
        }
        let mut out = vec![0u8; rows * width_padded * 4];
        if !cu.download_ptr(ddst.ptr(), &mut out) {
            println!("[!] download failed");
            std::process::exit(1);
        }
        let outf: &[f32] = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const f32, rows * width_padded) };

        // reference: token c of the expert = slab row ids[c], per-64 D2S6 quantization
        let mut bad = 0usize;
        let mut total = 0usize;
        let mut maxrel = 0.0f64;
        for c in 0..width {
            let src_row = ids_h[c] as usize;
            let mut aq = vec![0f32; cols];
            for kb in 0..cols / 128 {
                for half in 0..2 {
                    let v0 = kb * 128 + half * 64;
                    let mut amax = 0.0f32;
                    for v in v0..v0 + 64 {
                        amax = amax.max(slab[src_row * cols + v].abs());
                    }
                    if amax == 0.0 {
                        amax = 1.0;
                    }
                    let d_inv = 127.0 / amax;
                    let d = 1.0 / d_inv;
                    for v in v0..v0 + 64 {
                        let q = (slab[src_row * cols + v] * d_inv).round() as i32;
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
                        println!("  gather c{c} r{r}: got {got:+.4} exp {acc:+.4}");
                    }
                }
                total += 1;
            }
        }
        println!(
            "[+] gather validation: {bad}/{total} bad, maxrel {maxrel:.4} {}",
            if bad == 0 { "PASS" } else { "FAIL" }
        );
        bad == 0
    };

    // ------------------------------------------------------------------
    // q5_K validation (dense attention-output projections): random q5_K
    // weights, DS4 reference — half2(d,sum) per 32, mins via q5_K dequant.
    // block_q5_K: d fp16, dmin fp16, scales[12], hmask[32], qs[64] — 176b/256.
    // ------------------------------------------------------------------
    let q5k_ok = if !cu.mmq5_available() {
        println!("[!] q5k MMQ kernels not loaded — FAIL");
        false
    } else {
        let rows = 512usize;
        let cols: usize = std::env::var("MMQVALID_COLS").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        let width: usize = std::env::var("MMQVALID_WIDTH").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
        let blocks_per_row = cols / 256;
        let mut w = vec![0u8; rows * blocks_per_row * 176];
        for chunk in w.chunks_exact_mut(176) {
            for b in chunk.iter_mut().take(172) {
                *b = rnd();
            }
            if std::env::var("MMQVALID_SMALLSC").is_ok() {
                for b in chunk.iter_mut().skip(4).take(12) {
                    *b &= 0x33; // keep scales/mins small — physically sane magnitudes
                }
            }
            // d and dmin fp16 small positive
            let d = fp32_to_fp16(0.05f32).to_le_bytes();
            let dm = if std::env::var("MMQVALID_NOMIN").is_ok() { fp32_to_fp16(0.0f32).to_le_bytes() } else { fp32_to_fp16(0.01f32).to_le_bytes() };
            chunk[0] = d[0];
            chunk[1] = d[1];
            chunk[2] = dm[0];
            chunk[3] = dm[1];
        }
        let mut wref = vec![0f32; rows * cols];
        for r in 0..rows {
            let rowb = &w[r * blocks_per_row * 176..(r + 1) * blocks_per_row * 176];
            let mut tmp = vec![0f32; cols];
            tensorhive::quant::dequant(13, rowb, &mut tmp).expect("q5k dequant");
            wref[r * cols..(r + 1) * cols].copy_from_slice(&tmp);
        }

        let mut act = vec![0f32; width * cols];
        for v in act.iter_mut() {
            let r = (rnd() as f32 / 255.0) - 0.5;
            *v = r * 0.6;
        }
        let impulse_pos: i64 = std::env::var("MMQVALID_IMPULSE").ok().and_then(|v| v.parse().ok()).unwrap_or(-1);
        if impulse_pos >= 0 {
            for v in act.iter_mut() { *v = 0.0; }
            for c in 0..width {
                act[c * cols + impulse_pos as usize] = 1.0;
            }
        }
        if let Ok(kbs) = std::env::var("MMQVALID_ONEBLOCK") {
            let kb: usize = kbs.parse().unwrap_or(0);
            let mut tmp = vec![0f32; width * cols];
            for c in 0..width {
                for t in 0..32 {
                    tmp[c * cols + kb * 32 + t] = act[c * cols + kb * 32 + t];
                }
            }
            act = tmp;
        }
        if std::env::var("MMQVALID_UNIFORM").is_ok() {
            // every 32-value block constant -> quantization error-free by construction
            for c in 0..width {
                for kb in 0..cols / 32 {
                    let v = 0.05 + 0.002 * ((kb * 7 + c * 13) % 11) as f32;
                    for t in 0..32 {
                        act[c * cols + kb * 32 + t] = v;
                    }
                }
            }
        }

        let dx = cu.alloc_buf(w.len()).expect("dx alloc");
        let dact = cu.alloc_buf(width * cols * 4).expect("dact alloc");
        let cols_padded = (cols + 511) & !511;
        let width_padded = 16usize;
        let yq_bytes = (cols_padded / 128) * width_padded * 144;
        let dyq = cu.alloc_buf(yq_bytes).expect("dyq alloc");
        let ddst = cu.alloc_buf(rows * width_padded * 4).expect("ddst alloc");
        if !cu.upload_bytes(&dx, &w) || !cu.upload_bytes(&dact, unsafe {
            std::slice::from_raw_parts(act.as_ptr() as *const u8, act.len() * 4)
        }) {
            println!("[!] q5k upload failed");
            std::process::exit(1);
        }
        if !cu.mmq_quantize_ds4(dact.ptr(), std::ptr::null_mut(), dyq.ptr(), cols, width, cols) {
            println!("[!] mmq_quantize_ds4 launch failed");
            std::process::exit(1);
        }
        if !cu.mmq_q5k(dx.ptr(), dyq.ptr(), ddst.ptr(), rows, cols, width) {
            println!("[!] mmq_q5k launch failed");
            std::process::exit(1);
        }
        if !cu.sync_stream(cu.raw_stream()) {
            println!("[!] stream sync failed");
            std::process::exit(1);
        }
        let mut out = vec![0u8; rows * width_padded * 4];
        if !cu.download_ptr(ddst.ptr(), &mut out) {
            println!("[!] download failed");
            std::process::exit(1);
        }
        let outf: &[f32] = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const f32, rows * width_padded) };

        // reference: per-32 quantized-dequantized activations
        let mut bad = 0usize;
        let mut total = 0usize;
        let mut maxrel = 0.0f64;
        for c in 0..width {
            let mut aq = vec![0f32; cols];
            for kb in 0..cols / 32 {
                let v0 = kb * 32;
                let mut amax = 0.0f32;
                for v in v0..v0 + 32 {
                    amax = amax.max(act[c * cols + v].abs());
                }
                if amax == 0.0 {
                    amax = 1.0;
                }
                let d_inv = 127.0 / amax;
                let d = fp16_to_fp32(fp32_to_fp16(1.0 / d_inv));
                for v in v0..v0 + 32 {
                    let q = (act[c * cols + v] * d_inv).round() as i32;
                    aq[v] = q as f32 * d;
                }
            }
            for r in (0..rows).step_by(7) {
                let mut acc = 0.0f64;
                if impulse_pos >= 0 {
                    acc = wref[r * cols + impulse_pos as usize] as f64;
                } else {
                    for k in 0..cols {
                        acc += wref[r * cols + k] as f64 * aq[k] as f64;
                    }
                }
                let got = outf[c * rows + r] as f64;
                // scale-aware denominator: random-sign sums cancel, so error
                // must be measured against the magnitude of the summands,
                // not the (often near-zero) result — otherwise fp-level noise
                // masquerades as large relative error.
                // fp-noise-aware metric: error relative to the root-sum-square
                // of products — the natural magnitude scale of the dot. fp16
                // activation scales inject ~2^-11 relative noise per block which
                // cancellation can otherwise amplify into phantom "errors".
                let mut rss = 0.0f64;
                if impulse_pos < 0 {
                    for k in 0..cols {
                        let p = wref[r * cols + k] as f64 * aq[k] as f64;
                        rss += p * p;
                    }
                    rss = rss.sqrt();
                } else {
                    rss = acc.abs();
                }
                let denom = if rss > 1e-9 { rss } else { 1.0 };
                let rel = (got - acc).abs() / denom;
                if rel > maxrel {
                    maxrel = rel;
                }
                if rel > 0.01 {
                    bad += 1;
                    if bad < 5 {
                        println!("  q5k c{c} r{r}: got {got:+.4} exp {acc:+.4}");
                    }
                }
                total += 1;
            }
        }
        println!(
            "[+] q5k validation: {bad}/{total} bad, maxrel {maxrel:.4} {}",
            if bad == 0 { "PASS" } else { "FAIL" }
        );
        bad == 0
    };

    // ------------------------------------------------------------------
    // q8_0 validation (dense attn_k/attn_v): block_q8_0 = fp16 scale + 32
    // int8 = 34 bytes per 32 values. D4 activation layout.
    // ------------------------------------------------------------------
    let q8a_ok = if !cu.mmq8_available() {
        println!("[!] q8_0 MMQ kernels not loaded — FAIL");
        false
    } else {
        let rows = 512usize;
        let cols = 1024usize;
        let width = 12usize;
        let blocks_per_row = cols / 32;
        let mut w = vec![0u8; rows * blocks_per_row * 34];
        for chunk in w.chunks_exact_mut(34) {
            for b in chunk.iter_mut().skip(2) {
                *b = rnd();
            }
            // small positive fp16 scale so weights are O(0.1)
            let d = fp32_to_fp16(0.004f32).to_le_bytes();
            chunk[0] = d[0];
            chunk[1] = d[1];
        }
        let mut wref = vec![0f32; rows * cols];
        for r in 0..rows {
            let rowb = &w[r * blocks_per_row * 34..(r + 1) * blocks_per_row * 34];
            let mut tmp = vec![0f32; cols];
            tensorhive::quant::dequant(8, rowb, &mut tmp).expect("q8_0 dequant");
            wref[r * cols..(r + 1) * cols].copy_from_slice(&tmp);
        }

        let mut act = vec![0f32; width * cols];
        for v in act.iter_mut() {
            let r = (rnd() as f32 / 255.0) - 0.5;
            *v = r * 0.6;
        }
        let imp8: i64 = std::env::var("MMQVALID_IMPULSE").ok().and_then(|v| v.parse().ok()).unwrap_or(-1);
        if imp8 >= 0 {
            for v in act.iter_mut() { *v = 0.0; }
            for c in 0..width {
                act[c * cols + imp8 as usize] = 1.0;
            }
        }

        let dx = cu.alloc_buf(w.len()).expect("dx alloc");
        let dact = cu.alloc_buf(width * cols * 4).expect("dact alloc");
        let cols_padded = (cols + 511) & !511;
        let width_padded = 16usize;
        let yq_bytes = (cols_padded / 128) * width_padded * 144;
        let dyq = cu.alloc_buf(yq_bytes).expect("dyq alloc");
        let ddst = cu.alloc_buf(rows * width_padded * 4).expect("ddst alloc");
        if !cu.upload_bytes(&dx, &w) || !cu.upload_bytes(&dact, unsafe {
            std::slice::from_raw_parts(act.as_ptr() as *const u8, act.len() * 4)
        }) {
            println!("[!] q8a upload failed");
            std::process::exit(1);
        }
        if !cu.mmq_quantize_d4(dact.ptr(), std::ptr::null_mut(), dyq.ptr(), cols, width, cols) {
            println!("[!] mmq_quantize_d4 launch failed");
            std::process::exit(1);
        }
        if !cu.mmq_q8a(dx.ptr(), dyq.ptr(), ddst.ptr(), rows, cols, width) {
            println!("[!] mmq_q8a launch failed");
            std::process::exit(1);
        }
        if !cu.sync_stream(cu.raw_stream()) {
            println!("[!] stream sync failed");
            std::process::exit(1);
        }
        let mut out = vec![0u8; rows * width_padded * 4];
        if !cu.download_ptr(ddst.ptr(), &mut out) {
            println!("[!] download failed");
            std::process::exit(1);
        }
        let outf: &[f32] = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const f32, rows * width_padded) };

        let mut bad = 0usize;
        let mut total = 0usize;
        let mut maxrel = 0.0f64;
        for c in 0..width {
            let mut aq = vec![0f32; cols];
            for kb in 0..cols / 32 {
                let v0 = kb * 32;
                let mut amax = 0.0f32;
                for v in v0..v0 + 32 {
                    amax = amax.max(act[c * cols + v].abs());
                }
                if amax == 0.0 {
                    amax = 1.0;
                }
                let d_inv = 127.0 / amax;
                let d = fp16_to_fp32(fp32_to_fp16(1.0 / d_inv));
                for v in v0..v0 + 32 {
                    let q = (act[c * cols + v] * d_inv).round() as i32;
                    aq[v] = q as f32 * d;
                }
            }
            for r in (0..rows).step_by(7) {
                let mut acc = 0.0f64;
                let mut rss = 0.0f64;
                if imp8 >= 0 {
                    acc = wref[r * cols + imp8 as usize] as f64;
                    rss = acc.abs();
                } else {
                    for k in 0..cols {
                        let p = wref[r * cols + k] as f64 * aq[k] as f64;
                        acc += p;
                        rss += p * p;
                    }
                }
                rss = rss.sqrt();
                let got = outf[c * rows + r] as f64;
                let denom = if rss > 1e-9 { rss } else { 1.0 };
                let rel = (got - acc).abs() / denom;
                if rel > maxrel {
                    maxrel = rel;
                }
                if rel > 0.01 {
                    bad += 1;
                    if bad < 5 {
                        println!("  q8a c{c} r{r}: got {got:+.4} exp {acc:+.4}");
                    }
                }
                total += 1;
            }
        }
        println!(
            "[+] q8a validation: {bad}/{total} bad, maxrel {maxrel:.4} {}",
            if bad == 0 { "PASS" } else { "FAIL" }
        );
        bad == 0
    };

    let _ = fp32_to_fp16(0.0); // silence unused in case of conditional compilation
    std::process::exit(if q2k_ok && q3k_ok && gather_ok && q5k_ok && q8a_ok { 0 } else { 1 });
}

fn _unused(_: *mut c_void) {}
