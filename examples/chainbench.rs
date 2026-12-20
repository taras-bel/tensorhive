// Serial-dependency cost of the production expert chain kernel sequence.
// The production exp event window measures 125-225us/layer; isolated kernels
// sum to ~50-60us. This bench times the exact dependent sequence end-to-end
// in-stream — the pure kernel+serialization floor without host resolution
// gaps. The difference indicts either kernels or pipeline.
use tensorhive::cuda::Cuda;

fn main() {
    let cu = match Cuda::load() {
        Some(c) => c,
        None => {
            eprintln!("no cuda");
            return;
        }
    };
    // production shapes: embd 2048, ff 512, 8 routed + 1 shared
    let embd = 2048usize;
    let ff = 512usize;
    let nexp = 9usize;
    let routed = 8usize;
    // weights: routed gate/up q4k (row 1152b), routed down q5k (row 352b),
    // shared gate/up/down q8_0 (row cols/32*34)
    let rb_gu4k = 1152usize;
    let rb_d5k = 352usize;
    let rb_gu8 = 2048 / 32 * 34;
    let rb_d8 = 512 / 32 * 34;
    // one weight set suffices for timing realism (L2-warmth slightly
    // optimistic, but the question is serialization not bandwidth)
    let mut weights = Vec::new();
    let mut mkw = |cu: &Cuda, bytes: usize| {
        let b = cu.alloc_buf(bytes).unwrap();
        let host = vec![0x5au8; bytes.min(1 << 20)];
        cu.upload_bytes(&b, &host[..host.len().min(bytes)]);
        weights.push(b);
        weights.len() - 1
    };
    // 18 phaseA mats: 16 routed q4k + 2 shared q8_0; 9 down mats: 8 q5k + 1 q8_0
    for _ in 0..16 {
        mkw(&cu, 512 * rb_gu4k);
    }
    for _ in 0..2 {
        mkw(&cu, 512 * rb_gu8);
    }
    for _ in 0..8 {
        mkw(&cu, 2048 * rb_d5k);
    }
    mkw(&cu, 2048 * rb_d8);
    // table: byte layout as production — [0..144) phaseA ptrs, [144..216) down, [216..252) weights
    let tab = cu.alloc_buf(256).unwrap();
    {
        let mut ptrs = [0u8; 256];
        for m in 0..18 {
            let p = weights[m].ptr() as u64;
            ptrs[m * 8..m * 8 + 8].copy_from_slice(&p.to_le_bytes());
        }
        for m in 0..9 {
            let p = weights[18 + m].ptr() as u64;
            ptrs[144 + m * 8..144 + m * 8 + 8].copy_from_slice(&p.to_le_bytes());
        }
        for e in 0..9 {
            ptrs[216 + e * 4..216 + e * 4 + 4].copy_from_slice(&0.11f32.to_le_bytes());
        }
        cu.upload_bytes(&tab, &ptrs);
    }
    // workspaces
    let xbuf = cu.alloc_buf(embd * 4 + 4096).unwrap();
    cu.upload_bytes(&xbuf, &vec![1u8; embd * 4]);
    let q8x = cu.alloc_buf(embd + embd / 32 * 4 + 64).unwrap();
    let q8x_sc = unsafe { q8x.ptr().add((embd + 15) & !15) };
    let gu = cu.alloc_buf(2 * nexp * ff * 4 + nexp * embd * 4 + 4096).unwrap();
    let q8a = cu.alloc_buf(nexp * ff + nexp * (ff / 32) * 4 + 64).unwrap();
    let q8a_sc = unsafe { q8a.ptr().add((nexp * ff + 15) & !15) };
    let ffout = cu.alloc_buf(embd * 4).unwrap();
    // quantize input once outside timing (its cost is tiny and constant)
    // measure the chain sequence imperatively, serial-dependent
    let ev0 = cu.evt_new();
    let ev1 = cu.evt_new();
    let iters = 300;
    let run_seq = |cu: &Cuda| {
        // quantize x (1 node)
        cu.quantize_q8_batch_to(&xbuf, 1, embd, q8x.ptr(), q8x_sc);
        // phaseA routed: q4k 16 mats interleaved — table at base
        cu.gemv_multi_raw(12, tab.ptr(), ff, embd, rb_gu4k, rb_gu4k / 144, 2 * routed, q8x.ptr(), q8x_sc, gu.ptr(), 0, 0, ff);
        // phaseA shared: q8_0 2 mats at [128..144)
        let sh_tab = unsafe { tab.ptr().add(128) };
        let sh_y = unsafe { (gu.ptr() as *mut f32).add(2 * routed * ff) } as *mut std::ffi::c_void;
        cu.gemv_multi_raw(8, sh_tab, ff, embd, rb_gu8, rb_gu8 / 34, 2, q8x.ptr(), q8x_sc, sh_y, 0, 0, ff);
        // silu+quant (1 node)
        cu.silu_quant_multi_dev(&gu, q8a.ptr(), q8a_sc, ff, nexp);
        // down routed q5k 8 mats at [144..)
        let tb_down = unsafe { tab.ptr().add(144) };
        cu.gemv_multi_raw(13, tb_down, embd, ff, rb_d5k, rb_d5k / 176, routed, q8a.ptr(), q8a_sc, gu.ptr(), ff, ff / 32, embd);
        // down shared q8_0 1 mat
        let sh_b_tab = unsafe { tab.ptr().add(144 + routed * 8) };
        let sh_q8 = unsafe { q8a.ptr().add(routed * ff) };
        let sh_q8d = unsafe { q8a_sc.add(routed * (ff / 32) * 4) };
        let sh_b_y = unsafe { (gu.ptr() as *mut f32).add(routed * embd) } as *mut std::ffi::c_void;
        cu.gemv_multi_raw(8, sh_b_tab, embd, ff, rb_d8, rb_d8 / 34, 1, sh_q8, sh_q8d, sh_b_y, 0, 0, embd);
        // waxpy (1 node)
        let tw = unsafe { tab.ptr().add(216) };
        cu.waxpy_reduce_dev(&gu, tw, &ffout, embd, nexp);
    };
    // warm
    for _ in 0..5 {
        run_seq(&cu);
    }
    cu.sync_dev();
    cu.evt_mark(ev0);
    for _ in 0..iters {
        run_seq(&cu);
    }
    cu.evt_mark(ev1);
    cu.sync_dev();
    let ms = cu.evt_ms(ev0, ev1);
    eprintln!(
        "[chainseq] serial-dependent expert chain: {:.1}us/iter over {} iters ({} nodes)",
        ms as f64 * 1000.0 / iters as f64,
        iters,
        8
    );
    eprintln!("reference: production exp event window 125-225us/layer, kernel-bandwidth sum est 45-60us");

    // variant B: fused downcomb replaces 3 nodes (down routed+shared+waxpy)
    let run_fused = |cu: &Cuda| {
        cu.quantize_q8_batch_to(&xbuf, 1, embd, q8x.ptr(), q8x_sc);
        cu.gemv_multi_raw(12, tab.ptr(), ff, embd, rb_gu4k, rb_gu4k / 144, 2 * routed, q8x.ptr(), q8x_sc, gu.ptr(), 0, 0, ff);
        let sh_tab = unsafe { tab.ptr().add(128) };
        let sh_y = unsafe { (gu.ptr() as *mut f32).add(2 * routed * ff) } as *mut std::ffi::c_void;
        cu.gemv_multi_raw(8, sh_tab, ff, embd, rb_gu8, rb_gu8 / 34, 2, q8x.ptr(), q8x_sc, sh_y, 0, 0, ff);
        cu.silu_quant_multi_dev(&gu, q8a.ptr(), q8a_sc, ff, nexp);
        let tb_down = unsafe { tab.ptr().add(144) };
        let tw = unsafe { tab.ptr().add(216) };
        cu.exp_downcomb_dev(13, tb_down, tw, q8a.ptr(), q8a_sc, ffout.ptr(), embd, ff, rb_d5k, rb_d5k / 176, nexp, ff, ff / 32);
    };
    for _ in 0..5 {
        run_fused(&cu);
    }
    cu.sync_dev();
    cu.evt_mark(ev0);
    for _ in 0..iters {
        run_fused(&cu);
    }
    cu.evt_mark(ev1);
    cu.sync_dev();
    let ms = cu.evt_ms(ev0, ev1);
    eprintln!(
        "[chainseq] with fused downcomb: {:.1}us/iter (6 nodes)",
        ms as f64 * 1000.0 / iters as f64
    );

    // variant C: both fusions — phaseA merged + downcomb (4 nodes)
    let run_both = |cu: &Cuda| {
        cu.quantize_q8_batch_to(&xbuf, 1, embd, q8x.ptr(), q8x_sc);
        cu.exp_phasea_dev(12, tab.ptr(), ff, embd, rb_gu4k, rb_gu4k / 144, 2 * nexp, q8x.ptr(), q8x_sc, gu.ptr(), 0, 0, ff);
        cu.silu_quant_multi_dev(&gu, q8a.ptr(), q8a_sc, ff, nexp);
        let tb_down = unsafe { tab.ptr().add(144) };
        let tw = unsafe { tab.ptr().add(216) };
        cu.exp_downcomb_dev(13, tb_down, tw, q8a.ptr(), q8a_sc, ffout.ptr(), embd, ff, rb_d5k, rb_d5k / 176, nexp, ff, ff / 32);
    };
    for _ in 0..5 {
        run_both(&cu);
    }
    cu.sync_dev();
    cu.evt_mark(ev0);
    for _ in 0..iters {
        run_both(&cu);
    }
    cu.evt_mark(ev1);
    cu.sync_dev();
    let ms = cu.evt_ms(ev0, ev1);
    eprintln!(
        "[chainseq] both fusions (4 nodes): {:.1}us/iter",
        ms as f64 * 1000.0 / iters as f64
    );

    // variant D: phaseA merge only, split phaseB
    let run_paonly = |cu: &Cuda| {
        cu.quantize_q8_batch_to(&xbuf, 1, embd, q8x.ptr(), q8x_sc);
        cu.exp_phasea_dev(12, tab.ptr(), ff, embd, rb_gu4k, rb_gu4k / 144, 2 * nexp, q8x.ptr(), q8x_sc, gu.ptr(), 0, 0, ff);
        cu.silu_quant_multi_dev(&gu, q8a.ptr(), q8a_sc, ff, nexp);
        let tb_down = unsafe { tab.ptr().add(144) };
        cu.gemv_multi_raw(13, tb_down, embd, ff, rb_d5k, rb_d5k / 176, routed, q8a.ptr(), q8a_sc, gu.ptr(), ff, ff / 32, embd);
        let sh_b_tab = unsafe { tab.ptr().add(144 + routed * 8) };
        let sh_q8 = unsafe { q8a.ptr().add(routed * ff) };
        let sh_q8d = unsafe { q8a_sc.add(routed * (ff / 32) * 4) };
        let sh_b_y = unsafe { (gu.ptr() as *mut f32).add(routed * embd) } as *mut std::ffi::c_void;
        cu.gemv_multi_raw(8, sh_b_tab, embd, ff, rb_d8, rb_d8 / 34, 1, sh_q8, sh_q8d, sh_b_y, 0, 0, embd);
        let tw = unsafe { tab.ptr().add(216) };
        cu.waxpy_reduce_dev(&gu, tw, &ffout, embd, nexp);
    };
    for _ in 0..5 {
        run_paonly(&cu);
    }
    cu.sync_dev();
    cu.evt_mark(ev0);
    for _ in 0..iters {
        run_paonly(&cu);
    }
    cu.evt_mark(ev1);
    cu.sync_dev();
    let ms = cu.evt_ms(ev0, ev1);
    eprintln!(
        "[chainseq] phaseA-merge only (7 nodes): {:.1}us/iter",
        ms as f64 * 1000.0 / iters as f64
    );

    // prefix decomposition: where does serial time go? cumulative prefixes
    for (label, upto) in [("quantize", 1), ("+phaseA-routed", 2), ("+phaseA-shared", 3), ("+siluquant", 4), ("+down-routed", 5)] {
        cu.sync_dev();
        cu.evt_mark(ev0);
        for _ in 0..iters {
            cu.quantize_q8_batch_to(&xbuf, 1, embd, q8x.ptr(), q8x_sc);
            if upto >= 2 {
                cu.gemv_multi_raw(12, tab.ptr(), ff, embd, rb_gu4k, rb_gu4k / 144, 2 * routed, q8x.ptr(), q8x_sc, gu.ptr(), 0, 0, ff);
            }
            if upto >= 3 {
                let sh_tab = unsafe { tab.ptr().add(128) };
                let sh_y = unsafe { (gu.ptr() as *mut f32).add(2 * routed * ff) } as *mut std::ffi::c_void;
                cu.gemv_multi_raw(8, sh_tab, ff, embd, rb_gu8, rb_gu8 / 34, 2, q8x.ptr(), q8x_sc, sh_y, 0, 0, ff);
            }
            if upto >= 4 {
                cu.silu_quant_multi_dev(&gu, q8a.ptr(), q8a_sc, ff, nexp);
            }
            if upto >= 5 {
                let tb_down = unsafe { tab.ptr().add(144) };
                cu.gemv_multi_raw(13, tb_down, embd, ff, rb_d5k, rb_d5k / 176, routed, q8a.ptr(), q8a_sc, gu.ptr(), ff, ff / 32, embd);
            }
        }
        cu.evt_mark(ev1);
        cu.sync_dev();
        let ms = cu.evt_ms(ev0, ev1);
        eprintln!("[prefix] {label}: {:.1}us", ms as f64 * 1000.0 / iters as f64);
    }
}
