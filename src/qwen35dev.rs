//! qwen35 device-resident decode forward: the whole single-token step runs as
//! one enqueued chain on the CUDA stream — hidden state, GDN recurrence state,
//! conv history and KV cache never leave the device. One sync per token.
//!
//! Correctness contract: must validate token-identical against the host
//! forward (qwen35.rs) on greedy decode; any setup failure falls back to host.

use std::ffi::c_void;
use std::sync::Arc;

use crate::cuda::{Cuda, DevBuf};
use crate::qwen35::{Q35Config, Q35Exp};
use crate::quant;

pub struct Q35Dev {
    trace_pos0: std::cell::Cell<bool>,
    graph_state: std::cell::Cell<usize>, // 0 cold, 1 warmed, 2 ready, 3 disabled
    graph_exec: std::cell::Cell<usize>,
    cu: Arc<Cuda>,
    recurrent: Vec<bool>,
    attn_index: Vec<i32>,
    rec_index: Vec<i32>, // layer -> attention-layer ordinal or -1
    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    eps: f32,
    rope_base: f32,
    rope_dim: usize,
    dc: usize,
    hd: usize,
    nkh: usize,
    nvh: usize,
    val_dim: usize,
    conv_ch: usize,
    key_dim: usize,

    pos_buf: DevBuf,
    x: DevBuf,
    xn: DevBuf,
    xt: DevBuf,
    sa: DevBuf, // projection scratch slabs
    sb: DevBuf,
    sc: DevBuf,
    sd: DevBuf,
    att_q: DevBuf,
    att_gate: DevBuf,
    att_k: DevBuf,
    att_v: DevBuf,
    att_out: DevBuf,
    att_scores: DevBuf,
    gdn_state: DevBuf,
    conv_hist: DevBuf,
    kv_k: DevBuf,
    kv_v: DevBuf,
    pub kv_cap: usize,
    logits: DevBuf,
    q8q: DevBuf,
    q8d: DevBuf,
    q8s: DevBuf,

    attn_norm_w: DevBuf,
    post_norm_w: DevBuf,
    out_norm_w: DevBuf,
    ssm_conv_w: DevBuf,
    ssm_dt_w: DevBuf,
    ssm_a_w: DevBuf,
    ssm_norm_w: DevBuf,
    attn_qnorm_w: DevBuf,
    attn_knorm_w: DevBuf,
    signs5: DevBuf,
    signs6: DevBuf,
    signs17: DevBuf,
    sign_scale: f32,

    // resident quant weight pointers per layer
    wqkv: Vec<*mut c_void>,
    wqkv_rows: Vec<usize>,
    wz: Vec<*mut c_void>,
    wbeta: Vec<*mut c_void>,
    walpha: Vec<*mut c_void>,
    wbeta_dtype: u32,
    walpha_dtype: u32,
    beta_alpha_fused: Vec<bool>,
    wssmout: Vec<*mut c_void>,
    wattq: Vec<*mut c_void>,
    wattk: Vec<*mut c_void>,
    wattv: Vec<*mut c_void>,
    wattnout: Vec<*mut c_void>,
    wgate: Vec<*mut c_void>,
    wup: Vec<*mut c_void>,
    wdown: Vec<*mut c_void>,
    whead: *mut c_void,
    head_rows: usize,
    head_dtype: u32,
    tq: u32,
}

fn aptr(v: &mut *mut c_void) -> *mut c_void { v as *mut *mut c_void as *mut c_void }
fn ai(v: &mut i32) -> *mut c_void { v as *mut i32 as *mut c_void }
fn af(v: &mut f32) -> *mut c_void { v as *mut f32 as *mut c_void }

impl Q35Dev {
    pub fn new(eng: &Q35Exp, kv_cap: usize) -> Option<Self> {
        let cu = eng.w.cuda.as_ref()?.clone();
        let cfg: &Q35Config = &eng.cfg;
        let hd = cfg.ssm_d_state;
        let nkh = cfg.ssm_n_group;
        let nvh = cfg.ssm_dt_rank;
        let key_dim = hd * nkh;
        let val_dim = cfg.ssm_d_inner;
        let conv_ch = key_dim * 2 + val_dim;
        let n_layer = cfg.n_layer;
        let ne = cfg.n_embd;
        if hd != 128 {
            return None; // recurrence kernel is sized around hd=128 rows
        }

        let up_f32 = |slabs: &[Vec<f32>]| -> Option<DevBuf> {
            let total: usize = slabs.iter().map(|v| v.len()).sum();
            let mut flat = Vec::with_capacity(total);
            for v in slabs {
                flat.extend_from_slice(v);
            }
            let buf = cu.alloc_buf(flat.len() * 4)?;
            if cu.upload(&buf, &flat) { Some(buf) } else { None }
        };
        let up_one = |v: &[f32]| -> Option<DevBuf> {
            let buf = cu.alloc_buf(v.len() * 4)?;
            if cu.upload(&buf, v) { Some(buf) } else { None }
        };
        let up_zeros = |n: usize| -> Option<DevBuf> {
            let buf = cu.alloc_buf(n * 4)?;
            if cu.upload(&buf, &vec![0.0f32; n]) { Some(buf) } else { None }
        };

        let attn_norm_w = up_f32(&eng.attn_norm)?;
        let post_norm_w = up_f32(&eng.post_norm)?;
        let out_norm_w = up_one(&eng.output_norm)?;
        let ssm_conv_w = up_f32(&eng.ssm_conv)?;
        let ssm_dt_w = up_f32(&eng.ssm_dt)?;
        let ssm_a_w = up_f32(&eng.ssm_a)?;
        let ssm_norm_w = up_f32(&eng.ssm_norm)?;
        let attn_qnorm_w = up_f32(&eng.attn_q_norm)?;
        let attn_knorm_w = up_f32(&eng.attn_k_norm)?;

        let had = eng.w.had.as_ref();
        let sign_up = |width: usize| -> Option<DevBuf> {
            match had.and_then(|h| h.signs.get(&width)) {
                Some(sg) => up_one(sg),
                None => up_one(&vec![1.0f32; width]),
            }
        };
        let signs5 = sign_up(5120)?;
        let signs6 = sign_up(6144)?;
        let signs17 = sign_up(17408)?;
        let sign_scale = 1.0f32 / (had.map(|h| h.block).unwrap_or(1024) as f32).sqrt();

        let alloc = |bytes: usize| cu.alloc_buf(bytes);
        let pos_buf = alloc(16)?;
        let x = alloc(ne * 4)?;
        let xn = alloc(ne * 4)?;
        let xt = alloc(17408 * 4)?;
        let max_rows = 17408usize.max(conv_ch + val_dim).max(cfg.n_head * 2 * cfg.head_dim);
        let sa = alloc(max_rows * 4)?;
        let sb = alloc(max_rows * 4)?;
        let sc = alloc(max_rows * 4)?;
        let sd = alloc(max_rows * 4)?;
        let att_q = alloc(cfg.n_head * cfg.head_dim * 4)?;
        let att_gate = alloc(cfg.n_head * cfg.head_dim * 4)?;
        let att_k = alloc(cfg.n_head_kv * cfg.head_dim * 4)?;
        let att_v = alloc(cfg.n_head_kv * cfg.head_dim * 4)?;
        let att_out = alloc(cfg.n_head * cfg.head_dim * 4)?;
        let att_scores = alloc(cfg.n_head * kv_cap.max(64) * 4)?;
        let gdn_state = up_zeros(n_layer * nvh * hd * hd)?;
        let conv_hist = up_zeros(n_layer * conv_ch * (cfg.ssm_d_conv - 1))?;
        let n_attn = cfg.recurrent.iter().filter(|r| !**r).count().max(1);
        let kv_k = alloc(n_attn * kv_cap * cfg.n_head_kv * cfg.head_dim * 4)?;
        let kv_v = alloc(n_attn * kv_cap * cfg.n_head_kv * cfg.head_dim * 4)?;
        let logits = alloc(260000 * 4)?;
        // q8 activation scratch for dp4a gemv paths (head q3k)
        let q8q = alloc(65536 + 256)?;
        let q8d = alloc(4096 * 4)?;
        let q8s = alloc(4096 * 4)?;

        let mut attn_index = vec![-1i32; n_layer];
        let mut rec_index = vec![-1i32; n_layer];
        let mut ai_cnt = 0;
        let mut rc_cnt = 0;
        for l in 0..n_layer {
            if cfg.recurrent[l] {
                rec_index[l] = rc_cnt;
                rc_cnt += 1;
            }
            if !cfg.recurrent[l] {
                attn_index[l] = ai_cnt;
                ai_cnt += 1;
            }
        }

        let tq = quant::GGML_TYPE_TQ1_0;
        let wres = |eng: &Q35Exp, name: &str| -> Option<(*mut c_void, usize, usize, u32)> {
            let t = eng.w.t(name).ok()?;
            let cols = t.dims[0] as usize;
            let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
            let bytes = eng.w.g.tensor_bytes(t).ok()?;
            let ptr = cu.weight_ptr_quant(name, rows, cols, t.dtype, bytes)?;
            Some((ptr, rows, cols, t.dtype))
        };

        let mut s = Self {
            trace_pos0: std::cell::Cell::new(false),
            graph_state: std::cell::Cell::new(0),
            graph_exec: std::cell::Cell::new(0),
            cu: cu.clone(),
            recurrent: cfg.recurrent.clone(),
            attn_index,
            rec_index,
            n_layer,
            n_embd: ne,
            n_ff: cfg.n_ff,
            n_head: cfg.n_head,
            n_head_kv: cfg.n_head_kv,
            head_dim: cfg.head_dim,
            eps: cfg.eps,
            rope_base: cfg.rope_base,
            rope_dim: cfg.rope_dim,
            dc: cfg.ssm_d_conv,
            hd,
            nkh,
            nvh,
            val_dim,
            conv_ch,
            key_dim,
            pos_buf,
            x,
            xn,
            xt,
            sa,
            sb,
            sc,
            sd,
            att_q,
            att_gate,
            att_k,
            att_v,
            att_out,
            att_scores,
            gdn_state,
            conv_hist,
            kv_k,
            kv_v,
            kv_cap,
            logits,
            q8q,
            q8d,
            q8s,
            attn_norm_w,
            post_norm_w,
            out_norm_w,
            ssm_conv_w,
            ssm_dt_w,
            ssm_a_w,
            ssm_norm_w,
            attn_qnorm_w,
            attn_knorm_w,
            signs5,
            signs6,
            signs17,
            sign_scale,
            wqkv: vec![std::ptr::null_mut(); n_layer],
            wqkv_rows: vec![0; n_layer],
            wz: vec![std::ptr::null_mut(); n_layer],
            wbeta: vec![std::ptr::null_mut(); n_layer],
            walpha: vec![std::ptr::null_mut(); n_layer],
            wbeta_dtype: 0,
            walpha_dtype: 0,
            beta_alpha_fused: vec![false; n_layer],
            wssmout: vec![std::ptr::null_mut(); n_layer],
            wattq: vec![std::ptr::null_mut(); n_layer],
            wattk: vec![std::ptr::null_mut(); n_layer],
            wattv: vec![std::ptr::null_mut(); n_layer],
            wattnout: vec![std::ptr::null_mut(); n_layer],
            wgate: vec![std::ptr::null_mut(); n_layer],
            wup: vec![std::ptr::null_mut(); n_layer],
            wdown: vec![std::ptr::null_mut(); n_layer],
            whead: std::ptr::null_mut(),
            head_rows: 0,
            head_dtype: tq,
            tq,
        };
        for l in 0..n_layer {
            if s.recurrent[l] {
                let qcat = format!("blk.{l}.attn_qkv_gate.weight");
                let qplain = format!("blk.{l}.attn_qkv.weight");
                let (qname, fused_qz) = if eng.w.t(&qcat).is_ok() { (qcat, true) } else { (qplain, false) };
                let (p, rows, _c, dt) = wres(eng, &qname)?;
                if dt != tq { return None; }
                s.wqkv[l] = p;
                s.wqkv_rows[l] = rows;
                if fused_qz {
                    // fused: z rows live at conv_ch..conv_ch+val_dim of the same output
                    s.wz[l] = p;
                } else {
                    let zname = format!("blk.{l}.attn_gate.weight");
                    let (pz, _r, _c, dtz) = wres(eng, &zname)?;
                    if dtz != tq { return None; }
                    s.wz[l] = pz;
                }
                let bacat = format!("blk.{l}.ssm_beta_alpha.weight");
                if eng.w.t(&bacat).is_ok() {
                    let (pb, _r, _c, dtb) = wres(eng, &bacat)?;
                    s.wbeta[l] = pb;
                    s.walpha[l] = pb;
                    s.wbeta_dtype = dtb;
                    s.walpha_dtype = dtb;
                    s.beta_alpha_fused[l] = true;
                } else {
                    let bname = format!("blk.{l}.ssm_beta.weight");
                    let aname = format!("blk.{l}.ssm_alpha.weight");
                    let (pb, _r, _c, dtb) = wres(eng, &bname)?;
                    let (pa, _r2, _c2, dta) = wres(eng, &aname)?;
                    s.wbeta[l] = pb;
                    s.walpha[l] = pa;
                    s.wbeta_dtype = dtb;
                    s.walpha_dtype = dta;
                }
                let so = format!("blk.{l}.ssm_out.weight");
                let (pso, _r, _c, dso) = wres(eng, &so)?;
                if dso != tq { return None; }
                s.wssmout[l] = pso;
            } else {
                for (fmt, slot) in [("attn_q", 0usize), ("attn_k", 1), ("attn_v", 2), ("attn_output", 3)] {
                    let name = format!("blk.{l}.{fmt}.weight");
                    let (p, _r, _c, dt) = wres(eng, &name)?;
                    if dt != tq { return None; }
                    match slot {
                        0 => s.wattq[l] = p,
                        1 => s.wattk[l] = p,
                        2 => s.wattv[l] = p,
                        _ => s.wattnout[l] = p,
                    }
                }
            }
            for (fmt, slot) in [("ffn_gate", 0usize), ("ffn_up", 1), ("ffn_down", 2)] {
                let name = format!("blk.{l}.{fmt}.weight");
                let (p, _r, _c, dt) = wres(eng, &name)?;
                if dt != tq { return None; }
                match slot {
                    0 => s.wgate[l] = p,
                    1 => s.wup[l] = p,
                    _ => s.wdown[l] = p,
                }
            }
        }
        let hname = if eng.w.t("output.weight").is_ok() { "output.weight" } else { "token_embd.weight" };
        let (ph, hr, _c, dth) = wres(eng, hname)?;
        s.whead = ph;
        s.head_rows = hr;
        s.head_dtype = dth;
        Some(s)
    }

    fn off(ptr: *mut c_void, floats: usize) -> *mut c_void {
        unsafe { (ptr as *mut u8).add(floats * 4) as *mut c_void }
    }

    fn rmsnorm(&self, x: *mut c_void, w: *mut c_void, out: *mut c_void, n: i32) -> bool {
        let mut xv = x;
        let mut wv = w;
        let mut ov = out;
        let mut nv = n;
        let mut epsv = self.eps;
        let mut arr: [*mut c_void; 5] = [aptr(&mut xv), aptr(&mut wv), aptr(&mut ov), ai(&mut nv), af(&mut epsv)];
        self.cu.launch("rmsnorm", 1, 256, 0, &mut arr)
    }

    fn fwht(&self, xin: *mut c_void, signs: &DevBuf, out: *mut c_void, width: usize) -> bool {
        let mut xv = xin;
        let mut sv = signs.ptr();
        let mut ov = out;
        let mut scale = self.sign_scale;
        let mut arr: [*mut c_void; 4] = [aptr(&mut xv), aptr(&mut sv), aptr(&mut ov), af(&mut scale)];
        self.cu.launch("fwht1024", (width / 1024) as u32, 1024, 0, &mut arr)
    }

    fn gemv(&self, w: *mut c_void, rows: usize, cols: usize, dtype: u32, x: *mut c_void, y: *mut c_void) -> bool {
        self.cu.gemv_dev_raw_float_ptr(w, rows, cols, dtype, x, y)
    }

    /// Enqueue the full single-token forward. `emb` is the host-dequantized
    /// embedding row; pos the token position. On success the logits are in the
    /// device logits buffer — caller syncs and downloads once.
    pub fn forward_step(&self, emb: &[f32], pos: usize) -> bool {
        self.trace_pos0.set(pos == 0);
        if pos >= self.kv_cap {
            return false;
        }
        if !self.cu.upload(&self.x, emb) {
            return false;
        }
        let posi = [pos as i32];
        let posb = unsafe { std::slice::from_raw_parts(posi.as_ptr() as *const u8, 4) };
        if !self.cu.upload_bytes_raw(self.pos_buf.ptr(), posb) {
            return false;
        }
        // Decode-step kernel sequence is position-independent (pos is read
        // from device memory in-kernel), so after one imperative warm-up it
        // captures into a CUDA graph and replays — collapsing ~1000 stream
        // launches per step into one graph launch.
        let nograph = std::env::var_os("TENSORHIVE_Q35DEV_NOGRAPH").is_some()
            || std::env::var_os("TENSORHIVE_Q35DEV_TRACE").is_some();
        match self.graph_state.get() {
            2 if !nograph => return self.cu.launch_graph(self.graph_exec.get()),
            3 => return self.step_kernels(),
            _ => {}
        }
        if nograph || !self.cu.graphs_available() {
            self.graph_state.set(3);
            return self.step_kernels();
        }
        if self.graph_state.get() == 0 {
            // first use: imperative — weights become resident, caches warm
            self.graph_state.set(1);
            return self.step_kernels();
        }
        let _guard = self.cu.capture_lock();
        if !self.cu.begin_capture() {
            eprintln!("[qwen35dev] graph begin_capture failed");
            self.graph_state.set(3);
            return self.step_kernels();
        }
        let rec_ok = self.step_kernels();
        let exec = self.cu.end_capture_instantiate();
        match exec {
            Some(g) if rec_ok => {
                self.graph_exec.set(g);
                self.graph_state.set(2);
                eprintln!("[qwen35dev] graph capture ok — replaying decode steps");
                // capture does not execute — replay for this step's real output
                self.cu.launch_graph(g)
            }
            _ => {
                eprintln!("[qwen35dev] graph instantiate failed rec_ok={rec_ok}");
                self.graph_state.set(3);
                rec_ok
            }
        }
    }

    fn step_kernels(&self) -> bool {
        let ne = self.n_embd as i32;
        let width5 = self.n_embd;
        let width6 = self.val_dim;
        let width17 = self.n_ff;
        for l in 0..self.n_layer {
            let nw = Self::off(self.attn_norm_w.ptr(), l * self.n_embd);
            if !self.rmsnorm(self.x.ptr(), nw, self.xn.ptr(), ne) {
                return false;
            }
            if self.trace_pos0.get() {
                self.dbg_vec(&format!("l{l}.attn_norm"), self.xn.ptr(), self.n_embd);
            }
            if self.recurrent[l] {
                if !self.gdn_layer(l, width5, width6) {
                    return false;
                }
            } else if !self.attention_layer(l, width5) {
                return false;
            }
            // ffn block
            let pw = Self::off(self.post_norm_w.ptr(), l * self.n_embd);
            if !self.rmsnorm(self.x.ptr(), pw, self.xn.ptr(), ne) {
                return false;
            }
            if !self.fwht(self.xn.ptr(), &self.signs5, self.xt.ptr(), width5) {
                return false;
            }
            if !self.gemv(self.wgate[l], self.n_ff, self.n_embd, self.tq, self.xt.ptr(), self.sa.ptr()) {
                return false;
            }
            if !self.gemv(self.wup[l], self.n_ff, self.n_embd, self.tq, self.xt.ptr(), self.sb.ptr()) {
                return false;
            }
            if self.trace_pos0.get() {
                self.dbg_vec(&format!("l{l}.ffn_gate"), self.sa.ptr(), self.n_ff);
                self.dbg_vec(&format!("l{l}.ffn_up"), self.sb.ptr(), self.n_ff);
            }
            {
                let mut gv = self.sa.ptr();
                let mut uv = self.sb.ptr();
                let mut ov = self.sc.ptr();
                let mut nv = self.n_ff as i32;
                let mut arr: [*mut c_void; 4] = [aptr(&mut gv), aptr(&mut uv), aptr(&mut ov), ai(&mut nv)];
                if !self.cu.launch("silu_mul_inplace", ((self.n_ff + 255) / 256) as u32, 256, 0, &mut arr) {
                    return false;
                }
            }
            if self.trace_pos0.get() {
                self.dbg_vec(&format!("l{l}.ffn_act"), self.sc.ptr(), self.n_ff);
            }
            if !self.fwht(self.sc.ptr(), &self.signs17, self.xt.ptr(), width17) {
                return false;
            }
            if !self.gemv(self.wdown[l], self.n_embd, self.n_ff, self.tq, self.xt.ptr(), self.sa.ptr()) {
                return false;
            }
            if self.trace_pos0.get() {
                self.dbg_vec(&format!("l{l}.ffn_downout"), self.sa.ptr(), self.n_embd);
            }
            let mut xv = self.x.ptr();
            let mut yv = self.sa.ptr();
            let mut nv = ne;
            let mut arr: [*mut c_void; 3] = [aptr(&mut xv), aptr(&mut yv), ai(&mut nv)];
            if !self.cu.launch("vadd_inplace", ((self.n_embd + 255) / 256) as u32, 256, 0, &mut arr) {
                return false;
            }
        }
        // head: output.weight/token_embd are NOT in the folding list — raw input.
        // q3k runs the dp4a/q8-activation path (gemv_q3_k_q8v2): quantize xn
        // once and reuse — the scalar fp32 kernel was 6.7ms/step at 81GB/s.
        if !self.rmsnorm(self.x.ptr(), self.out_norm_w.ptr(), self.xn.ptr(), ne) {
            return false;
        }
        let row_bytes = crate::quant::nbytes(self.head_dtype, self.n_embd).unwrap_or(0);
        let nblocks = if self.head_dtype == crate::quant::GGML_TYPE_Q3_K { row_bytes / 110 } else { 0 };
        let q8ok = std::env::var_os("TENSORHIVE_Q35DEV_NOQ8HEAD").is_none() && self.head_dtype == crate::quant::GGML_TYPE_Q3_K && self.n_embd % 256 == 0 && row_bytes > 0 && {
            let mut a_x = self.xn.ptr();
            let mut a_q = self.q8q.ptr();
            let mut a_d = self.q8d.ptr();
            let mut a_s = self.q8s.ptr();
            let mut a_n = self.n_embd as i32;
            let mut qargs: [*mut c_void; 5] = [aptr(&mut a_x), aptr(&mut a_q), aptr(&mut a_d), aptr(&mut a_s), ai(&mut a_n)];
            let qwarps = (self.n_embd / 32) as u32;
            self.cu.launch("quantize_q8", ((qwarps + 3) / 4).max(1), 128, 0, &mut qargs)
        };
        if q8ok {
            return self.cu.gemv_dev_q8x_ptr(
                self.whead, row_bytes, nblocks, self.head_rows, self.n_embd, self.head_dtype,
                self.q8q.ptr(), self.q8d.ptr(), self.logits.ptr(),
            );
        }
        self.gemv(self.whead, self.head_rows, self.n_embd, self.head_dtype, self.xn.ptr(), self.logits.ptr())
    }

    fn gdn_layer(&self, l: usize, width5: usize, width6: usize) -> bool {
        let ri = self.rec_index[l] as usize;
        let conv_ch = self.conv_ch;
        let val_dim = self.val_dim;
        let key_dim = self.key_dim;
        let ne = self.n_embd;
        if !self.fwht(self.xn.ptr(), &self.signs5, self.xt.ptr(), width5) {
            return false;
        }
        let qkv_rows = self.wqkv_rows[l];
        if !self.gemv(self.wqkv[l], qkv_rows, ne, self.tq, self.xt.ptr(), self.sa.ptr()) {
            return false;
        }
        if self.trace_pos0.get() {
            self.dbg_vec(&format!("l{l}.qkv"), self.sa.ptr(), conv_ch);
        }
        // z gate: fused tensors carry z in rows conv_ch.. of the same output
        let z_ptr = if self.wz[l] == self.wqkv[l] && self.wqkv_rows[l] > conv_ch {
            Self::off(self.sa.ptr(), conv_ch)
        } else {
            if !self.gemv(self.wz[l], val_dim, ne, self.tq, self.xt.ptr(), self.sd.ptr()) {
                return false;
            }
            self.sd.ptr()
        };
        // beta/alpha: raw (untransformed) input xn, contiguous in sc[0..2nvh]
        if self.beta_alpha_fused[l] {
            if !self.gemv(self.wbeta[l], 2 * self.nvh, ne, self.wbeta_dtype, self.xn.ptr(), self.sc.ptr()) {
                return false;
            }
        } else {
            if !self.gemv(self.wbeta[l], self.nvh, ne, self.wbeta_dtype, self.xn.ptr(), self.sc.ptr()) {
                return false;
            }
            if !self.gemv(self.walpha[l], self.nvh, ne, self.walpha_dtype, self.xn.ptr(), Self::off(self.sc.ptr(), self.nvh)) {
                return false;
            }
        }
        // depthwise conv on sa[0..conv_ch], in-place
        {
            let mut xin = self.sa.ptr();
            let mut wv = Self::off(self.ssm_conv_w.ptr(), ri * self.dc * conv_ch);
            let mut hv = Self::off(self.conv_hist.ptr(), l * conv_ch * (self.dc - 1));
            let mut ov = self.sa.ptr();
            let mut cv = conv_ch as i32;
            let mut dcv = self.dc as i32;
            let mut arr: [*mut c_void; 6] = [aptr(&mut xin), aptr(&mut wv), aptr(&mut hv), aptr(&mut ov), ai(&mut cv), ai(&mut dcv)];
            if !self.cu.launch("gdn_conv_step", ((conv_ch + 255) / 256) as u32, 256, 0, &mut arr) {
                return false;
            }
        }
        if self.trace_pos0.get() {
            self.dbg_vec(&format!("l{l}.conv_out"), self.sa.ptr(), conv_ch);
        }
        // l2norm q rows and k rows — contiguous first 2*key_dim, nkh rows each
        {
            let mut vv = self.sa.ptr();
            let mut hdv = self.hd as i32;
            let mut nrv = (2 * self.nkh) as i32;
            let mut epsv = self.eps;
            let mut arr: [*mut c_void; 4] = [aptr(&mut vv), ai(&mut hdv), ai(&mut nrv), af(&mut epsv)];
            let rows = 2 * self.nkh;
            if !self.cu.launch("l2norm_rows", rows as u32, 32, 0, &mut arr) {
                return false;
            }
        }
        // recurrence: per-layer state slab, head_out -> sb
        {
            let mut sv = Self::off(self.gdn_state.ptr(), l * self.nvh * self.hd * self.hd);
            let mut qv = self.sa.ptr();
            let mut kv = Self::off(self.sa.ptr(), key_dim);
            let mut vv = Self::off(self.sa.ptr(), 2 * key_dim);
            let mut bav = self.sc.ptr();
            let mut dtv = Self::off(self.ssm_dt_w.ptr(), ri * self.nvh);
            let mut av = Self::off(self.ssm_a_w.ptr(), ri * self.nvh);
            let mut ov = self.sb.ptr();
            let mut hdv = self.hd as i32;
            let mut nvhv = self.nvh as i32;
            let mut nkhv = self.nkh as i32;
            let mut arr: [*mut c_void; 11] = [
                aptr(&mut sv), aptr(&mut qv), aptr(&mut kv), aptr(&mut vv), aptr(&mut bav),
                aptr(&mut dtv), aptr(&mut av), aptr(&mut ov), ai(&mut hdv), ai(&mut nvhv), ai(&mut nkhv),
            ];
            if !self.cu.launch("gdn_recurrence", self.nvh as u32, 128, 0, &mut arr) {
                return false;
            }
        }
        if self.trace_pos0.get() {
            self.dbg_vec(&format!("l{l}.head_out"), self.sb.ptr(), self.nvh * self.hd);
        }
        // gated norm in-place on sb
        {
            let mut ov = self.sb.ptr();
            let mut zv = z_ptr;
            let mut nwv = Self::off(self.ssm_norm_w.ptr(), ri * self.hd);
            let mut hdv = self.hd as i32;
            let mut nvhv = self.nvh as i32;
            let mut epsv = self.eps;
            let mut arr: [*mut c_void; 6] = [aptr(&mut ov), aptr(&mut zv), aptr(&mut nwv), ai(&mut hdv), ai(&mut nvhv), af(&mut epsv)];
            if !self.cu.launch("gdn_gated_norm", self.nvh as u32, 128, 0, &mut arr) {
                return false;
            }
        }
        if self.trace_pos0.get() {
            self.dbg_vec(&format!("l{l}.gated_normed"), self.sb.ptr(), self.nvh * self.hd);
        }
        // perm tiled->grouped into sc, then hadamard width6
        {
            let mut iv = self.sb.ptr();
            let mut ov = Self::off(self.sc.ptr(), 4096); // sc[0..2nvh] holds ba — perm destination must not clobber it; offset clear of it
            let mut nkv = self.nkh as i32;
            let mut repv = (self.nvh / self.nkh) as i32;
            let mut hdv = self.hd as i32;
            let mut arr: [*mut c_void; 5] = [aptr(&mut iv), aptr(&mut ov), ai(&mut nkv), ai(&mut repv), ai(&mut hdv)];
            let total = self.nvh * self.hd;
            if !self.cu.launch("perm_vhead", ((total + 255) / 256) as u32, 256, 0, &mut arr) {
                return false;
            }
            if !self.fwht(Self::off(self.sc.ptr(), 4096), &self.signs6, self.xt.ptr(), width6) {
                return false;
            }
        }
        if !self.gemv(self.wssmout[l], ne, val_dim, self.tq, self.xt.ptr(), self.sa.ptr()) {
            return false;
        }
        if self.trace_pos0.get() {
            self.dbg_vec(&format!("l{l}.attn_out"), self.sa.ptr(), ne);
        }
        let mut xv = self.x.ptr();
        let mut yv = self.sa.ptr();
        let mut nv = ne as i32;
        let mut arr: [*mut c_void; 3] = [aptr(&mut xv), aptr(&mut yv), ai(&mut nv)];
        self.cu.launch("vadd_inplace", ((ne + 255) / 256) as u32, 256, 0, &mut arr)
    }

    fn attention_layer(&self, l: usize, width5: usize) -> bool {
        let ne = self.n_embd;
        let nh = self.n_head;
        let nkv = self.n_head_kv;
        let hd = self.head_dim;
        if !self.fwht(self.xn.ptr(), &self.signs5, self.xt.ptr(), width5) {
            return false;
        }
        if !self.gemv(self.wattq[l], nh * 2 * hd, ne, self.tq, self.xt.ptr(), self.sa.ptr()) {
            return false;
        }
        if !self.gemv(self.wattk[l], nkv * hd, ne, self.tq, self.xt.ptr(), self.att_k.ptr()) {
            return false;
        }
        if !self.gemv(self.wattv[l], nkv * hd, ne, self.tq, self.xt.ptr(), self.att_v.ptr()) {
            return false;
        }
        // deinterleave q/gate
        {
            let mut qgv = self.sa.ptr();
            let mut qv = self.att_q.ptr();
            let mut gv = self.att_gate.ptr();
            let mut nhv = nh as i32;
            let mut hdv = hd as i32;
            let mut arr: [*mut c_void; 5] = [aptr(&mut qgv), aptr(&mut qv), aptr(&mut gv), ai(&mut nhv), ai(&mut hdv)];
            if !self.cu.launch("qgate_split", ((nh * hd + 255) / 256) as u32, 256, 0, &mut arr) {
                return false;
            }
        }
        if self.trace_pos0.get() {
            self.dbg_vec(&format!("l{l}.k_raw"), self.att_k.ptr(), nkv * hd);
        }
        // per-head rmsnorm q/k in-place
        {
            let mut xv = self.att_q.ptr();
            let mut wv = Self::off(self.attn_qnorm_w.ptr(), self.attn_index[l] as usize * hd);
            let mut hdv = hd as i32;
            let mut epsv = self.eps;
            let mut arr: [*mut c_void; 4] = [aptr(&mut xv), aptr(&mut wv), ai(&mut hdv), af(&mut epsv)];
            if !self.cu.launch("rmsnorm_heads", nh as u32, 128, 0, &mut arr) {
                return false;
            }
        }
        {
            let mut xv = self.att_k.ptr();
            let mut wv = Self::off(self.attn_knorm_w.ptr(), self.attn_index[l] as usize * hd);
            let mut hdv = hd as i32;
            let mut epsv = self.eps;
            let mut arr: [*mut c_void; 4] = [aptr(&mut xv), aptr(&mut wv), ai(&mut hdv), af(&mut epsv)];
            if !self.cu.launch("rmsnorm_heads", nkv as u32, 128, 0, &mut arr) {
                return false;
            }
        }
        if self.trace_pos0.get() {
            self.dbg_vec(&format!("l{l}.k_normed"), self.att_k.ptr(), nkv * hd);
        }
        // partial rope
        {
            let mut qv = self.att_q.ptr();
            let mut kv = self.att_k.ptr();
            let mut pv = self.pos_buf.ptr();
            let mut nhv = nh as i32;
            let mut nkvv = nkv as i32;
            let mut hdv = hd as i32;
            let mut nrv = self.rope_dim as i32;
            let mut basev = self.rope_base;
            let mut arr: [*mut c_void; 8] = [
                aptr(&mut qv), aptr(&mut kv), aptr(&mut pv), ai(&mut nhv), ai(&mut nkvv), ai(&mut hdv), ai(&mut nrv), af(&mut basev),
            ];
            let total = ((nh + nkv) * self.rope_dim / 2).max(1);
            if !self.cu.launch("rope_partial_q35", ((total + 255) / 256) as u32, 256, 0, &mut arr) {
                return false;
            }
        }
        if self.trace_pos0.get() {
            self.dbg_vec(&format!("l{l}.q_roped"), self.att_q.ptr(), nh * hd);
            self.dbg_vec(&format!("l{l}.k_roped"), self.att_k.ptr(), nkv * hd);
        }
        let ai_idx = self.attn_index[l];
        if ai_idx < 0 {
            return false;
        }
        let kv_stride = self.kv_cap * nkv * hd;
        let kk = Self::off(self.kv_k.ptr(), ai_idx as usize * kv_stride);
        let vv = Self::off(self.kv_v.ptr(), ai_idx as usize * kv_stride);
        {
            let mut kv2 = self.att_k.ptr();
            let mut vv2 = self.att_v.ptr();
            let mut kcv = kk;
            let mut vcv = vv;
            let mut pv = self.pos_buf.ptr();
            let mut nkvv = nkv as i32;
            let mut hdv = hd as i32;
            let mut arr: [*mut c_void; 7] = [
                aptr(&mut kv2), aptr(&mut vv2), aptr(&mut kcv), aptr(&mut vcv), aptr(&mut pv), ai(&mut nkvv), ai(&mut hdv),
            ];
            if !self.cu.launch("kv_store", ((nkv * hd + 255) / 256) as u32, 256, 0, &mut arr) {
                return false;
            }
        }
        {
            let mut qv = self.att_q.ptr();
            let mut kcv = kk;
            let mut vcv = vv;
            let mut ov = self.att_out.ptr();
            let mut spv = self.att_scores.ptr();
            let mut pv = self.pos_buf.ptr();
            let mut nhv = nh as i32;
            let mut nkvv = nkv as i32;
            let mut hdv = hd as i32;
            let mut scalev = 1.0f32 / (hd as f32).sqrt();
            let mut ssv = self.kv_cap.max(64) as i32;
            let mut arr: [*mut c_void; 11] = [
                aptr(&mut qv), aptr(&mut kcv), aptr(&mut vcv), aptr(&mut ov), aptr(&mut spv), aptr(&mut pv),
                ai(&mut nhv), ai(&mut nkvv), ai(&mut hdv), af(&mut scalev), ai(&mut ssv),
            ];
            if !self.cu.launch("attn", nh as u32, 256, 0, &mut arr) {
                return false;
            }
        }
        if self.trace_pos0.get() {
            self.dbg_vec(&format!("l{l}.attn_raw"), self.att_out.ptr(), nh * hd);
        }
        // sigmoid gate multiply
        {
            let mut ov = self.att_out.ptr();
            let mut gv = self.att_gate.ptr();
            let mut nv = (nh * hd) as i32;
            let mut arr: [*mut c_void; 3] = [aptr(&mut ov), aptr(&mut gv), ai(&mut nv)];
            if !self.cu.launch("sigmoid_gate_inplace", ((nh * hd + 255) / 256) as u32, 256, 0, &mut arr) {
                return false;
            }
        }
        if self.trace_pos0.get() {
            self.dbg_vec(&format!("l{l}.attn_gated"), self.att_out.ptr(), nh * hd);
        }
        // output projection — folded width nh*hd (6144-class signs)
        if !self.fwht(self.att_out.ptr(), &self.signs6, self.xt.ptr(), nh * hd) {
            return false;
        }
        if !self.gemv(self.wattnout[l], ne, nh * hd, self.tq, self.xt.ptr(), self.sa.ptr()) {
            return false;
        }
        let mut xv = self.x.ptr();
        let mut yv = self.sa.ptr();
        let mut nv = ne as i32;
        let mut arr: [*mut c_void; 3] = [aptr(&mut xv), aptr(&mut yv), ai(&mut nv)];
        self.cu.launch("vadd_inplace", ((ne + 255) / 256) as u32, 256, 0, &mut arr)
    }

    pub fn head_vocab(&self) -> usize {
        self.head_rows
    }

    /// Download logits after one sync. None on failure.
    pub fn read_logits(&self, n: usize) -> Option<Vec<f32>> {
        if !self.cu.sync_dev() {
            return None;
        }
        let mut out = vec![0f32; n];
        if self.cu.download(&self.logits, &mut out) {
            Some(out)
        } else {
            None
        }
    }

    /// Zero the mutable state slabs (fresh sequence).
    pub fn reset(&self) -> bool {
        let zs = vec![0f32; self.gdn_state.bytes() / 4];
        let ok1 = self.cu.upload(&self.gdn_state, &zs);
        let zc = vec![0f32; self.conv_hist.bytes() / 4];
        let ok2 = self.cu.upload(&self.conv_hist, &zc);
        ok1 && ok2
    }
}

impl Q35Dev {
    /// debug: sync + download a device slice and print sum/ss in the host
    /// trace_vec format. Active when TENSORHIVE_Q35DEV_TRACE is set to a
    /// layer number; caller passes the layer for filtering.
    fn dbg_vec(&self, tag: &str, ptr: *mut c_void, len: usize) {
        let want: i64 = std::env::var("TENSORHIVE_Q35DEV_TRACE").ok().and_then(|v| v.parse().ok()).unwrap_or(-1);
        if want < 0 {
            return;
        }
        // tag format l{L}.name — filter by layer number
        let lnum: i64 = tag.trim_start_matches('l').split('.').next().and_then(|s| s.parse().ok()).unwrap_or(-1);
        if lnum != want {
            return;
        }
        if !self.cu.sync_dev() {
            return;
        }
        let mut host = vec![0f32; len];
        let view = unsafe { DevBuf::view(ptr, len * 4) };
        if !self.cu.download(&view, &mut host) {
            eprintln!("[devtrace] {tag} download failed");
            return;
        }
        let sum: f32 = host.iter().sum();
        let ss: f32 = host.iter().map(|x| x * x).sum();
        eprintln!("[devtrace] {tag} sum {sum:.6} ss {ss:.6} first {:.6} {:.6} {:.6}", host[0], host[1.min(len-1)], host[2.min(len-1)]);
    }
}
