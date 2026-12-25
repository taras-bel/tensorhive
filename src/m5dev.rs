//! mistral5 device-resident decode forward — incremental implementation.
//!
//! Scope v1: GDP blocks fully device-resident (projections, conv, l2norm,
//! delta-rule recurrence, gated group rmsnorm, out projection). The device
//! path interoperates with the host-orchestrated layers through activation
//! up/downloads at layer boundaries and falls back when anything is missing.

use crate::cuda::{Cuda, DevBuf};
use crate::mistral5::{M5Config, M5Weights};
use std::ffi::c_void;
use std::sync::Arc;

pub struct GdpDev {
    pub q_hist: DevBuf,
    pub k_hist: DevBuf,
    pub v_hist: DevBuf,
    pub s: DevBuf,
    // tiny per-layer f32 weights resident on device
    pub qcw: DevBuf,
    pub kcw: DevBuf,
    pub vcw: DevBuf,
    pub a_log: DevBuf,
    pub dt_bias: DevBuf,
    pub o_norm: DevBuf,
}

pub struct M5Dev {
    pub cu: Arc<Cuda>,
    pub qk_heads: usize,
    pub qk_d: usize,
    pub v_heads: usize,
    pub v_d: usize,
    pub nh: usize,
    pub ck: usize,
    pub eps: f32,
    pub decay_lb: f32,
    pub group_rep: usize,
    pub q_dim: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub vp_dim: usize,
    pub gdp: Vec<Option<GdpDev>>,
    pub qbuf: DevBuf,
    pub kbuf: DevBuf,
    pub vbuf: DevBuf,
    pub decbuf: DevBuf,
    pub betabuf: DevBuf,
    pub gatebuf: DevBuf,
    pub out_buf: DevBuf,
    pub norm_buf: DevBuf,
    // device weight-pointer cache for projections (raw bytes uploaded once)
    pub wcache: std::sync::Mutex<std::collections::HashMap<String, *mut c_void>>,
}

impl M5Dev {
    pub fn new(cu: Arc<Cuda>, cfg: &M5Config, w: &M5Weights) -> Option<Self> {
        let qk_heads = cfg.qk_heads;
        let qk_d = cfg.qk_dim;
        let v_heads = cfg.v_heads;
        let v_d = cfg.v_dim;
        let nh = cfg.n_householder;
        let ck = cfg.conv_kernel;
        let q_dim = qk_heads * qk_d;
        let k_dim = qk_heads * nh * qk_d;
        let v_dim = v_heads * v_d;
        let vp_dim = v_heads * nh * v_d;
        let mut gdp = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let is_gdp = cfg.blocks[il].mixer == crate::mistral5::Mixer::Gdp;
            if !is_gdp {
                gdp.push(None);
                continue;
            }
            // small f32 weights — dequantized host-side then uploaded once
            let wv = |name: &str, n: usize| -> Option<DevBuf> {
                let t = w.t(name).ok()?;
                let data = w.g.tensor_bytes(t).ok()?;
                let mut host = vec![0f32; n];
                crate::quant::dequant(t.dtype, data, &mut host).ok()?;
                let buf = cu.alloc_buf(n * 4)?;
                if !cu.upload(&buf, &host) {
                    return None;
                }
                Some(buf)
            };
            gdp.push(Some(GdpDev {
                q_hist: cu.alloc_buf((ck - 1) * q_dim * 4)?,
                k_hist: cu.alloc_buf((ck - 1) * k_dim * 4)?,
                v_hist: cu.alloc_buf((ck - 1) * vp_dim * 4)?,
                s: cu.alloc_buf(v_heads * qk_d * v_d * 4)?,
                qcw: wv(&format!("blk.{il}.gdp_q_conv.weight"), ck * q_dim)?,
                kcw: wv(&format!("blk.{il}.gdp_k_conv.weight"), ck * k_dim)?,
                vcw: wv(&format!("blk.{il}.gdp_v_conv.weight"), ck * vp_dim)?,
                a_log: wv(&format!("blk.{il}.gdp_a_log.weight"), v_heads)?,
                dt_bias: wv(&format!("blk.{il}.gdp_dt_bias.weight"), v_heads)?,
                o_norm: wv(&format!("blk.{il}.gdp_o_norm.weight"), v_dim)?,
            }));
        }
        let dev = Self {
            qbuf: cu.alloc_buf(q_dim.max(1) * 4)?,
            kbuf: cu.alloc_buf(k_dim.max(1) * 4)?,
            vbuf: cu.alloc_buf(vp_dim.max(1) * 4)?,
            decbuf: cu.alloc_buf(v_heads.max(1) * 4)?,
            betabuf: cu.alloc_buf((v_heads * nh).max(1) * 4)?,
            gatebuf: cu.alloc_buf(v_dim.max(1) * 4)?,
            out_buf: cu.alloc_buf(v_dim.max(1) * 4)?,
            norm_buf: cu.alloc_buf(v_dim.max(1) * 4)?,
            cu,
            qk_heads,
            qk_d,
            v_heads,
            v_d,
            nh,
            ck,
            eps: cfg.eps,
            decay_lb: cfg.decay_lower_bound,
            group_rep: if qk_heads > 0 { v_heads / qk_heads.max(1) } else { 1 },
            q_dim,
            k_dim,
            v_dim,
            vp_dim,
            gdp,
            wcache: std::sync::Mutex::new(std::collections::HashMap::new()),
        };
        dev.reset_state();
        Some(dev)
    }

    /// Zero conv histories and recurrence states (states are zero-init at
    /// load and evolve during generation).
    pub fn reset_state(&self) {
        for g in self.gdp.iter().flatten() {
            let zeroq = vec![0f32; (self.ck - 1) * self.q_dim];
            let zerok = vec![0f32; (self.ck - 1) * self.k_dim];
            let zerov = vec![0f32; (self.ck - 1) * self.vp_dim];
            let zeros = vec![0f32; self.v_heads * self.qk_d * self.v_d];
            self.cu.upload(&g.q_hist, &zeroq);
            self.cu.upload(&g.k_hist, &zerok);
            self.cu.upload(&g.v_hist, &zerov);
            self.cu.upload(&g.s, &zeros);
        }
    }

    /// Resolve a projection weight to a device pointer, uploading once.
    fn dev_weight(&self, w: &M5Weights, name: &str) -> Option<(*mut c_void, usize, usize, u32)> {
        let t = w.t(name).ok()?;
        let cols = t.dims[0] as usize;
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        if let Ok(cache) = self.wcache.lock() {
            if let Some(&p) = cache.get(name) {
                return Some((p, rows, cols, t.dtype));
            }
        }
        let bytes = w.g.tensor_bytes(t).ok()?;
        let ptr = self.cu.upload_raw(bytes)?;
        if let Ok(mut cache) = self.wcache.lock() {
            cache.insert(name.to_string(), ptr);
        }
        Some((ptr, rows, cols, t.dtype))
    }

    /// Device-resident GDP sublayer for one token.
    /// x_dev: input activation on device (E floats). out_e: output buffer (E).
    pub fn gdp_layer(&self, w: &M5Weights, il: usize, x_dev: *mut c_void, out_e: *mut c_void) -> bool {
        let cu = &self.cu;
        let g = match self.gdp.get(il).and_then(|v| v.as_ref()) {
            Some(g) => g,
            None => return false,
        };
        // 1. projections — six independent gemvs enqueued back to back
        let gemv = |name: &str, y: *mut c_void, expect_rows: usize| -> bool {
            let (wp, rows, cols, dtype) = match self.dev_weight(w, name) {
                Some(v) => v,
                None => return false,
            };
            if rows != expect_rows {
                return false;
            }
            cu.gemv_dev_raw_float_ptr(wp, rows, cols, dtype, x_dev, y)
        };
        if !gemv(&format!("blk.{il}.gdp_q.weight"), self.qbuf.ptr(), self.q_dim) {
            return false;
        }
        if !gemv(&format!("blk.{il}.gdp_k.weight"), self.kbuf.ptr(), self.k_dim) {
            return false;
        }
        if !gemv(&format!("blk.{il}.gdp_v.weight"), self.vbuf.ptr(), self.vp_dim) {
            return false;
        }
        if !gemv(&format!("blk.{il}.gdp_decay.weight"), self.decbuf.ptr(), self.v_heads) {
            return false;
        }
        if !gemv(&format!("blk.{il}.gdp_beta.weight"), self.betabuf.ptr(), self.v_heads * self.nh) {
            return false;
        }
        if !gemv(&format!("blk.{il}.gdp_gate.weight"), self.gatebuf.ptr(), self.v_dim) {
            return false;
        }
        // 2. causal conv + silu, in place on the projection buffers
        if !cu.launch_m5_conv(self.qbuf.ptr(), g.q_hist.ptr(), self.qbuf.ptr(), g.qcw.ptr(), self.q_dim, self.ck) {
            return false;
        }
        if !cu.launch_m5_conv(self.kbuf.ptr(), g.k_hist.ptr(), self.kbuf.ptr(), g.kcw.ptr(), self.k_dim, self.ck) {
            return false;
        }
        if !cu.launch_m5_conv(self.vbuf.ptr(), g.v_hist.ptr(), self.vbuf.ptr(), g.vcw.ptr(), self.vp_dim, self.ck) {
            return false;
        }
        // 3. l2 norms — q per qk-head with 1/sqrt(qk_d) scale, k per (head, householder) row
        let q_scale = 1.0 / (self.qk_d as f32).sqrt();
        if !cu.launch_m5_l2norm(self.qbuf.ptr(), self.qk_heads, self.qk_d, q_scale, true) {
            return false;
        }
        if !cu.launch_m5_l2norm(self.kbuf.ptr(), self.qk_heads * self.nh, self.qk_d, 1.0, false) {
            return false;
        }
        // 4. delta-rule recurrence — one block per v-head, updates state in place
        if !cu.launch_m5_gdp_recurrence(
            g.s.ptr(),
            self.qbuf.ptr(),
            self.kbuf.ptr(),
            self.vbuf.ptr(),
            self.betabuf.ptr(),
            self.decbuf.ptr(),
            g.a_log.ptr(),
            g.dt_bias.ptr(),
            self.out_buf.ptr(),
            self.qk_d,
            self.v_d,
            self.nh,
            self.group_rep,
            self.decay_lb,
            self.v_heads,
        ) {
            return false;
        }
        // 5. gated group rmsnorm — groups of v_dim/qk_heads
        let grp = self.v_dim / self.qk_heads.max(1);
        if !cu.launch_m5_gated_rmsnorm(
            self.norm_buf.ptr(),
            self.out_buf.ptr(),
            self.gatebuf.ptr(),
            g.o_norm.ptr(),
            grp,
            self.qk_heads,
            self.eps,
        ) {
            return false;
        }
        // 6. out projection — input v_dim, output E
        let (wp, rows, cols, dtype) = match self.dev_weight(w, &format!("blk.{il}.gdp_out.weight")) {
            Some(v) => v,
            None => return false,
        };
        if cols != self.v_dim {
            return false;
        }
        let _ = rows;
        cu.gemv_dev_raw_float_ptr(wp, rows, cols, dtype, self.norm_buf.ptr(), out_e)
    }
}
