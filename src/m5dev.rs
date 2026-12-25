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



pub struct LayerGlue {
    pub mix_read: Option<DevBuf>,
    pub mix_write: Option<DevBuf>,
    pub mix_retain: Option<DevBuf>,
    pub mix_norm: Option<DevBuf>,
    pub ffn_read: Option<DevBuf>,
    pub ffn_write: Option<DevBuf>,
    pub ffn_retain: Option<DevBuf>,
    pub ffn_norm: Option<DevBuf>,
    pub moe_sc_read: Option<DevBuf>,
    pub moe_sc_norm: Option<DevBuf>,
    pub moe_up_norm: Option<DevBuf>,
}

pub struct AttnDev {
    pub kc: DevBuf,
    pub vc: DevBuf,
    pub idx_cache: DevBuf,
    pub qn_w: DevBuf,
    pub qn_b: DevBuf,
    pub kn_w: DevBuf,
    pub kn_b: DevBuf,
    pub scores: DevBuf,
    pub sel: DevBuf,
    pub cap: usize,
}

pub struct AttnDims {
    pub n_head: usize,
    pub hd: usize,
    pub dsa_heads: usize,
    pub dsa_dim: usize,
    pub dsa_topk: usize,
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
    pub attn: Vec<Option<AttnDev>>,
    pub attn_dims: AttnDims,
    pub pos_buf: DevBuf,
    pub xq: DevBuf,
    pub xk: DevBuf,
    pub xv: DevBuf,
    pub lnbuf: DevBuf,
    pub lnbuf2: DevBuf,
    pub qi_buf: DevBuf,
    pub wi_buf: DevBuf,
    pub attn_out: DevBuf,
    pub idx_scores: DevBuf,
    pub e_dim: usize,
    pub glue: Vec<Option<LayerGlue>>,
    pub r_streams: DevBuf,
    pub x_buf: DevBuf,
    pub u_buf: DevBuf,
    pub mix_buf: DevBuf,
    pub rx_buf: DevBuf,
    pub sx_buf: DevBuf,
    pub latent_buf: DevBuf,
    pub router_buf: DevBuf,
    pub routed_buf: DevBuf,
    pub routed_out: DevBuf,
    pub sh_h: DevBuf,
    pub sh_out: DevBuf,
    pub fu_buf: DevBuf,
    pub logits_buf: DevBuf,
    pub head_read: DevBuf,
    pub head_norm: DevBuf,
    pub wr_k: usize,
    pub max_forget: f32,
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
        let n_head = cfg.n_head;
        let hd = cfg.head_dim;
        let dsa_heads = cfg.dsa_heads;
        let dsa_dim = cfg.dsa_dim;
        let dsa_topk = cfg.dsa_topk;
        let cap: usize = 8192;
        let mut attn = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let is_attn = cfg.blocks[il].mixer == crate::mistral5::Mixer::Attn;
            if !is_attn {
                attn.push(None);
                continue;
            }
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
            let e = cfg.n_embd;
            attn.push(Some(AttnDev {
                kc: cu.alloc_buf(cap * hd.max(1) * 4)?,
                vc: cu.alloc_buf(cap * hd.max(1) * 4)?,
                idx_cache: cu.alloc_buf(cap * dsa_dim.max(1) * 4)?,
                qn_w: wv(&format!("blk.{il}.idx_q_norm.weight"), e)?,
                qn_b: wv(&format!("blk.{il}.idx_q_norm.bias"), e)?,
                kn_w: wv(&format!("blk.{il}.idx_k_norm.weight"), dsa_dim)?,
                kn_b: wv(&format!("blk.{il}.idx_k_norm.bias"), dsa_dim)?,
                scores: cu.alloc_buf(n_head.max(1) * cap * 4)?,
                sel: cu.alloc_buf(cap * 4)?,
                cap,
            }));
        }
        let wr_k = cfg.wide_residual;
        let e = cfg.n_embd;
        let mut glue = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let wv = |name: &str, n: usize| -> Option<DevBuf> {
                let t = match w.t(name) {
                    Ok(t) => t,
                    Err(_) => return None,
                };
                let data = match w.g.tensor_bytes(t) {
                    Ok(d) => d,
                    Err(_) => return None,
                };
                let mut host = vec![0f32; n];
                if crate::quant::dequant(t.dtype, data, &mut host).is_err() {
                    return None;
                }
                let buf = cu.alloc_buf(n * 4)?;
                if !cu.upload(&buf, &host) {
                    return None;
                }
                Some(buf)
            };
            let is_moe = cfg.blocks[il].ffn == crate::mistral5::FfnKind::Moe;
            let has_mixer = cfg.blocks[il].mixer != crate::mistral5::Mixer::None;
            let has_ffn = cfg.blocks[il].ffn != crate::mistral5::FfnKind::None;
            let g = LayerGlue {
                mix_read: if has_mixer { Some(wv(&format!("blk.{il}.attn_read.weight"), wr_k)?) } else { None },
                mix_write: if has_mixer { Some(wv(&format!("blk.{il}.attn_write.weight"), wr_k)?) } else { None },
                mix_retain: if has_mixer { Some(wv(&format!("blk.{il}.attn_retain.weight"), wr_k)?) } else { None },
                mix_norm: if has_mixer { Some(wv(&format!("blk.{il}.attn_norm.weight"), e)?) } else { None },
                ffn_read: if has_ffn { Some(wv(&format!("blk.{il}.ffn_read.weight"), wr_k)?) } else { None },
                ffn_write: if has_ffn { Some(wv(&format!("blk.{il}.ffn_write.weight"), wr_k)?) } else { None },
                ffn_retain: if has_ffn { Some(wv(&format!("blk.{il}.ffn_retain.weight"), wr_k)?) } else { None },
                ffn_norm: if has_ffn { Some(wv(&format!("blk.{il}.ffn_norm.weight"), e)?) } else { None },
                moe_sc_read: if is_moe { Some(wv(&format!("blk.{il}.moe_sc_read.weight"), wr_k)?) } else { None },
                moe_sc_norm: if is_moe { Some(wv(&format!("blk.{il}.moe_sc_norm.weight"), e)?) } else { None },
                moe_up_norm: if is_moe { Some(wv(&format!("blk.{il}.moe_up_norm.weight"), cfg.expert_latent)?) } else { None },
            };
            glue.push(Some(g));
        }
        let vocab = w.t("output.weight").ok().map(|t| t.dims[1..].iter().product::<u64>() as usize).unwrap_or(1).max(1);
        let dev = Self {
            glue,
            r_streams: cu.alloc_buf(wr_k.max(1) * e * 4)?,
            x_buf: cu.alloc_buf(e * 4)?,
            u_buf: cu.alloc_buf(e * 4)?,
            mix_buf: cu.alloc_buf(e * 4)?,
            rx_buf: cu.alloc_buf(e * 4)?,
            sx_buf: cu.alloc_buf(e * 4)?,
            latent_buf: cu.alloc_buf(cfg.expert_latent.max(1) * 4)?,
            router_buf: cu.alloc_buf(cfg.n_expert.max(1) * 4)?,
            routed_buf: cu.alloc_buf(cfg.expert_latent.max(1) * 4)?,
            routed_out: cu.alloc_buf(e * 4)?,
            sh_h: cu.alloc_buf((cfg.expert_ff.max(1)).max(cfg.n_embd * 8) * 4)?,
            sh_out: cu.alloc_buf(e * 4)?,
            fu_buf: cu.alloc_buf(e * 4)?,
            logits_buf: cu.alloc_buf(vocab * 4)?,
            head_read: {
                let t = w.t("output_wide_read.weight").ok()?;
                let data = w.g.tensor_bytes(t).ok()?;
                let mut host = vec![0f32; wr_k];
                crate::quant::dequant(t.dtype, data, &mut host).ok()?;
                let buf = cu.alloc_buf(wr_k.max(1) * 4)?;
                if !cu.upload(&buf, &host) { return None; }
                buf
            },
            head_norm: {
                let t = w.t("output_norm.weight").ok()?;
                let data = w.g.tensor_bytes(t).ok()?;
                let mut host = vec![0f32; e];
                crate::quant::dequant(t.dtype, data, &mut host).ok()?;
                let buf = cu.alloc_buf(e * 4)?;
                if !cu.upload(&buf, &host) { return None; }
                buf
            },
            wr_k,
            max_forget: cfg.wr_max_forget,
            attn,
            attn_dims: AttnDims {
                n_head,
                hd,
                dsa_heads,
                dsa_dim,
                dsa_topk,
            },
            pos_buf: cu.alloc_buf(4)?,
            xq: cu.alloc_buf(n_head.max(1) * hd.max(1) * 4)?,
            xk: cu.alloc_buf(hd.max(1) * 4)?,
            xv: cu.alloc_buf(hd.max(1) * 4)?,
            lnbuf: cu.alloc_buf(cfg.n_embd * 4)?,
            lnbuf2: cu.alloc_buf((dsa_heads * dsa_dim).max(1) * 4)?,
            qi_buf: cu.alloc_buf((dsa_heads * dsa_dim).max(1) * 4)?,
            wi_buf: cu.alloc_buf(dsa_heads.max(1) * 4)?,
            attn_out: cu.alloc_buf(n_head.max(1) * hd.max(1) * 4)?,
            idx_scores: cu.alloc_buf(cap * 4)?,
            e_dim: cfg.n_embd,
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

    /// Device-resident attention sublayer for one token, with DSA indexer.
    /// Only when n_keys exceeds dsa_topk does this sync to download indexer
    /// scores and re-upload the selection; otherwise it is fully device-side.
    pub fn attn_layer(&self, w: &M5Weights, il: usize, x_dev: *mut c_void, out_e: *mut c_void, pos: usize) -> bool {
        let cu = &self.cu;
        let a = match self.attn.get(il).and_then(|v| v.as_ref()) {
            Some(a) => a,
            None => {
                if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@1 no-attndev", il); }
                return false;
            }
        };
        let d = &self.attn_dims;
        let n_kv = 1usize;
        if pos >= a.cap {
            return false;
        }
        let pos_host = (pos as i32).to_ne_bytes();
        if !cu.upload_bytes_raw(self.pos_buf.ptr(), &pos_host) {
            { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 2); }
            return false;
            }
        }
        let gemv_in = |name: &str, xin: *mut c_void, y: *mut c_void, expect_rows: usize| -> bool {
            let (wp, rows, cols, dtype) = match self.dev_weight(w, name) {
                Some(v) => v,
            None => return false,
            };
            if rows != expect_rows {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 4); }
                return false;
                }
            }
            cu.gemv_dev_raw_float_ptr(wp, rows, cols, dtype, xin, y)
        };
        if !gemv_in(&format!("blk.{il}.attn_q.weight"), x_dev, self.xq.ptr(), d.n_head * d.hd) {
            { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 5); }
            return false;
            }
        }
        if !gemv_in(&format!("blk.{il}.attn_k.weight"), x_dev, self.xk.ptr(), n_kv * d.hd) {
            { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 6); }
            return false;
            }
        }
        if !gemv_in(&format!("blk.{il}.attn_v.weight"), x_dev, self.xv.ptr(), n_kv * d.hd) {
            { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 7); }
            return false;
            }
        }
        if !cu.kv_store_dev(&self.xk, &self.xv, &a.kc, &a.vc, &self.pos_buf, n_kv, d.hd) {
            { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 8); }
            return false;
            }
        }
        let n_keys = pos + 1;
        let use_dsa = d.dsa_heads > 0 && d.dsa_dim > 0;
        let scale = 1.0 / (d.hd as f32).sqrt();
        if use_dsa && n_keys > d.dsa_topk {
            // indexer path — selection active
            let e_dim = d.n_head * d.hd; // not used; layernorm width is the model dim — recovered from qn_w upload length
            let _ = e_dim;
            if !cu.launch_m5_layernorm(self.lnbuf.ptr(), x_dev, a.qn_w.ptr(), a.qn_b.ptr(), self.e_dim, 1e-6) {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 9); }
                return false;
                }
            }
            if !gemv_in(&format!("blk.{il}.idx_wq_b.weight"), self.lnbuf.ptr(), self.qi_buf.ptr(), d.dsa_heads * d.dsa_dim) {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 10); }
                return false;
                }
            }
            if !gemv_in(&format!("blk.{il}.idx_wk.weight"), x_dev, self.lnbuf2.ptr(), d.dsa_dim) {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 11); }
                return false;
                }
            }
            // LN of ki in place is unsafe — lnbuf2 holds raw ki, normalize into a second scratch
            if !cu.launch_m5_layernorm(self.attn_out.ptr(), self.lnbuf2.ptr(), a.kn_w.ptr(), a.kn_b.ptr(), d.dsa_dim, 1e-6) {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 12); }
                return false;
                }
            }
            if !gemv_in(&format!("blk.{il}.idx_weights.weight"), x_dev, self.wi_buf.ptr(), d.dsa_heads) {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 13); }
                return false;
                }
            }
            // append normalized ki (currently in attn_out scratch) to idx cache
            if !cu.launch_m5_idx_append(self.attn_out.ptr(), a.idx_cache.ptr(), self.pos_buf.ptr(), d.dsa_dim) {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 14); }
                return false;
                }
            }
            // score positions 0..=pos
            if !cu.launch_m5_idx_score(
                self.qi_buf.ptr(),
                self.wi_buf.ptr(),
                a.idx_cache.ptr(),
                self.idx_scores.ptr(),
                self.pos_buf.ptr(),
                d.dsa_heads,
                d.dsa_dim,
                pos,
                1.0 / ((d.dsa_dim * d.dsa_heads) as f32).sqrt(),
            ) {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 15); }
                return false;
                }
            }
            cu.sync_dev();
            let mut sc = vec![0f32; n_keys];
            if !cu.download(&self.idx_scores, &mut sc) {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 16); }
                return false;
                }
            }
            // host top-k with exact host tie-break semantics
            let mut scored: Vec<(f32, usize)> = sc.iter().cloned().zip(0..n_keys).collect();
            scored.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap().then(x.1.cmp(&y.1)));
            let mut sel: Vec<i32> = scored[..d.dsa_topk].iter().map(|t| t.1 as i32).collect();
            sel.sort_unstable();
            let sel_bytes: Vec<u8> = sel.iter().flat_map(|v| v.to_ne_bytes()).collect();
            if !cu.upload_bytes_raw(a.sel.ptr(), &sel_bytes) {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 17); }
                return false;
                }
            }
            if !cu.launch_m5_attn_idx(
                self.xq.ptr(),
                a.kc.ptr(),
                a.vc.ptr(),
                self.attn_out.ptr(),
                a.scores.ptr(),
                a.sel.ptr(),
                sel.len(),
                d.n_head,
                n_kv,
                d.hd,
                scale,
            ) {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 18); }
                return false;
                }
            }
        } else {
            // dense causal attention over all positions
            if use_dsa {
                // still must maintain the idx_k cache for future steps
                if !cu.launch_m5_layernorm(self.lnbuf.ptr(), x_dev, a.qn_w.ptr(), a.qn_b.ptr(), self.e_dim, 1e-6) {
                    { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 19); }
                    return false;
                    }
                }
                if !gemv_in(&format!("blk.{il}.idx_wk.weight"), x_dev, self.lnbuf2.ptr(), d.dsa_dim) {
                    { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 20); }
                    return false;
                    }
                }
                if !cu.launch_m5_layernorm(self.qi_buf.ptr(), self.lnbuf2.ptr(), a.kn_w.ptr(), a.kn_b.ptr(), d.dsa_dim, 1e-6) {
                    { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 21); }
                    return false;
                    }
                }
                if !cu.launch_m5_idx_append(self.qi_buf.ptr(), a.idx_cache.ptr(), self.pos_buf.ptr(), d.dsa_dim) {
                    { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 22); }
                    return false;
                    }
                }
            }
            if !cu.attn_dev(&self.xq, &a.kc, &a.vc, &self.attn_out, &a.scores, &self.pos_buf, d.n_head, n_kv, d.hd, scale, a.cap) {
                { if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[m5dev] attn il{} fail@{}", il, 23); }
                return false;
                }
            }
        }
        // output projection: rows = E, cols = n_head*hd
        let (wp, rows, cols, dtype) = match self.dev_weight(w, &format!("blk.{il}.attn_output.weight")) {
            Some(v) => v,
            None => return false,
        };
        if cols != d.n_head * d.hd {
            return false;
        }
        let _ = rows;
        cu.gemv_dev_raw_float_ptr(wp, rows, cols, dtype, self.attn_out.ptr(), out_e)
    }

    /// gemv against a named projection weight with explicit input/output.
    pub fn gemv_w(&self, w: &M5Weights, name: &str, xin: *mut c_void, yout: *mut c_void) -> bool {
        let (wp, rows, cols, dtype) = match self.dev_weight(w, name) {
            Some(v) => v,
            None => return false,
        };
        let _ = cols;
        self.cu.gemv_dev_raw_float_ptr(wp, rows, cols, dtype, xin, yout)
    }

    /// wr mix + rmsnorm: out = rmsnorm(sum_k sigmoid(l_k) r_k, norm_w)
    pub fn wr_mix_norm(&self, read_l: &DevBuf, norm_w: &DevBuf, out: &DevBuf) -> bool {
        if !self.cu.launch_m5_wr_read(self.mix_buf.ptr(), self.r_streams.ptr(), read_l.ptr(), self.e_dim, self.wr_k) {
            return false;
        }
        self.cu.rmsnorm_dev(&self.mix_buf, norm_w, out, self.e_dim, self.eps)
    }

    /// wr write: r_k = gamma_k r_k + w_k u
    pub fn wr_write(&self, u: *mut c_void, write_l: &DevBuf, retain_l: &DevBuf) -> bool {
        self.cu.launch_m5_wr_write(self.r_streams.ptr(), u, write_l.ptr(), retain_l.ptr(), self.e_dim, self.wr_k, self.max_forget)
    }

    /// Upload all projection weights up-front so the expert placement slab
    /// allocates after the dense working set — deterministic memory layout,
    /// no late cudaMalloc failures mid-step.
    pub fn prewarm_weights(&self, w: &M5Weights, n_layer: usize) -> usize {
        let mut n = 0usize;
        let names: [&str; 13] = [
            "gdp_q", "gdp_k", "gdp_v", "gdp_decay", "gdp_beta", "gdp_gate", "gdp_out",
            "attn_q", "attn_k", "attn_v", "attn_output", "idx_wq_b", "idx_wk",
        ];
        for il in 0..n_layer {
            for base in names.iter() {
                let name = format!("blk.{il}.{base}.weight");
                if self.dev_weight(w, &name).is_some() {
                    n += 1;
                }
            }
            for extra in ["idx_weights", "ffn_gate_inp", "moe_down_proj", "moe_up_proj", "ffn_up", "ffn_down", "ffn_up_shexp", "ffn_down_shexp"].iter() {
                let name = format!("blk.{il}.{extra}.weight");
                let _ = self.dev_weight(w, &name);
            }
        }
        let _ = self.dev_weight(w, "output.weight");
        n
    }
}
