//! gemma4 dense engine: alternating sliding-window/full attention layers with
//! per-head Q/K norms, unweighted V RMS norm, proportional full-attention RoPE,
//! sandwich post-norms and final logit softcapping. MoE/PLE/shared-KV variants
//! are rejected explicitly rather than guessed.

use anyhow::{bail, Result};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

use crate::gguf::{Gguf, MetaValue, TensorInfo};
use crate::quant;

#[derive(Debug, Clone)]
pub struct G4Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub kv_heads: Vec<usize>,
    pub swa: Vec<bool>,
    pub hd_full: usize,
    pub hd_swa: usize,
    pub eps: f32,
    pub rope_base_full: f32,
    pub rope_base_swa: f32,
    pub rope_dim_full: usize,
    pub rope_dim_swa: usize,
    pub sliding_window: usize,
    pub softcap: f32,
}

impl G4Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.get_str("general.architecture").unwrap_or("");
        if arch != "gemma4" {
            bail!("not a gemma4 gguf (arch {arch})");
        }
        let get = |k: &str| g.get_u64(&format!("gemma4.{k}"));
        let n_layer = get("block_count").unwrap_or(0) as usize;
        if n_layer == 0 {
            bail!("gemma4: invalid block_count");
        }
        if get("expert_count").unwrap_or(0) > 0 {
            bail!("gemma4 MoE is not implemented in this dense engine");
        }
        if get("shared_kv_layers").unwrap_or(0) != 0 {
            bail!("gemma4 shared-KV variants are not implemented");
        }
        if get("embedding_length_per_layer_input").unwrap_or(0) != 0 {
            bail!("gemma4 per-layer embedding variants are not implemented");
        }
        let mut kv_heads = vec![0usize; n_layer];
        if let Some(arr) = g.get_array("gemma4.attention.head_count_kv") {
            for (i, v) in arr.iter().take(n_layer).enumerate() {
                kv_heads[i] = v.as_u64().unwrap_or(0) as usize;
            }
        }
        let scalar_kv = get("attention.head_count_kv").unwrap_or(0) as usize;
        for v in kv_heads.iter_mut() {
            if *v == 0 {
                *v = scalar_kv;
            }
        }
        let mut swa = vec![false; n_layer];
        if let Some(arr) = g.get_array("gemma4.attention.sliding_window_pattern") {
            for (i, v) in arr.iter().take(n_layer).enumerate() {
                swa[i] = match v {
                    MetaValue::Bool(b) => *b,
                    _ => v.as_u64().unwrap_or(0) != 0,
                };
            }
        } else {
            swa.fill(true);
        }
        let n_head = get("attention.head_count").unwrap_or(0) as usize;
        let hd_full = get("attention.key_length").unwrap_or(0) as usize;
        let hd_swa = get("attention.key_length_swa").unwrap_or(hd_full as u64) as usize;
        if n_head == 0 || hd_full == 0 || hd_swa == 0 || kv_heads.iter().any(|&v| v == 0 || n_head % v != 0) {
            bail!("gemma4: invalid attention geometry");
        }
        Ok(Self {
            n_layer,
            n_embd: get("embedding_length").unwrap_or(0) as usize,
            n_ff: get("feed_forward_length").unwrap_or(0) as usize,
            n_head,
            kv_heads,
            swa,
            hd_full,
            hd_swa,
            eps: g.get_f32("gemma4.attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            rope_base_full: g.get_f32("gemma4.rope.freq_base").unwrap_or(1_000_000.0),
            rope_base_swa: g.get_f32("gemma4.rope.freq_base_swa").unwrap_or(10_000.0),
            rope_dim_full: get("rope.dimension_count").unwrap_or(hd_full as u64) as usize,
            rope_dim_swa: get("rope.dimension_count_swa").unwrap_or(hd_swa as u64) as usize,
            sliding_window: get("attention.sliding_window").unwrap_or(0) as usize,
            softcap: g.get_f32("gemma4.final_logit_softcapping").unwrap_or(0.0),
        })
    }

    pub fn hd(&self, l: usize) -> usize {
        if self.swa[l] { self.hd_swa } else { self.hd_full }
    }
}

pub struct G4Weights {
    pub g: Gguf,
    pub cuda: Option<Arc<crate::cuda::Cuda>>,
    /// Dequantized-once small vectors (the *norm.weight family). Before this
    /// cache every token of every layer re-dequantized the same norm bytes
    /// with a fresh heap allocation — hundreds of allocs per token.
    norm_cache: std::collections::HashMap<String, Arc<Vec<f32>>>,
}

impl G4Weights {
    pub fn t(&self, name: &str) -> Result<&TensorInfo> {
        self.g.tensors.iter().find(|t| t.name == name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))
    }

    pub fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let t = self.t(name)?;
        let cols = t.dims[0] as usize;
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        if x.len() != cols {
            bail!("{name}: input {} expected {cols}", x.len());
        }
        let rb = quant::nbytes(t.dtype, cols)?;
        let data = self.g.tensor_bytes(t)?;
        let dtype = t.dtype;
        let bs = quant::block_size(dtype).unwrap_or(1).max(1);
        let int_act = if quant::has_int_path(dtype) && x.len() % 32 == 0 {
            Some(quant::quantize_act(x))
        } else {
            None
        };
        (0..rows)
            .into_par_iter()
            .map_init(
                || vec![0f32; bs],
                |buf, r| {
                    let row = &data[r * rb..(r + 1) * rb];
                    match &int_act {
                        Some(act) => quant::dot_q8(dtype, row, act),
                        None => quant::dot_buf(dtype, row, x, buf),
                    }
                },
            )
            .collect::<Result<Vec<f32>>>()
            .map_err(|e| anyhow::anyhow!("{name}: {e}"))
    }

    pub fn matvec_many(&self, names: &[String], x: &[f32]) -> Option<Vec<Vec<f32>>> {
        let cu = self.cuda.as_ref()?;
        let mut reqs: Vec<(&str, usize, usize, u32, &[u8])> = Vec::with_capacity(names.len());
        for n in names {
            let t = self.t(n).ok()?;
            let cols = t.dims[0] as usize;
            let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
            let bytes = self.g.tensor_bytes(t).ok()?;
            reqs.push((n.as_str(), rows, cols, t.dtype, bytes));
        }
        cu.matvec_batch(&reqs, x)
    }

    pub fn matvec_auto(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let owned = name.to_string();
        if let Some(mut outs) = self.matvec_many(std::slice::from_ref(&owned), x) {
            if outs.len() == 1 {
                return Ok(outs.remove(0));
            }
        }
        self.matvec(name, x)
    }

    pub fn embedding_row(&self, tok: u32, n_embd: usize) -> Result<Vec<f32>> {
        let t = self.t("token_embd.weight")?;
        if t.dims.len() < 2 || t.dims[0] as usize != n_embd {
            bail!("token_embd shape {:?}", t.dims);
        }
        let vocab = t.dims[1] as usize;
        if tok as usize >= vocab {
            bail!("token id {tok} outside vocab {vocab}");
        }
        let data = self.g.tensor_bytes(t)?;
        let rb = quant::nbytes(t.dtype, n_embd)?;
        let row = &data[tok as usize * rb..(tok as usize + 1) * rb];
        let mut out = vec![0f32; n_embd];
        quant::dequant(t.dtype, row, &mut out)?;
        Ok(out)
    }

    pub fn vec_f32(&self, name: &str) -> Result<Arc<Vec<f32>>> {
        if let Some(v) = self.norm_cache.get(name) {
            return Ok(v.clone());
        }
        let t = self.t(name)?;
        let n: usize = t.dims.iter().product::<u64>() as usize;
        let data = self.g.tensor_bytes(t)?;
        let mut out = vec![0f32; n];
        quant::dequant(t.dtype, data, &mut out)?;
        Ok(Arc::new(out))
    }
}

pub struct G4Exp {
    pub cfg: G4Config,
    pub w: G4Weights,
    rope_full: Vec<f32>,
    layer_scale: Vec<f32>,
}

pub struct G4State {
    pub pos: usize,
    kc: Vec<Vec<f32>>,
    vc: Vec<Vec<f32>>,
}

impl G4State {
    pub fn new(cfg: &G4Config) -> Self {
        Self {
            pos: 0,
            kc: vec![Vec::new(); cfg.n_layer],
            vc: vec![Vec::new(); cfg.n_layer],
        }
    }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let scale = 1.0 / ((crate::simd::sum_sq(x) / x.len() as f32) + eps).sqrt();
    x.iter().enumerate().map(|(i, v)| v * scale * w[i]).collect()
}

fn rmsnorm_in(x: &mut [f32], w: &[f32], eps: f32) {
    let scale = 1.0 / ((crate::simd::sum_sq(x) / x.len() as f32) + eps).sqrt();
    for (v, w) in x.iter_mut().zip(w) {
        *v *= scale * w;
    }
}

fn rmsnorm_unweighted_in(x: &mut [f32], eps: f32) {
    let scale = 1.0 / ((crate::simd::sum_sq(x) / x.len() as f32) + eps).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

fn softmax(x: &mut [f32]) {
    let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.7978845608028654 * x * (1.0 + 0.044715 * x * x)).tanh())
}

fn rope_heads(v: &mut [f32], heads: usize, hd: usize, pos: usize, base: f32, nrot: usize, factors: Option<&[f32]>) {
    let pairs = nrot.min(hd) / 2;
    for h in 0..heads {
        let off = h * hd;
        for j in 0..pairs {
            let mut freq = base.powf(-2.0 * j as f32 / nrot as f32);
            if let Some(f) = factors.and_then(|f| f.get(j)) {
                freq /= *f;
            }
            let angle = pos as f32 * freq;
            let (s, c) = angle.sin_cos();
            let i0 = off + j;
            let i1 = off + j + hd / 2;
            let x0 = v[i0];
            let x1 = v[i1];
            v[i0] = x0 * c - x1 * s;
            v[i1] = x0 * s + x1 * c;
        }
    }
}

impl G4Exp {
    pub fn load(path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        let cfg = G4Config::from_gguf(&g)?;
        let cuda = if std::env::var_os("TENSORHIVE_G4_NOGPU").is_some() {
            None
        } else {
            crate::cuda::Cuda::load_gated("gemma4")
                .map_err(|e| anyhow::anyhow!(e))?
                .map(Arc::new)
        };
        // Eagerly dequantize the small per-layer norm vectors once: the hot
        // path used to re-dequant them with a fresh heap allocation on every
        // token of every layer. Size-guarded so an unexpectedly large tensor
        // named *_norm.weight never inflates memory.
        let mut norm_cache = std::collections::HashMap::new();
        for t in &g.tensors {
            if !t.name.ends_with("_norm.weight") {
                continue;
            }
            let n: usize = t.dims.iter().product::<u64>() as usize;
            if n == 0 || n > 65536 {
                continue;
            }
            if let Ok(data) = g.tensor_bytes(t) {
                let mut out = vec![0f32; n];
                if quant::dequant(t.dtype, data, &mut out).is_ok() {
                    norm_cache.insert(t.name.clone(), Arc::new(out));
                }
            }
        }
        let w = G4Weights { g, cuda, norm_cache };
        let rope_full = w.vec_f32("rope_freqs.weight").map(|v| (*v).clone()).unwrap_or_default();
        let mut layer_scale = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let v = w.vec_f32(&format!("blk.{l}.layer_output_scale.weight"))?;
            layer_scale.push(v.first().copied().unwrap_or(1.0));
        }
        Ok(Self { cfg, w, rope_full, layer_scale })
    }

    fn attention(&self, st: &mut G4State, l: usize, x: &[f32]) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let hd = cfg.hd(l);
        let nkv = cfg.kv_heads[l];
        let nh = cfg.n_head;
        let xn = rmsnorm(x, &self.w.vec_f32(&format!("blk.{l}.attn_norm.weight"))?, cfg.eps);
        let qname = format!("blk.{l}.attn_q.weight");
        let kname = format!("blk.{l}.attn_k.weight");
        let vname = format!("blk.{l}.attn_v.weight");
        let has_v = self.w.t(&vname).is_ok();
        let mut names = vec![qname.clone(), kname.clone()];
        if has_v {
            names.push(vname.clone());
        }
        let mut outs = match self.w.matvec_many(&names, &xn) {
            Some(o) => o,
            None => names.iter().map(|n| self.w.matvec(n, &xn)).collect::<Result<Vec<_>>>()?,
        };
        let mut q = outs.remove(0);
        let mut k = outs.remove(0);
        let mut v = if has_v { outs.remove(0) } else { k.clone() };
        if q.len() != nh * hd || k.len() != nkv * hd || v.len() != nkv * hd {
            bail!("gemma4: bad qkv shape l{l}: q{} k{} v{} hd{hd}", q.len(), k.len(), v.len());
        }
        let qn = self.w.vec_f32(&format!("blk.{l}.attn_q_norm.weight"))?;
        let kn = self.w.vec_f32(&format!("blk.{l}.attn_k_norm.weight"))?;
        for h in 0..nh {
            rmsnorm_in(&mut q[h * hd..(h + 1) * hd], &qn, cfg.eps);
        }
        for h in 0..nkv {
            rmsnorm_in(&mut k[h * hd..(h + 1) * hd], &kn, cfg.eps);
            rmsnorm_unweighted_in(&mut v[h * hd..(h + 1) * hd], cfg.eps);
        }
        let is_swa = cfg.swa[l];
        let (base, nrot) = if is_swa {
            (cfg.rope_base_swa, cfg.rope_dim_swa)
        } else {
            (cfg.rope_base_full, cfg.rope_dim_full)
        };
        let factors = if is_swa || self.rope_full.is_empty() { None } else { Some(self.rope_full.as_slice()) };
        rope_heads(&mut q, nh, hd, st.pos, base, nrot, factors);
        rope_heads(&mut k, nkv, hd, st.pos, base, nrot, factors);
        st.kc[l].extend_from_slice(&k);
        st.vc[l].extend_from_slice(&v);

        let dim = nkv * hd;
        let grp = nh / nkv;
        let pstart = if is_swa && cfg.sliding_window > 0 && st.pos + 1 > cfg.sliding_window {
            st.pos + 1 - cfg.sliding_window
        } else {
            0
        };
        let mut attn = vec![0f32; nh * hd];
        attn.par_chunks_mut(hd).enumerate().for_each(|(h, out)| {
            let kvh = h / grp;
            let qh = &q[h * hd..(h + 1) * hd];
            let npos = st.pos + 1 - pstart;
            let mut scores = vec![0f32; npos];
            for (s, p) in scores.iter_mut().zip(pstart..=st.pos) {
                let kk = &st.kc[l][p * dim + kvh * hd..p * dim + (kvh + 1) * hd];
                *s = crate::simd::dot(kk, qh);
            }
            softmax(&mut scores);
            for (si, w) in scores.iter().enumerate() {
                let p = pstart + si;
                let vv = &st.vc[l][p * dim + kvh * hd..p * dim + (kvh + 1) * hd];
                for (o, x) in out.iter_mut().zip(vv) {
                    *o += w * x;
                }
            }
        });
        let out = self.w.matvec_auto(&format!("blk.{l}.attn_output.weight"), &attn)?;
        Ok(rmsnorm(&out, &self.w.vec_f32(&format!("blk.{l}.post_attention_norm.weight"))?, cfg.eps))
    }

    pub fn forward(&self, st: &mut G4State, token: u32) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let emb_scale = (cfg.n_embd as f32).sqrt();
        let mut x = self.w.embedding_row(token, cfg.n_embd)?;
        for v in x.iter_mut() {
            *v *= emb_scale;
        }
        for l in 0..cfg.n_layer {
            let attn = self.attention(st, l, &x)?;
            for (a, b) in x.iter_mut().zip(&attn) {
                *a += b;
            }
            let xn = rmsnorm(&x, &self.w.vec_f32(&format!("blk.{l}.ffn_norm.weight"))?, cfg.eps);
            let gname = format!("blk.{l}.ffn_gate.weight");
            let uname = format!("blk.{l}.ffn_up.weight");
            let (gate, up) = if let Some(mut outs) = self.w.matvec_many(&[gname.clone(), uname.clone()], &xn) {
                (outs.remove(0), outs.remove(0))
            } else {
                (self.w.matvec(&gname, &xn)?, self.w.matvec(&uname, &xn)?)
            };
            let mut act = vec![0f32; gate.len()];
            for i in 0..act.len() {
                act[i] = gelu(gate[i]) * up[i];
            }
            let ff = self.w.matvec_auto(&format!("blk.{l}.ffn_down.weight"), &act)?;
            let ff = rmsnorm(&ff, &self.w.vec_f32(&format!("blk.{l}.post_ffw_norm.weight"))?, cfg.eps);
            for (a, b) in x.iter_mut().zip(&ff) {
                *a += b;
            }
            let scale = self.layer_scale[l];
            if scale != 1.0 {
                for v in x.iter_mut() {
                    *v *= scale;
                }
            }
        }
        let h = rmsnorm(&x, &self.w.vec_f32("output_norm.weight")?, cfg.eps);
        let head = if self.w.t("output.weight").is_ok() { "output.weight" } else { "token_embd.weight" };
        let mut logits = self.w.matvec_auto(head, &h)?;
        if cfg.softcap != 0.0 {
            for v in logits.iter_mut() {
                *v = cfg.softcap * (*v / cfg.softcap).tanh();
            }
        }
        st.pos += 1;
        Ok(logits)
    }
}
