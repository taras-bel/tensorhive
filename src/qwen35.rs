//! qwen35 dense hybrid engine: gated DeltaNet recurrent layers plus periodic
//! full-attention layers. This is the small dense Qwen3.5 trunk, not the MoE
//! variant and not qwen4exp's hyper-connected/QSA graph. The first implementation
//! is a correctness-oriented host path; it reuses the quantized row kernels and
//! the GDN recurrence shape already validated in qwen4exp.

use anyhow::{bail, Result};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

use crate::gguf::{Gguf, MetaValue, TensorInfo};
use crate::quant;

#[derive(Debug, Clone)]
pub struct Q35Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub rope_dim: usize,
    pub recurrent: Vec<bool>,
    pub ssm_d_conv: usize,
    pub ssm_d_state: usize,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    pub ssm_d_inner: usize,
}

impl Q35Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.get_str("general.architecture").unwrap_or("");
        if arch != "qwen35" {
            bail!("not a qwen35 gguf (arch {arch})");
        }
        let get = |k: &str| g.get_u64(&format!("qwen35.{k}"));
        let total_layers = get("block_count").unwrap_or(0) as usize;
        let nextn = get("nextn_predict_layers").unwrap_or(0) as usize;
        let n_layer = total_layers.saturating_sub(nextn);
        if n_layer == 0 {
            bail!("qwen35: invalid block_count {total_layers}");
        }
        let n_head = get("attention.head_count").unwrap_or(0) as usize;
        let n_head_kv = get("attention.head_count_kv").unwrap_or(n_head as u64) as usize;
        let head_dim = get("attention.key_length")
            .or_else(|| get("attention.value_length"))
            .unwrap_or(0) as usize;
        if n_head == 0 || n_head_kv == 0 || head_dim == 0 || n_head % n_head_kv != 0 {
            bail!("qwen35: invalid attention geometry heads={n_head} kv={n_head_kv} hd={head_dim}");
        }
        let interval = get("full_attention_interval").unwrap_or(4).max(1) as usize;
        let mut recurrent = vec![false; n_layer];
        let mut have_arr = false;
        if let Some(arr) = g.get_array("qwen35.attention.recurrent_layers") {
            have_arr = true;
            for (i, v) in arr.iter().take(n_layer).enumerate() {
                recurrent[i] = matches!(v, MetaValue::Bool(true));
            }
        }
        if !have_arr {
            for (i, r) in recurrent.iter_mut().enumerate() {
                *r = (i + 1) % interval != 0;
            }
        }
        let rope_dim = get("rope.dimension_count").unwrap_or(head_dim as u64) as usize;
        Ok(Self {
            n_layer,
            n_embd: get("embedding_length").unwrap_or(0) as usize,
            n_ff: get("feed_forward_length").unwrap_or(0) as usize,
            n_head,
            n_head_kv,
            head_dim,
            eps: g.get_f32("qwen35.attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            rope_base: g.get_f32("qwen35.rope.freq_base").unwrap_or(10_000_000.0),
            rope_dim,
            recurrent,
            ssm_d_conv: get("ssm.conv_kernel").unwrap_or(4) as usize,
            ssm_d_state: get("ssm.state_size").unwrap_or(128) as usize,
            ssm_n_group: get("ssm.group_count").unwrap_or(16) as usize,
            ssm_dt_rank: get("ssm.time_step_rank").unwrap_or(0) as usize,
            ssm_d_inner: get("ssm.inner_size").unwrap_or(0) as usize,
        })
    }
}


pub static P_GDN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_ATT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_FFN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_NORM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_HEAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_TR_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_CONV_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_REC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_OUT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub struct Q35Weights {
    pub g: Gguf,
    pub cuda: Option<Arc<crate::cuda::Cuda>>,
    pub had: Option<Hadamard>,
}

impl Q35Weights {
    pub fn t(&self, name: &str) -> Result<&TensorInfo> {
        self.g.tensors.iter().find(|t| t.name == name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))
    }

    pub fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let xt;
        let x = match &self.had {
            Some(h) => {
                xt = h.transform(name, x);
                &xt[..]
            }
            None => x,
        };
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

    pub fn vec_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.t(name)?;
        self.g.tensor_f32(t)
    }

    /// Batched device matvecs sharing one activation. Weight references are
    /// cached inside Cuda::weight_ref, so only the first use uploads a tensor.
    /// Any unsupported dtype/kernel falls back to the host path by returning None.
    pub fn matvec_many(&self, names: &[String], x: &[f32]) -> Option<Vec<Vec<f32>>> {
        let cu = self.cuda.as_ref()?;
        // Hadamard folding: the input transform depends only on the input
        // vector, so a homogeneous batch shares one transform. Mixed batches
        // (never produced by the forward pass) refuse the fast path — callers
        // fall back to per-name matvec, which transforms each input correctly.
        let xt;
        let x = match &self.had {
            Some(h) => {
                let folded = names.iter().filter(|n| h.names.contains(n.as_str())).count();
                if folded == 0 {
                    x
                } else if folded == names.len() {
                    let t_tr = std::time::Instant::now();
                    xt = h.transform(&names[0], x);
                    P_TR_NS.fetch_add(t_tr.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    &xt[..]
                } else {
                    if std::env::var_os("TENSORHIVE_GPU_DEBUG").is_some() {
                        eprintln!("[mv-mixed] {} folded of {} in batch starting {}", folded, names.len(), names[0]);
                    }
                    return None;
                }
            }
            None => x,
        };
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
        let cols = t.dims[0] as usize;
        if cols != n_embd {
            bail!("token_embd width {cols} != embedding {n_embd}");
        }
        let row = tok as usize;
        let rows = t.dims[1] as usize;
        if row >= rows {
            bail!("token id {tok} outside embedding rows {rows}");
        }
        let rb = quant::nbytes(t.dtype, cols)?;
        let data = self.g.tensor_bytes(t)?;
        let mut out = vec![0f32; cols];
        quant::dequant(t.dtype, &data[row * rb..(row + 1) * rb], &mut out)?;
        Ok(out)
    }
}

fn rms_norm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0f32 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale * w[i];
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    rms_norm_into(x, w, eps, &mut out);
    out
}


fn trace_vec(tag: &str, v: &[f32]) {
    if std::env::var_os("TENSORHIVE_Q35_TRACE").is_none() {
        return;
    }
    if let Ok(dir) = std::env::var("TENSORHIVE_Q35_FULLDUMP") {
        if tag.contains("gated_normed") || tag.contains("attn_out") || tag.contains("conv_out") || tag.contains("l_out") {
            let path = format!("{}/th_{}.txt", dir, tag.replace('.', "_"));
            let body: Vec<String> = v.iter().map(|x| format!("{:.6}", x)).collect();
            let _ = std::fs::write(&path, body.join(" "));
        }
    }
    let sum: f32 = v.iter().sum();
    let ss: f32 = v.iter().map(|x| x * x).sum();
    let first: Vec<String> = v.iter().take(8).map(|x| format!("{:.5}", x)).collect();
    eprintln!("[q35t] {} n{} sum{:.4} ss{:.4} [{}]", tag, v.len(), sum, ss, first.join(","));
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn softplus(v: f32) -> f32 {
    if v > 20.0 { v } else { (1.0 + v.exp()).ln() }
}

fn softmax(v: &mut [f32]) {
    let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in v.iter_mut() {
        *x = (*x - mx).exp();
        sum += *x;
    }
    if sum > 0.0 {
        for x in v.iter_mut() {
            *x /= sum;
        }
    }
}

/// Text positions are identical in every mrope section, so interleaved MRoPE
/// degenerates to ordinary NEOX partial rotary on the first n_rot dimensions.
fn rope_neox_partial(head: &mut [f32], pos: usize, n_rot: usize, base: f32) {
    if n_rot == 0 {
        return;
    }
    let half = n_rot / 2;
    for i in 0..half {
        let freq = base.powf(-2.0 * i as f32 / n_rot as f32);
        let ang = pos as f32 * freq;
        let (c, s) = (ang.cos(), ang.sin());
        let a = head[i];
        let b = head[i + half];
        head[i] = a * c - b * s;
        head[i + half] = a * s + b * c;
    }
}

/// prism.hadamard folding (Loyal-style ternary qwen35): the stored weight is
/// W_f = W·H·D with the normalized block Hadamard H and ±1 signs D folded in,
/// so a matmul input must be transformed as x → D·(H·x) (explicit-post sign
/// mode: signs after the rotation). H is the Sylvester-Walsh matrix with
/// entries (-1)^popcount(r&c)/sqrt(block) — exactly what the in-place
/// butterfly produces — applied independently per block_size chunk of the
/// input. For grouped-GDN models the ssm_out input additionally permutes from
/// tiled head order [hd, nk, rep] to grouped [hd, rep, nk] first.
pub struct Hadamard {
    pub block: usize,
    pub signs: std::collections::HashMap<usize, Vec<f32>>,
    pub names: std::collections::HashSet<String>,
    pub gdn_v_grouped: bool,
    pub dt_rank: usize,
    pub n_group: usize,
}

impl Hadamard {
    /// `Ok(None)` means the model genuinely has no prism transform; a model
    /// whose metadata DECLARES the transform but in a shape we do not support
    /// is a hard error. Before the T1-08 fix the unsupported shapes printed
    /// "weights will be wrong" and inference continued on corrupted weights.
    pub fn from_gguf(g: &Gguf) -> Result<Option<Self>> {
        let Some(mode) = g.get_str("prism.hadamard.sign_mode") else {
            return Ok(None);
        };
        if mode != "explicit-post" {
            bail!(
                "qwen35: hadamard sign_mode '{mode}' is declared but unsupported — \
                 refusing to run on wrong weights (supported: explicit-post)"
            );
        }
        let block = g.get_u64("prism.hadamard.block_size").unwrap_or(0) as usize;
        if block == 0 || (block & (block - 1)) != 0 {
            bail!("qwen35: hadamard block_size {block} is not a non-zero power of two");
        }
        let widths = g
            .get_array("prism.hadamard.sign_widths")
            .ok_or_else(|| anyhow::anyhow!("qwen35: sign_mode declared but sign_widths missing"))?;
        let values = g
            .get_array("prism.hadamard.sign_values")
            .ok_or_else(|| anyhow::anyhow!("qwen35: sign_mode declared but sign_values missing"))?;
        let names_arr = g
            .get_array("prism.hadamard.weight_names")
            .ok_or_else(|| anyhow::anyhow!("qwen35: sign_mode declared but weight_names missing"))?;
        let widths: Vec<usize> = widths
            .iter()
            .filter_map(|v| match v {
                MetaValue::I32(x) => Some(*x as usize),
                MetaValue::U32(x) => Some(*x as usize),
                _ => None,
            })
            .collect();
        let values: Vec<f32> = values
            .iter()
            .filter_map(|v| match v {
                MetaValue::I32(x) => Some(*x as f32),
                _ => None,
            })
            .collect();
        let mut signs = std::collections::HashMap::new();
        let mut off = 0usize;
        for &w in &widths {
            if w % block != 0 || off + w > values.len() {
                bail!(
                    "qwen35: hadamard sign width {w} is not block-aligned or overruns sign_values"
                );
            }
            signs.insert(w, values[off..off + w].to_vec());
            off += w;
        }
        let names: std::collections::HashSet<String> = names_arr
            .iter()
            .filter_map(|v| match v {
                MetaValue::String(s) => Some(s.clone()),
                _ => None,
            })
            .collect();
        if names.is_empty() {
            bail!("qwen35: hadamard weight_names is declared but empty");
        }
        let h = Self {
            block,
            signs,
            names,
            gdn_v_grouped: matches!(g.get("prism.hadamard.gdn_v_grouped"), Some(MetaValue::Bool(true))),
            dt_rank: g.get_u64("qwen35.ssm.time_step_rank").unwrap_or(0) as usize,
            n_group: g.get_u64("qwen35.ssm.group_count").unwrap_or(0) as usize,
        };
        eprintln!(
            "[qwen35] hadamard folding: {} weights, block {}, sign widths {:?}",
            h.names.len(),
            h.block,
            h.signs.keys().collect::<Vec<_>>()
        );
        Ok(Some(h))
    }

    /// In-place fast Walsh-Hadamard butterfly on one chunk (length must be a
    /// power of two). Computes y = H·x for H(r,c) = (-1)^popcount(r&c).
    fn fwht(x: &mut [f32]) {
        let n = x.len();
        let mut h = 1usize;
        while h < n {
            let mut i = 0;
            while i < n {
                for j in i..i + h {
                    let a = x[j];
                    let b = x[j + h];
                    x[j] = a + b;
                    x[j + h] = a - b;
                }
                i += 2 * h;
            }
            h *= 2;
        }
    }

    /// Transform a matmul input for the folded weight `name`. Returns the
    /// input unchanged (borrowed) when the weight is not folded.
    pub fn transform<'a>(&self, name: &str, x: &'a [f32]) -> std::borrow::Cow<'a, [f32]> {
        if !self.names.contains(name) {
            return std::borrow::Cow::Borrowed(x);
        }
        let width = x.len();
        let mut v = x.to_vec();
        // tiled->grouped V-head permutation for ssm_out inputs, matching the
        // reference (llama-graph.cpp set_gdn_v_perm): the recurrence produces V
        // heads in tiled order [hd, nk, rep] but the folded weight expects the
        // grouped [hd, rep, nk] order. Blocks of head_dim channels move as units:
        // out[d + hd*(r + rep*k)] = in[d + hd*(k + nk*r)].
        if self.gdn_v_grouped && name.contains(".ssm_out.") && self.dt_rank > 0 && self.n_group > 0 {
            let nv = self.dt_rank;
            let nk = self.n_group;
            let rep = nv / nk;
            let hd = width / nv;
            if rep > 1 && nv % nk == 0 && width % nv == 0 {
                let src = v.clone();
                for k in 0..nk {
                    for r in 0..rep {
                        for d in 0..hd {
                            v[d + hd * (r + rep * k)] = src[d + hd * (k + nk * r)];
                        }
                    }
                }
            }
        }
        let scale = 1.0f32 / (self.block as f32).sqrt();
        if width % self.block == 0 {
            for chunk in v.chunks_exact_mut(self.block) {
                Self::fwht(chunk);
            }
            if let Some(sg) = self.signs.get(&width) {
                for (e, &s) in v.iter_mut().zip(sg.iter()) {
                    *e *= scale * s;
                }
            } else {
                for e in v.iter_mut() {
                    *e *= scale;
                }
            }
        }
        std::borrow::Cow::Owned(v)
    }
}

pub struct Q35State {
    pub pos: usize,
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    gdn_state: Vec<Vec<f32>>,
    gdn_conv: Vec<Vec<f32>>,
}

impl Q35State {
    pub fn new(cfg: &Q35Config) -> Self {
        let hd = cfg.ssm_d_state;
        let nvh = cfg.ssm_dt_rank;
        let conv_ch = cfg.ssm_d_inner + 2 * cfg.ssm_n_group * cfg.ssm_d_state;
        Self {
            pos: 0,
            kv_k: vec![Vec::new(); cfg.n_layer],
            kv_v: vec![Vec::new(); cfg.n_layer],
            gdn_state: vec![vec![0.0; nvh * hd * hd]; cfg.n_layer],
            gdn_conv: vec![vec![0.0; conv_ch * cfg.ssm_d_conv.saturating_sub(1)]; cfg.n_layer],
        }
    }
}

pub struct Q35Exp {
    pub cfg: Q35Config,
    pub w: Q35Weights,
    pub attn_norm: Vec<Vec<f32>>,
    pub post_norm: Vec<Vec<f32>>,
    pub attn_q_norm: Vec<Vec<f32>>,
    pub attn_k_norm: Vec<Vec<f32>>,
    pub ssm_conv: Vec<Vec<f32>>,
    pub ssm_dt: Vec<Vec<f32>>,
    pub ssm_a: Vec<Vec<f32>>,
    pub ssm_norm: Vec<Vec<f32>>,
    pub output_norm: Vec<f32>,
}

impl Q35Exp {
    pub fn load(path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        let cfg = Q35Config::from_gguf(&g)?;
        if cfg.n_embd == 0 || cfg.n_ff == 0 || cfg.ssm_dt_rank == 0 || cfg.ssm_d_inner == 0 {
            bail!("qwen35: incomplete dimensions in metadata");
        }
        let cuda = if std::env::var_os("TENSORHIVE_Q35_NOGPU").is_some() {
            None
        } else {
            crate::cuda::Cuda::load_gated("qwen35")
                .map_err(|e| anyhow::anyhow!(e))?
                .map(Arc::new)
        };
        let had = Hadamard::from_gguf(&g)?;
        let w = Q35Weights { g, cuda, had };
        let mut e = Self {
            cfg,
            w,
            attn_norm: Vec::new(),
            post_norm: Vec::new(),
            attn_q_norm: Vec::new(),
            attn_k_norm: Vec::new(),
            ssm_conv: Vec::new(),
            ssm_dt: Vec::new(),
            ssm_a: Vec::new(),
            ssm_norm: Vec::new(),
            output_norm: Vec::new(),
        };
        for l in 0..e.cfg.n_layer {
            e.attn_norm.push(e.w.vec_f32(&format!("blk.{l}.attn_norm.weight"))?);
            e.post_norm.push(e.w.vec_f32(&format!("blk.{l}.post_attention_norm.weight"))?);
            if e.cfg.recurrent[l] {
                e.ssm_conv.push(e.w.vec_f32(&format!("blk.{l}.ssm_conv1d.weight"))?);
                e.ssm_dt.push(e.w.vec_f32(&format!("blk.{l}.ssm_dt.bias"))?);
                e.ssm_a.push(e.w.vec_f32(&format!("blk.{l}.ssm_a"))?);
                e.ssm_norm.push(e.w.vec_f32(&format!("blk.{l}.ssm_norm.weight"))?);
                e.attn_q_norm.push(Vec::new());
                e.attn_k_norm.push(Vec::new());
            } else {
                e.attn_q_norm.push(e.w.vec_f32(&format!("blk.{l}.attn_q_norm.weight"))?);
                e.attn_k_norm.push(e.w.vec_f32(&format!("blk.{l}.attn_k_norm.weight"))?);
                e.ssm_conv.push(Vec::new());
                e.ssm_dt.push(Vec::new());
                e.ssm_a.push(Vec::new());
                e.ssm_norm.push(Vec::new());
            }
        }
        e.output_norm = e.w.vec_f32("output_norm.weight")?;
        Ok(e)
    }

    fn add_inplace(dst: &mut [f32], src: &[f32]) {
        for (d, s) in dst.iter_mut().zip(src) {
            *d += s;
        }
    }

    fn gdn_projections(&self, l: usize, x: &[f32], conv_ch: usize, val_dim: usize, nvh: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let qcat_name = format!("blk.{l}.attn_qkv_gate.weight");
        let q_name = format!("blk.{l}.attn_qkv.weight");
        let z_name = format!("blk.{l}.attn_gate.weight");
        let bacat_name = format!("blk.{l}.ssm_beta_alpha.weight");
        let b_name = format!("blk.{l}.ssm_beta.weight");
        let a_name = format!("blk.{l}.ssm_alpha.weight");
        let qcat = self.w.t(&qcat_name).is_ok();
        let bacat = self.w.t(&bacat_name).is_ok();
        let mut names = Vec::new();
        if qcat {
            names.push(qcat_name.clone());
        } else {
            names.extend([q_name.clone(), z_name.clone()]);
        }
        if bacat {
            names.push(bacat_name.clone());
        } else {
            names.extend([b_name.clone(), a_name.clone()]);
        }

        // Split by folding membership: folded weights need the Hadamard-transformed
        // input, unfolded ones (ssm_beta/ssm_alpha) need it raw — one batch can
        // never mix the two, and the mixed-batch refusal was silently dropping
        // the huge qkv projection onto the CPU dequant path every layer.
        let (folded, plain): (Vec<String>, Vec<String>) = match &self.w.had {
            Some(h) => names.iter().cloned().partition(|n| h.names.contains(n.as_str())),
            None => (Vec::new(), names.clone()),
        };
        let mut outs: Vec<Option<Vec<f32>>> = vec![None; names.len()];
        for group in [folded, plain] {
            if group.is_empty() {
                continue;
            }
            let res = match self.w.matvec_many(&group, x) {
                Some(o) => o,
                None => group
                    .iter()
                    .map(|n| self.w.matvec(n, x))
                    .collect::<Result<Vec<_>>>()?,
            };
            for (n, o) in group.iter().zip(res) {
                let idx = names.iter().position(|m| m == n).unwrap();
                outs[idx] = Some(o);
            }
        }
        let mut outs: Vec<Vec<f32>> = outs.into_iter().map(|o| o.unwrap()).collect();
        let mut next = || outs.remove(0);
        let (qkv, z) = if qcat {
            let qkvz = next();
            (qkvz[..conv_ch].to_vec(), qkvz[conv_ch..conv_ch + val_dim].to_vec())
        } else {
            (next(), next())
        };
        let ba = if bacat {
            next()
        } else {
            let mut b = next();
            b.extend(next());
            b
        };
        if qkv.len() != conv_ch || z.len() != val_dim || ba.len() != 2 * nvh {
            bail!("qwen35: bad GDN projection shape l{l}");
        }
        Ok((qkv, z, ba))
    }

    fn gdn_step(&self, st: &mut Q35State, l: usize, x: &[f32]) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let hd = cfg.ssm_d_state;
        let nkh = cfg.ssm_n_group;
        let nvh = cfg.ssm_dt_rank;
        let key_dim = hd * nkh;
        let val_dim = cfg.ssm_d_inner;
        let conv_ch = key_dim * 2 + val_dim;
        let dc = cfg.ssm_d_conv;
        if val_dim != hd * nvh {
            bail!("qwen35: unsupported GDN inner geometry inner={val_dim} heads={nvh} hd={hd}");
        }
        let t_proj = std::time::Instant::now();
        let (qkv, z, ba) = self.gdn_projections(l, x, conv_ch, val_dim, nvh)?;
        P_PROJ_NS.fetch_add(t_proj.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t_conv = std::time::Instant::now();
        let gtr = std::env::var("TENSORHIVE_Q35_TRACE").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(-1) == l as i64 && st.pos == 0;
        if gtr {
            trace_vec(&format!("l{l}.qkv"), &qkv);
            trace_vec(&format!("l{l}.z"), &z);
            trace_vec(&format!("l{l}.ba"), &ba);
        }

        // causal depthwise conv; ggml weight layout is [kernel, channel]
        let conv_w = &self.ssm_conv[l];
        let hist = &mut st.gdn_conv[l];
        let mut conv_out = vec![0f32; conv_ch];
        for c in 0..conv_ch {
            let mut acc = 0f32;
            for k in 0..dc - 1 {
                acc += conv_w[k + dc * c] * hist[c * (dc - 1) + k];
            }
            acc += conv_w[dc - 1 + dc * c] * qkv[c];
            conv_out[c] = silu(acc);
        }
        for c in 0..conv_ch {
            for k in 0..dc - 2 {
                hist[c * (dc - 1) + k] = hist[c * (dc - 1) + k + 1];
            }
            hist[c * (dc - 1) + dc - 2] = qkv[c];
        }

        P_CONV_NS.fetch_add(t_conv.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let epsn = cfg.eps;
        let l2 = |v: &mut [f32]| {
            for row in v.chunks_mut(hd) {
                let mut ss = 0f32;
                for &x in row.iter() {
                    ss += x * x;
                }
                let scale = 1.0 / (ss + epsn).sqrt();
                for x in row.iter_mut() {
                    *x *= scale;
                }
            }
        };
        if gtr {
            trace_vec(&format!("l{l}.conv_out"), &conv_out);
        }
        let mut q = conv_out[..key_dim].to_vec();
        let mut k = conv_out[key_dim..key_dim * 2].to_vec();
        let v = &conv_out[key_dim * 2..];
        l2(&mut q);
        l2(&mut k);
        if gtr {
            trace_vec(&format!("l{l}.q_l2"), &q);
            trace_vec(&format!("l{l}.k_l2"), &k);
        }

        let beta_in = &ba[..nvh];
        let alpha_in = &ba[nvh..];
        let t_rec = std::time::Instant::now();
        let state = &mut st.gdn_state[l];
        let scale = 1.0 / (hd as f32).sqrt();
        let ssm_dt = &self.ssm_dt[l];
        let ssm_a = &self.ssm_a[l];
        let head_out: Vec<f32> = state
            .par_chunks_mut(hd * hd)
            .enumerate()
            .flat_map(|(vh, s)| {
                let beta = sigmoid(beta_in[vh]);
                let alpha = softplus(alpha_in[vh] + ssm_dt[vh]);
                let decay = (alpha * ssm_a[vh]).exp();
                let kh = vh % nkh;
                let q_h = &q[kh * hd..(kh + 1) * hd];
                let k_h = &k[kh * hd..(kh + 1) * hd];
                let v_h = &v[vh * hd..(vh + 1) * hd];
                for x in s.iter_mut() {
                    *x *= decay;
                }
                let mut delta = vec![0f32; hd];
                for j in 0..hd {
                    let row = &s[j * hd..(j + 1) * hd];
                    delta[j] = (v_h[j] - crate::simd::dot(row, k_h)) * beta;
                }
                for j in 0..hd {
                    let row = &mut s[j * hd..(j + 1) * hd];
                    let dj = delta[j];
                    for i in 0..hd {
                        row[i] += k_h[i] * dj;
                    }
                }
                let mut o = vec![0f32; hd];
                for j in 0..hd {
                    let row = &s[j * hd..(j + 1) * hd];
                    o[j] = crate::simd::dot(row, q_h) * scale;
                }
                o
            })
            .collect();
        P_REC_NS.fetch_add(t_rec.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if gtr {
            trace_vec(&format!("l{l}.head_out"), &head_out);
        }
        let mut out = head_out;

        // qwen35's output gate is SiLU(z), unlike qwen4exp's sigmoid(z).
        let norm_w = &self.ssm_norm[l];
        for vh in 0..nvh {
            let row = &mut out[vh * hd..(vh + 1) * hd];
            let mut ss = 0f32;
            for &x in row.iter() {
                ss += x * x;
            }
            let rscale = 1.0 / (ss / hd as f32 + epsn).sqrt();
            for j in 0..hd {
                let zv = z[vh * hd + j];
                row[j] = row[j] * rscale * norm_w[j] * silu(zv);
            }
        }
        if gtr {
            trace_vec(&format!("l{l}.gated_normed"), &out);
        }
        let t_out = std::time::Instant::now();
        let r = self.w.matvec_auto(&format!("blk.{l}.ssm_out.weight"), &out);
        P_OUT_NS.fetch_add(t_out.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    }

    fn attention_step(&self, st: &mut Q35State, l: usize, x: &[f32], pos: usize) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let qname = format!("blk.{l}.attn_q.weight");
        let kname = format!("blk.{l}.attn_k.weight");
        let vname = format!("blk.{l}.attn_v.weight");
        let (q_full, mut k_cur, v_cur) = if let Some(mut outs) = self.w.matvec_many(&[qname.clone(), kname.clone(), vname.clone()], x) {
            (outs.remove(0), outs.remove(0), outs.remove(0))
        } else {
            (
                self.w.matvec(&qname, x)?,
                self.w.matvec(&kname, x)?,
                self.w.matvec(&vname, x)?,
            )
        };
        if q_full.len() != nh * hd * 2 || k_cur.len() != nkv * hd || v_cur.len() != nkv * hd {
            bail!("qwen35: bad attention projection shape l{l}");
        }

        let mut q_heads = vec![0f32; nh * hd];
        let mut gates = vec![0f32; nh * hd];
        for h in 0..nh {
            let mut normed = vec![0f32; hd];
            rms_norm_into(&q_full[h * 2 * hd..h * 2 * hd + hd], &self.attn_q_norm[l], cfg.eps, &mut normed);
            q_heads[h * hd..(h + 1) * hd].copy_from_slice(&normed);
            gates[h * hd..(h + 1) * hd].copy_from_slice(&q_full[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        }
        if std::env::var_os("TENSORHIVE_Q35_TRACE").is_some() && pos == 0 {
            trace_vec(&format!("l{l}.k_raw"), &k_cur);
        }
        for h in 0..nkv {
            let mut normed = vec![0f32; hd];
            rms_norm_into(&k_cur[h * hd..(h + 1) * hd], &self.attn_k_norm[l], cfg.eps, &mut normed);
            k_cur[h * hd..(h + 1) * hd].copy_from_slice(&normed);
        }
        if std::env::var_os("TENSORHIVE_Q35_TRACE").is_some() && pos == 0 {
            trace_vec(&format!("l{l}.k_normed"), &k_cur);
        }
        for h in 0..nh {
            rope_neox_partial(&mut q_heads[h * hd..(h + 1) * hd], pos, cfg.rope_dim, cfg.rope_base);
        }
        for h in 0..nkv {
            rope_neox_partial(&mut k_cur[h * hd..(h + 1) * hd], pos, cfg.rope_dim, cfg.rope_base);
        }
        if std::env::var_os("TENSORHIVE_Q35_TRACE").is_some() && pos == 0 {
            trace_vec(&format!("l{l}.q_roped"), &q_heads);
            trace_vec(&format!("l{l}.k_roped"), &k_cur);
        }

        st.kv_k[l].extend_from_slice(&k_cur);
        st.kv_v[l].extend_from_slice(&v_cur);
        let npos = pos + 1;
        let scale = 1.0 / (hd as f32).sqrt();
        let grp = nh / nkv;
        let mut out = vec![0f32; nh * hd];
        for h in 0..nh {
            let kh = h / grp;
            let q = &q_heads[h * hd..(h + 1) * hd];
            let mut att = Vec::with_capacity(npos);
            for p in 0..npos {
                let kb = &st.kv_k[l][(p * nkv + kh) * hd..(p * nkv + kh) * hd + hd];
                att.push(crate::simd::dot(q, kb) * scale);
            }
            softmax(&mut att);
            let oh = &mut out[h * hd..(h + 1) * hd];
            for (pi, p) in (0..npos).enumerate() {
                let vb = &st.kv_v[l][(p * nkv + kh) * hd..(p * nkv + kh) * hd + hd];
                crate::simd::waxpy(oh, att[pi], vb);
            }
        }
        if std::env::var_os("TENSORHIVE_Q35_TRACE").is_some() && pos == 0 {
            trace_vec(&format!("l{l}.attn_raw"), &out);
        }
        for d in 0..nh * hd {
            out[d] *= sigmoid(gates[d]);
        }
        if std::env::var_os("TENSORHIVE_Q35_TRACE").is_some() && pos == 0 {
            trace_vec(&format!("l{l}.attn_gated"), &out);
        }
        self.w.matvec_auto(&format!("blk.{l}.attn_output.weight"), &out)
    }

    pub fn forward(&self, st: &mut Q35State, tok: u32) -> Result<Vec<f32>> {
        let pos = st.pos;
        let trace_l: i64 = std::env::var("TENSORHIVE_Q35_TRACE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(-1);
        let mut x = self.w.embedding_row(tok, self.cfg.n_embd)?;
        if trace_l >= 0 && pos == 0 {
            trace_vec("input_embed", &x);
        }
        for l in 0..self.cfg.n_layer {
            let tr = pos == 0 && l as i64 == trace_l;
            let xn = rms_norm(&x, &self.attn_norm[l], self.cfg.eps);
            if tr {
                trace_vec(&format!("l{l}.attn_norm"), &xn);
                trace_vec(&format!("l{l}.inpSA"), &x);
            }
            let t_att = std::time::Instant::now();
            let att = if self.cfg.recurrent[l] {
                self.gdn_step(st, l, &xn)?
            } else {
                self.attention_step(st, l, &xn, pos)?
            };
            if self.cfg.recurrent[l] {
                P_GDN_NS.fetch_add(t_att.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            } else {
                P_ATT_NS.fetch_add(t_att.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            if tr {
                trace_vec(&format!("l{l}.attn_out"), &att);
            }
            Self::add_inplace(&mut x, &att);
            if tr {
                trace_vec(&format!("l{l}.post_res1"), &x);
            }

            let xn = rms_norm(&x, &self.post_norm[l], self.cfg.eps);
            if tr {
                trace_vec(&format!("l{l}.post_norm"), &xn);
            }
            let t_ffn = std::time::Instant::now();
            let gname = format!("blk.{l}.ffn_gate.weight");
            let uname = format!("blk.{l}.ffn_up.weight");
            let (gate, up) = if let Some(mut outs) = self.w.matvec_many(&[gname.clone(), uname.clone()], &xn) {
                (outs.remove(0), outs.remove(0))
            } else {
                (self.w.matvec(&gname, &xn)?, self.w.matvec(&uname, &xn)?)
            };
            if tr {
                trace_vec(&format!("l{l}.ffn_gate"), &gate);
                trace_vec(&format!("l{l}.ffn_up"), &up);
            }
            let mut act = vec![0f32; self.cfg.n_ff];
            for i in 0..self.cfg.n_ff {
                act[i] = silu(gate[i]) * up[i];
            }
            if tr {
                trace_vec(&format!("l{l}.ffn_act"), &act);
            }
            let down = self.w.matvec_auto(&format!("blk.{l}.ffn_down.weight"), &act)?;
            if tr {
                trace_vec(&format!("l{l}.ffn_downout"), &down);
            }
            Self::add_inplace(&mut x, &down);
            P_FFN_NS.fetch_add(t_ffn.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if tr {
                trace_vec(&format!("l{l}.l_out"), &x);
            }
        }
        st.pos += 1;
        P_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let t_head = std::time::Instant::now();
        let xn = rms_norm(&x, &self.output_norm, self.cfg.eps);
        let logits = if self.w.t("output.weight").is_ok() {
            self.w.matvec_auto("output.weight", &xn)?
        } else {
            self.w.matvec_auto("token_embd.weight", &xn)?
        };
        P_HEAD_NS.fetch_add(t_head.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if std::env::var_os("TENSORHIVE_Q35_LOGITS").is_some() {
            // softmax logprob top-8 dump for reference comparison
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for &v in logits.iter() {
                sum += (v - mx).exp();
            }
            let lse = mx + sum.ln();
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let top: Vec<String> = idx
                .iter()
                .take(8)
                .map(|&i| format!("{}:{:.4}", i, logits[i] - lse))
                .collect();
            eprintln!("[q35dump] pos {} tok {} xnorm {:.6} top {}", pos, tok, {
                let s: f32 = x.iter().map(|v| v * v).sum();
                (s / x.len() as f32).sqrt()
            }, top.join(" "));
        }
        Ok(logits)
    }
}
