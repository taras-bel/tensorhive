//! mistral5 hybrid engine: Gated DeltaProduct linear attention, NoPE MQA with
//! a DSA sparse indexer, latent-shortcut MoE and a 3-stream wide residual.
//! First implementation is a correctness-oriented host path following
//! ds4/gguf-tools/mistral5_convert.py reference_forward exactly. GPU offload
//! and expert streaming come after bitwise validation.

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::gguf::{Gguf, TensorInfo};
use crate::quant;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mixer {
    None,
    Gdp,
    Attn,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

#[derive(Debug, Clone, Copy)]
pub struct M5Block {
    pub mixer: Mixer,
    pub ffn: FfnKind,
}

#[derive(Debug, Clone)]
pub struct M5Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub eps: f32,
    pub wide_residual: usize,
    pub wr_max_forget: f32,
    // attention
    pub n_head: usize,
    pub head_dim: usize,
    // dsa indexer
    pub dsa_heads: usize,
    pub dsa_dim: usize,
    pub dsa_topk: usize,
    // gdp
    pub qk_heads: usize,
    pub qk_dim: usize,
    pub v_heads: usize,
    pub v_dim: usize,
    pub n_householder: usize,
    pub conv_kernel: usize,
    pub decay_lower_bound: f32,
    // moe
    pub n_expert: usize,
    pub expert_used: usize,
    pub expert_latent: usize,
    pub expert_ff: usize,
    pub dense_ff: usize,
    pub routed_scale: f32,
    pub bias_logit_space: bool,
    pub sqrelu_clamp: f32,
    pub blocks: Vec<M5Block>,
    pub vocab: usize,
}

impl M5Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.get_str("general.architecture").unwrap_or("");
        if arch != "mistral5" {
            bail!("not a mistral5 gguf (arch {arch})");
        }
        let get = |k: &str| g.get_u64(&format!("mistral5.{k}"));
        let pat = g
            .get_str("mistral5.hybrid_layer_pattern")
            .ok_or_else(|| anyhow::anyhow!("missing hybrid_layer_pattern"))?;
        let mut blocks = Vec::new();
        let chars: Vec<char> = pat.chars().collect();
        let mut pos = 0usize;
        while pos < chars.len() {
            let ch = chars[pos];
            if ch == 'M' || ch == '*' {
                let mixer = if ch == 'M' { Mixer::Gdp } else { Mixer::Attn };
                if pos + 1 < chars.len() && chars[pos + 1] == 'E' {
                    blocks.push(M5Block { mixer, ffn: FfnKind::Moe });
                    pos += 2;
                } else {
                    blocks.push(M5Block { mixer, ffn: FfnKind::None });
                    pos += 1;
                }
            } else if ch == '-' {
                blocks.push(M5Block { mixer: Mixer::None, ffn: FfnKind::Dense });
                pos += 1;
            } else {
                bail!("hybrid pattern bad char {ch:?}");
            }
        }
        let n_layer = get("block_count").unwrap_or(0) as usize;
        if blocks.len() != n_layer {
            bail!("pattern produced {} blocks, metadata says {n_layer}", blocks.len());
        }
        let bias_space = g.get_str("mistral5.router_bias_space").unwrap_or("score");
        Ok(Self {
            n_layer,
            n_embd: get("embedding_length").unwrap_or(0) as usize,
            eps: g
                .get_f32("mistral5.attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5) as f32,
            wide_residual: get("wide_residual.count").unwrap_or(3) as usize,
            wr_max_forget: g.get_f32("mistral5.wide_residual.max_forget").unwrap_or(0.1),
            n_head: get("attention.head_count").unwrap_or(0) as usize,
            head_dim: get("attention.key_length").unwrap_or(0) as usize,
            dsa_heads: get("dsa.head_count").unwrap_or(0) as usize,
            dsa_dim: get("dsa.head_dim").unwrap_or(0) as usize,
            dsa_topk: get("dsa.top_k").unwrap_or(0) as usize,
            qk_heads: get("gdp.qk_head_count").unwrap_or(0) as usize,
            qk_dim: get("gdp.qk_head_dim").unwrap_or(0) as usize,
            v_heads: get("gdp.v_head_count").unwrap_or(0) as usize,
            v_dim: get("gdp.v_head_dim").unwrap_or(0) as usize,
            n_householder: get("gdp.num_householder").unwrap_or(3) as usize,
            conv_kernel: get("gdp.conv_kernel").unwrap_or(4) as usize,
            decay_lower_bound: g.get_f32("mistral5.gdp.decay_lower_bound").unwrap_or(0.0),
            n_expert: get("expert_count").unwrap_or(0) as usize,
            expert_used: get("expert_used_count").unwrap_or(0) as usize,
            expert_latent: get("expert_latent_dim").unwrap_or(0) as usize,
            expert_ff: get("expert_feed_forward_length").unwrap_or(0) as usize,
            dense_ff: get("feed_forward_length").unwrap_or(0) as usize,
            routed_scale: g.get_f32("mistral5.expert_weight_scale").unwrap_or(1.0),
            bias_logit_space: bias_space == "logit",
            sqrelu_clamp: g.get_f32("mistral5.squared_relu_tanh_clamp_scale").unwrap_or(0.0),
            blocks,
            vocab: 0, // filled by caller from tensor shapes
        })
    }
}

pub struct M5Weights {
    pub g: Gguf,
    pub cuda: Option<std::sync::Arc<crate::cuda::Cuda>>,
}

impl M5Weights {
    /// Batched device matvecs sharing one activation. Falls back per-tensor
    /// to the host path when CUDA or a kernel is unavailable.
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
}

impl M5Weights {
    pub fn t(&self, name: &str) -> Result<&TensorInfo> {
        self.g
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))
    }

    /// rows = dims[1]*dims[2].. flattened; row0/rows select a row window.
    /// Used for 3D expert tensors where one expert is a contiguous row range.
    pub fn matvec_rows(&self, name: &str, x: &[f32], row0: usize, rows: usize) -> Result<Vec<f32>> {
        let t = self.t(name)?;
        let cols = t.dims[0] as usize;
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
        (row0..row0 + rows)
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

    /// Parallel matvec over several row windows of one tensor sharing one
    /// input vector — one rayon dispatch for all experts in a layer.
    /// windows: (row0, rows) per expert. Returns concatenated outputs.
    pub fn matvec_windows(&self, name: &str, x: &[f32], windows: &[(usize, usize)]) -> Result<Vec<Vec<f32>>> {
        let t = self.t(name)?;
        let cols = t.dims[0] as usize;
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
        let jobs: Vec<(usize, usize, usize)> = windows
            .iter()
            .enumerate()
            .flat_map(|(wi, &(row0, rows))| (0..rows).map(move |r| (wi, row0 + r, r)))
            .collect();
        let mut outs: Vec<Vec<f32>> = windows.iter().map(|&(_, rows)| vec![0f32; rows]).collect();
        let results: Vec<(usize, usize, f32)> = jobs
            .into_par_iter()
            .map_init(
                || vec![0f32; bs],
                |buf, (wi, rabs, rrel)| {
                    let row = &data[rabs * rb..(rabs + 1) * rb];
                    let v = match &int_act {
                        Some(act) => quant::dot_q8(dtype, row, act),
                        None => quant::dot_buf(dtype, row, x, buf),
                    };
                    v.map(|v| (wi, rrel, v))
                },
            )
            .collect::<Result<Vec<_>>>()
            .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
        for (wi, rrel, v) in results {
            outs[wi][rrel] = v;
        }
        Ok(outs)
    }

    /// Same-input-per-window variant: each window has its own input vector.
    pub fn matvec_windows_multi(&self, name: &str, xs: &[Vec<f32>], windows: &[(usize, usize)]) -> Result<Vec<Vec<f32>>> {
        let t = self.t(name)?;
        let cols = t.dims[0] as usize;
        let rb = quant::nbytes(t.dtype, cols)?;
        let data = self.g.tensor_bytes(t)?;
        let dtype = t.dtype;
        let bs = quant::block_size(dtype).unwrap_or(1).max(1);
        let acts: Vec<Option<quant::Q8Act>> = xs
            .iter()
            .map(|x| {
                if quant::has_int_path(dtype) && x.len() % 32 == 0 {
                    Some(quant::quantize_act(x))
                } else {
                    None
                }
            })
            .collect();
        let jobs: Vec<(usize, usize, usize)> = windows
            .iter()
            .enumerate()
            .flat_map(|(wi, &(row0, rows))| (0..rows).map(move |r| (wi, row0 + r, r)))
            .collect();
        let mut outs: Vec<Vec<f32>> = windows.iter().map(|&(_, rows)| vec![0f32; rows]).collect();
        let results: Vec<(usize, usize, f32)> = jobs
            .into_par_iter()
            .map_init(
                || vec![0f32; bs],
                |buf, (wi, rabs, rrel)| {
                    let x = &xs[wi];
                    let row = &data[rabs * rb..(rabs + 1) * rb];
                    let v = match &acts[wi] {
                        Some(act) => quant::dot_q8(dtype, row, act),
                        None => quant::dot_buf(dtype, row, x, buf),
                    };
                    v.map(|v| (wi, rrel, v))
                },
            )
            .collect::<Result<Vec<_>>>()
            .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
        for (wi, rrel, v) in results {
            outs[wi][rrel] = v;
        }
        Ok(outs)
    }

    pub fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let t = self.t(name)?;
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        self.matvec_rows(name, x, 0, rows)
    }

    pub fn vec_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.t(name)?;
        self.g.tensor_f32(t)
    }

    pub fn embedding_row(&self, tok: u32, n_embd: usize) -> Result<Vec<f32>> {
        let t = self.t("token_embd.weight")?;
        let cols = t.dims[0] as usize;
        if cols != n_embd {
            bail!("embedding cols {cols} != n_embd {n_embd}");
        }
        let rb = quant::nbytes(t.dtype, cols)?;
        let data = self.g.tensor_bytes(t)?;
        let row = &data[tok as usize * rb..(tok as usize + 1) * rb];
        let mut out = vec![0f32; n_embd];
        quant::dequant(t.dtype, row, &mut out)?;
        Ok(out)
    }
}

pub static ROUTE_HIST: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<(usize, usize), u64>>> =
    std::sync::OnceLock::new();

/// Seed the routing histogram from a previously saved CSV ("layer,expert,count"
/// lines) so this run's statistics accumulate on top of earlier runs — the
/// popularity cache learns continuously instead of resetting per process.
pub fn route_hist_preload(path: &std::path::Path) {
    let Ok(txt) = std::fs::read_to_string(path) else { return };
    let m = ROUTE_HIST.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(mut h) = m.lock() {
        for ln in txt.lines() {
            let mut it = ln.split(',');
            if let (Some(l), Some(e), Some(c)) = (it.next(), it.next(), it.next()) {
                if let (Ok(l), Ok(e), Ok(c)) = (l.trim().parse::<usize>(), e.trim().parse::<usize>(), c.trim().parse::<u64>()) {
                    *h.entry((l, e)).or_insert(0) += c;
                }
            }
        }
    }
}

pub fn route_hist_dump() {
    // csv export for placement files — independent of stderr stats
    if let Some(path) = std::env::var_os("TENSORHIVE_M5_ROUTE_OUT") {
        if let Some(m) = ROUTE_HIST.get() {
            if let Ok(h) = m.lock() {
                let mut s = String::new();
                for ((l, e), c) in h.iter() {
                    s.push_str(&format!("{l},{e},{c}
"));
                }
                let _ = std::fs::write(&path, s);
            }
        }
    }
    if std::env::var_os("TENSORHIVE_M5_ROUTE_STATS").is_none() {
        return;
    }
    if let Some(m) = ROUTE_HIST.get() {
        if let Ok(h) = m.lock() {
            let mut per_layer: std::collections::BTreeMap<usize, Vec<(usize, u64)>> = std::collections::BTreeMap::new();
            for ((l, e), c) in h.iter() {
                per_layer.entry(*l).or_default().push((*e, *c));
            }
            for (l, mut v) in per_layer {
                v.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
                let total: u64 = v.iter().map(|(_, c)| c).sum();
                let top10: u64 = v.iter().take(10).map(|(_, c)| c).sum();
                eprintln!(
                    "[route] layer {l}: {} visits, {} distinct, top10 cover {:.1}%, top5 ids {:?}",
                    total,
                    v.len(),
                    top10 as f64 * 100.0 / total.max(1) as f64,
                    v.iter().take(5).map(|(e, _)| *e).collect::<Vec<_>>()
                );
            }
        }
    }
}

pub static T_GDP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_ATTN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_MOE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_MOE_ROUTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_DEV_MIX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_DEV_FFN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_DEV_ROUTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_DEV_CHAIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_DEV_HEAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_DEV_SYNCWAIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_MOE_EXPERTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_DENSE_FFN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_HEAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static M5_HIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static M5_MISS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn prof_dump() {
    use std::sync::atomic::Ordering;
    let steps = T_STEPS.load(Ordering::Relaxed).max(1);
    let f = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e6 / steps as f64;
    eprintln!(
        "[m5prof] per-step ms: gdp {:.2} attn {:.2} moe {:.2} (router {:.2} experts {:.2}) denseffn {:.2} head {:.2}",
        f(&T_GDP), f(&T_ATTN), f(&T_MOE), f(&T_MOE_ROUTER), f(&T_MOE_EXPERTS), f(&T_DENSE_FFN), f(&T_HEAD)
    );
    eprintln!(
        "[m5dev] per-step ms: syncwait {:.2} chain {:.2} headsync {:.2}",
        f(&T_DEV_SYNCWAIT), f(&T_DEV_CHAIN), f(&T_DEV_HEAD)
    );
    let hit = M5_HIT.load(Ordering::Relaxed) as f64;
    let miss = M5_MISS.load(Ordering::Relaxed) as f64;
    eprintln!("[m5exp] hit rate {:.1}% ({} hits {} misses, {:.1} misses/token)",
        hit * 100.0 / (hit + miss).max(1.0), hit as u64, miss as u64, miss / steps as f64);
}

// ---------- scalar helpers (match reference exactly) ----------

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn logsigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        -(-x).exp().ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

fn rmsnorm(x: &[f32], g: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(g).map(|(v, w)| v * inv * w).collect()
}

fn rmsnorm_into(x: &[f32], g: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * g[i];
    }
}

fn layernorm(x: &[f32], g: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mean: f32 = x.iter().sum::<f32>() / n as f32;
    let var: f32 = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .zip(g.iter().zip(b.iter()))
        .map(|(v, (gw, bw))| (v - mean) * inv * gw + bw)
        .collect()
}

fn sqrelu(x: &[f32], clamp_scale: f32) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let v = if clamp_scale > 0.0 {
                clamp_scale * (v / clamp_scale).tanh()
            } else {
                v
            };
            if v > 0.0 {
                v * v
            } else {
                0.0
            }
        })
        .collect()
}

// ---------- per-block recurrent state ----------

struct GdpState {
    s: Vec<f32>,      // v_heads * (qk_dim * v_dim), head-major
    q_hist: Vec<Vec<f32>>,
    k_hist: Vec<Vec<f32>>,
    v_hist: Vec<Vec<f32>>,
}

struct AttnState {
    k: Vec<f32>,      // pos * head_dim (MQA single kv head)
    v: Vec<f32>,
    idx_k: Vec<f32>,  // pos * dsa_dim
    n_pos: usize,
}

/// GPU expert-compute scratch: per-layer upload of missing expert slices
/// into rolling device memory, device-side sqrelu/accumulate chain.
/// Activation roundtrips: latent up once, routed_acc down once per layer.
/// Effective mistral5 GPU switches (T1-07): the fast configuration is the
/// default, computed at read time — no process-env mutation at startup.
/// `TENSORHIVE_M5_NOGPU=1` opts out of every device path; the individual
/// flags follow the env_bool contract (`=0` disables explicitly, unlike the
/// historical presence checks).
pub fn m5_dev_enabled() -> bool {
    !crate::envcfg::env_bool("TENSORHIVE_M5_NOGPU", false)
        && crate::envcfg::env_bool("TENSORHIVE_M5_DEV", true)
}

pub fn m5_devfull_enabled() -> bool {
    !crate::envcfg::env_bool("TENSORHIVE_M5_NOGPU", false)
        && crate::envcfg::env_bool("TENSORHIVE_M5_DEVFULL", true)
}

pub fn m5_gpuexp_enabled() -> bool {
    !crate::envcfg::env_bool("TENSORHIVE_M5_NOGPU", false)
        && crate::envcfg::env_bool("TENSORHIVE_M5_GPUEXP", false)
}

/// VRAM budget cap for resident experts (MB). The free-VRAM floor probe
/// dominates placement, so the generous default is correct on any machine —
/// matches the value the deleted startup mutation used to write.
pub fn m5_vram_exp_mb() -> usize {
    std::env::var("TENSORHIVE_M5_VRAM_EXP_MB")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(24000)
}

/// GPU expert cache slots — sized in tensor rows, not bytes. Sixteen covers
/// the densest routing bursts measured on the reference traces; override for
/// experiments.
pub fn m5_expert_slots() -> usize {
    std::env::var("TENSORHIVE_M5_EXP_SLOTS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(16)
}

pub struct M5ExpertGpu {
    pub cuda: std::sync::Arc<crate::cuda::Cuda>,
    pub x_dev: crate::cuda::DevBuf,   // latent input 768 f32
    pub h_dev: crate::cuda::DevBuf,   // sqrelu intermediates: 16 experts * 4096 f32
    pub y_dev: crate::cuda::DevBuf,   // down outputs: 16 * 768 f32
    pub wgt_dev: crate::cuda::DevBuf, // expert weights 16 f32
    pub up_scratch: crate::cuda::DevBuf,  // 16 combined slots: up then dn adjacent
    pub dn_scratch: crate::cuda::DevBuf,  // legacy, unused in fused path
    pub ptrs_dev: crate::cuda::DevBuf,    // device pointer table, 16 entries
    pub up_bytes: usize,
    pub dn_bytes: usize,
    pub pinned: Vec<*mut std::ffi::c_void>,  // pinned staging slots, one per expert slot
    pub pinned_bytes: usize,
    pub upload_stream: *mut std::ffi::c_void,
    // static VRAM residency: (layer, expert) -> device pointer into slab.
    // up and down slices of one expert are placed adjacently.
    pub resident: std::collections::HashMap<(usize, usize), (*mut std::ffi::c_void, *mut std::ffi::c_void)>,
    pub slab: Option<crate::cuda::DevBuf>,
    pub slabs: Vec<crate::cuda::DevBuf>,
}

impl M5ExpertGpu {
    pub fn new(cuda: std::sync::Arc<crate::cuda::Cuda>, n_exp_slot: usize, fe: usize, ld: usize, up_bytes: usize, dn_bytes: usize) -> Option<Self> {
        Some(Self {
            x_dev: cuda.alloc_buf(ld * 4)?,
            h_dev: cuda.alloc_buf(n_exp_slot * fe * 4)?,
            y_dev: cuda.alloc_buf(n_exp_slot * ld * 4)?,
            wgt_dev: cuda.alloc_buf(n_exp_slot * 4)?,
            up_scratch: cuda.alloc_buf(n_exp_slot * (up_bytes + dn_bytes))?,
            dn_scratch: cuda.alloc_buf(16)?,
            ptrs_dev: cuda.alloc_buf(n_exp_slot * 8)?,
            up_bytes,
            dn_bytes,
            slabs: Vec::new(),
            pinned: Vec::new(),
            pinned_bytes: 0,
            upload_stream: std::ptr::null_mut(),
            cuda,
            resident: std::collections::HashMap::new(),
            slab: None,
        })
    }
}

impl M5ExpertGpu {
    /// Statically place expert slices in one big VRAM slab until the byte
    /// budget is exhausted. Round-robin across MoE layers so every layer
    /// gets a fair share of residency. Returns (bytes_placed, experts_placed).
    pub fn place_residents(
        &mut self,
        w: &M5Weights,
        moe_layers: &[usize],
        n_expert: usize,
        fe: usize,
        ld: usize,
        budget: usize,
    ) -> (usize, usize) {
        let pair_bytes = self.up_bytes + self.dn_bytes;
        if pair_bytes == 0 || budget < pair_bytes {
            return (0, 0);
        }
        // dynamic floor: never consume VRAM needed for the dense working set
        
// (weights upload lazily during the first forward pass) — reserve
        // floor bytes, env-tunable.
        let reserve_mb: usize = std::env::var("TENSORHIVE_M5_VRAM_RESERVE_MB")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(2500);
        let free = self.cuda.free_vram_bytes();
        let avail = free.saturating_sub(reserve_mb * 1024 * 1024);
        let eff_budget = budget.min(avail);
        eprintln!("[m5exp] placement: free {:.1} GB reserve {} MB -> budget {:.1} GB",
            free as f64 / 1e9, reserve_mb, eff_budget as f64 / 1e9);
        if eff_budget < pair_bytes {
            return (0, 0);
        }
        let max_pairs = eff_budget / pair_bytes;
        // segmented slab: WDDM fragments the address space once the dense
        // weights are resident, so a single multi-GB contiguous allocation
        // fails even with gigabytes free. Allocate ~512MB segments up front,
        // stop gracefully at the first failed segment.
        let seg_mb: usize = std::env::var("TENSORHIVE_M5_SEG_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        let seg_pairs = (seg_mb * 1024 * 1024usize / pair_bytes).max(1);
        let n_segs = max_pairs.div_ceil(seg_pairs);
        let mut segs: Vec<crate::cuda::DevBuf> = Vec::new();
        let mut cap_pairs = 0usize;
        for _ in 0..n_segs {
            let pairs = seg_pairs.min(max_pairs - cap_pairs);
            if pairs == 0 {
                break;
            }
            match self.cuda.alloc_buf(pairs * pair_bytes) {
                Some(s) => {
                    cap_pairs += pairs;
                    segs.push(s);
                }
                None => break,
            }
        }
        if cap_pairs == 0 {
            return (0, 0);
        }
        // slot arithmetic: pair index -> (segment, byte offset inside)
        let slot_ptr = |segs: &[crate::cuda::DevBuf], idx: usize| -> (*mut std::ffi::c_void, *mut std::ffi::c_void, usize) {
            let seg = idx / seg_pairs;
            let within = idx % seg_pairs;
            let off = within * pair_bytes;
            let base = unsafe { (segs[seg].ptr() as *mut u8).add(off) } as *mut std::ffi::c_void;
            (base, unsafe { (base as *mut u8).add(0) } as *mut std::ffi::c_void, off)
        };
        let _ = slot_ptr;
        let mut placed = 0usize;
        let mut layer_iter_state: Vec<usize> = vec![0; moe_layers.len()];
        // optional popularity-driven order: lines "layer,expert,count" sorted
        // by count desc — greedy frequency placement. Falls back to round robin.
        let mut pop_order: Vec<(usize, usize)> = Vec::new();
        if let Some(path) = std::env::var_os("TENSORHIVE_M5_PLACE_FILE") {
            if let Ok(txt) = std::fs::read_to_string(&path) {
                let mut rows: Vec<(usize, usize, u64)> = txt
                    .lines()
                    .filter_map(|ln| {
                        let mut it = ln.split(',');
                        Some((
                            it.next()?.trim().parse().ok()?,
                            it.next()?.trim().parse().ok()?,
                            it.next()?.trim().parse().ok()?,
                        ))
                    })
                    .collect();
                rows.sort_by_key(|r| std::cmp::Reverse(r.2));
                pop_order = rows.into_iter().map(|(l, e, _)| (l, e)).collect();
                eprintln!("[m5exp] popularity placement: {} entries", pop_order.len());
            }
        }
        if !pop_order.is_empty() {
            // frequency order — place until budget exhausted
            for (il, e) in pop_order.iter().copied() {
                if placed >= cap_pairs {
                    break;
                }
                let up_name = format!("blk.{il}.ffn_up_exps.weight");
                let dn_name = format!("blk.{il}.ffn_down_exps.weight");
                let (up_t, dn_t) = match (w.t(&up_name), w.t(&dn_name)) {
                    (Ok(a), Ok(b)) => (a, b),
                    _ => continue,
                };
                let up_cols = up_t.dims[0] as usize;
                let dn_cols = dn_t.dims[0] as usize;
                let (up_rb, dn_rb) = match (quant::nbytes(up_t.dtype, up_cols), quant::nbytes(dn_t.dtype, dn_cols)) {
                    (Ok(a), Ok(b)) => (a, b),
                    _ => continue,
                };
                let (up_data, dn_data) = match (w.g.tensor_bytes(up_t), w.g.tensor_bytes(dn_t)) {
                    (Ok(a), Ok(b)) => (a, b),
                    _ => continue,
                };
                let up_off = e * fe * up_rb;
                let dn_off = e * ld * dn_rb;
                if up_off + self.up_bytes > up_data.len() || dn_off + self.dn_bytes > dn_data.len() {
                    continue;
                }
                let pair_idx = placed;
                let seg = pair_idx / seg_pairs;
                let within = pair_idx % seg_pairs;
                let soff = within * pair_bytes;
                let up_dst = unsafe { (segs[seg].ptr() as *mut u8).add(soff) } as *mut std::ffi::c_void;
                let dn_dst = unsafe { (segs[seg].ptr() as *mut u8).add(soff + self.up_bytes) } as *mut std::ffi::c_void;
                self.resident.insert((il, e), (up_dst, dn_dst));
                placed += 1;
            }
            // skip the round-robin phase — jump straight to parallel upload
            let bytes = placed * pair_bytes;
            let jobs: Vec<((usize, usize), (*mut std::ffi::c_void, *mut std::ffi::c_void))> =
                self.resident.iter().map(|(k, v)| (*k, *v)).collect();
            #[derive(Clone, Copy)]
            struct SendPtr2(*mut std::ffi::c_void);
            unsafe impl Send for SendPtr2 {}
            unsafe impl Sync for SendPtr2 {}
            let n_fail = std::sync::atomic::AtomicUsize::new(0);
            use rayon::prelude::*;
            let par_jobs: Vec<(usize, usize, SendPtr2, SendPtr2)> = jobs
                .iter()
                .map(|((il, e), (up_dst, dn_dst))| (*il, *e, SendPtr2(*up_dst), SendPtr2(*dn_dst)))
                .collect();
            par_jobs.par_iter().for_each(|(il, e, up_dst, dn_dst)| {
                let up_name = format!("blk.{il}.ffn_up_exps.weight");
                let dn_name = format!("blk.{il}.ffn_down_exps.weight");
                let (up_t, dn_t) = match (w.t(&up_name), w.t(&dn_name)) {
                    (Ok(a), Ok(b)) => (a, b),
                    _ => { n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed); return; }
                };
                let up_cols = up_t.dims[0] as usize;
                let dn_cols = dn_t.dims[0] as usize;
                let (up_rb, dn_rb) = match (quant::nbytes(up_t.dtype, up_cols), quant::nbytes(dn_t.dtype, dn_cols)) {
                    (Ok(a), Ok(b)) => (a, b),
                    _ => { n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed); return; }
                };
                let up_data = match w.g.tensor_bytes(up_t) { Ok(d) => d, Err(_) => { n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed); return; } };
                let dn_data = match w.g.tensor_bytes(dn_t) { Ok(d) => d, Err(_) => { n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed); return; } };
                let up_off = e * fe * up_rb;
                let dn_off = e * ld * dn_rb;
                if up_off + self.up_bytes > up_data.len() || dn_off + self.dn_bytes > dn_data.len() {
                    n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                if !self.cuda.upload_bytes_raw(up_dst.0, &up_data[up_off..up_off + self.up_bytes]) {
                    n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                if !self.cuda.upload_bytes_raw(dn_dst.0, &dn_data[dn_off..dn_off + self.dn_bytes]) {
                    n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            });
            let fails = n_fail.load(std::sync::atomic::Ordering::Relaxed);
            if fails > 0 {
                eprintln!("[m5exp] WARNING: {fails} popularity uploads failed");
            }
            if bytes > 0 {
                self.slabs = segs;
            }
            return (bytes, placed);
        }
        'outer: loop {
            let mut progressed = false;
            for (li, &il) in moe_layers.iter().enumerate() {
                let e = layer_iter_state[li];
                if e >= n_expert {
                    continue;
                }
                progressed = true;
                // fetch slice info
                let up_name = format!("blk.{il}.ffn_up_exps.weight");
                let dn_name = format!("blk.{il}.ffn_down_exps.weight");
                let (up_t, dn_t) = match (w.t(&up_name), w.t(&dn_name)) {
                    (Ok(a), Ok(b)) => (a, b),
                    _ => continue,
                };
                let up_cols = up_t.dims[0] as usize;
                let dn_cols = dn_t.dims[0] as usize;
                let (up_rb, dn_rb) = match (quant::nbytes(up_t.dtype, up_cols), quant::nbytes(dn_t.dtype, dn_cols)) {
                    (Ok(a), Ok(b)) => (a, b),
                    _ => continue,
                };
                let (up_data, dn_data) = match (w.g.tensor_bytes(up_t), w.g.tensor_bytes(dn_t)) {
                    (Ok(a), Ok(b)) => (a, b),
                    _ => continue,
                };
                let up_off = e * fe * up_rb;
                let dn_off = e * ld * dn_rb;
                if up_off + self.up_bytes > up_data.len() || dn_off + self.dn_bytes > dn_data.len() {
                    layer_iter_state[li] = n_expert;
                    continue;
                }
                let pair_idx = placed;
                let seg = pair_idx / seg_pairs;
                let within = pair_idx % seg_pairs;
                let soff = within * pair_bytes;
                let up_dst = unsafe { (segs[seg].ptr() as *mut u8).add(soff) } as *mut std::ffi::c_void;
                let dn_dst = unsafe { (segs[seg].ptr() as *mut u8).add(soff + self.up_bytes) } as *mut std::ffi::c_void;
                self.resident.insert((il, e), (up_dst, dn_dst));
                placed += 1;
                layer_iter_state[li] += 1;
                if placed >= cap_pairs {
                    break 'outer;
                }
            }
            if !progressed {
                break;
            }
        }
        // parallel upload phase: all (layer, expert) pairs recorded above.
        // Each memcpy targets disjoint slab memory; the driver copy engine
        // aggregates parallel HtoD submissions far better than serial ones.
        let jobs: Vec<((usize, usize), (*mut std::ffi::c_void, *mut std::ffi::c_void))> =
            self.resident.iter().map(|(k, v)| (*k, *v)).collect();
        #[derive(Clone, Copy)]
        struct SendPtr(*mut std::ffi::c_void);
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}
        let par_jobs: Vec<(usize, usize, SendPtr, SendPtr, usize, usize, usize, usize)> = jobs
            .iter()
            .filter_map(|((il, e), (up_dst, dn_dst))| {
                let up_name = format!("blk.{il}.ffn_up_exps.weight");
                let dn_name = format!("blk.{il}.ffn_down_exps.weight");
                let up_t = w.t(&up_name).ok()?;
                let dn_t = w.t(&dn_name).ok()?;
                let up_cols = up_t.dims[0] as usize;
                let dn_cols = dn_t.dims[0] as usize;
                let up_rb = quant::nbytes(up_t.dtype, up_cols).ok()?;
                let dn_rb = quant::nbytes(dn_t.dtype, dn_cols).ok()?;
                Some((*il, *e, SendPtr(*up_dst), SendPtr(*dn_dst), up_rb, dn_rb, up_cols, dn_cols))
            })
            .collect();
        let up_datas: Vec<(usize, usize, usize)> = par_jobs
            .iter()
            .map(|(il, _, _, _, up_rb, dn_rb, _, _)| (*il, *up_rb, *dn_rb))
            .collect();
        let _ = up_datas;
        let n_fail = std::sync::atomic::AtomicUsize::new(0);
        use rayon::prelude::*;
        par_jobs.par_iter().for_each(|(il, e, up_dst, dn_dst, up_rb, dn_rb, _up_cols, _dn_cols)| {
            let up_name = format!("blk.{il}.ffn_up_exps.weight");
            let dn_name = format!("blk.{il}.ffn_down_exps.weight");
            let up_t = match w.t(&up_name) { Ok(t) => t, Err(_) => { n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed); return; } };
            let dn_t = match w.t(&dn_name) { Ok(t) => t, Err(_) => { n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed); return; } };
            let up_data = match w.g.tensor_bytes(up_t) { Ok(d) => d, Err(_) => { n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed); return; } };
            let dn_data = match w.g.tensor_bytes(dn_t) { Ok(d) => d, Err(_) => { n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed); return; } };
            let up_off = e * fe * up_rb;
            let dn_off = e * ld * dn_rb;
            if up_off + self.up_bytes > up_data.len() || dn_off + self.dn_bytes > dn_data.len() {
                n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            if !self.cuda.upload_bytes_raw(up_dst.0, &up_data[up_off..up_off + self.up_bytes]) {
                n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            if !self.cuda.upload_bytes_raw(dn_dst.0, &dn_data[dn_off..dn_off + self.dn_bytes]) {
                n_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        });
        let fails = n_fail.load(std::sync::atomic::Ordering::Relaxed);
        if fails > 0 {
            eprintln!("[m5exp] WARNING: {fails} expert slice uploads failed");
        }
        let bytes = placed * pair_bytes;
        if bytes > 0 {
            self.slabs = segs;
        }
        (bytes, placed)
    }
}

pub struct M5Ctx {
    pub cfg: M5Config,
    gdp: Vec<Option<GdpState>>,
    attn: Vec<Option<AttnState>>,
    // weight cache for tiny fp32 vectors read every step
    wcache: std::collections::HashMap<String, Vec<f32>>,
    pub exgpu: Option<M5ExpertGpu>,
    pub dev: Option<crate::m5dev::M5Dev>,
}

impl M5Ctx {
    pub fn new(cfg: M5Config) -> Self {
        let mut gdp = Vec::with_capacity(cfg.n_layer);
        let mut attn = Vec::with_capacity(cfg.n_layer);
        for b in &cfg.blocks {
            match b.mixer {
                Mixer::Gdp => {
                    let qk = cfg.qk_heads * cfg.qk_dim;
                    let vd = cfg.v_heads * cfg.v_dim;
                    gdp.push(Some(GdpState {
                        s: vec![0.0; cfg.v_heads * cfg.qk_dim * cfg.v_dim],
                        q_hist: vec![vec![0.0; qk]; cfg.conv_kernel - 1],
                        k_hist: vec![vec![0.0; cfg.n_householder * qk]; cfg.conv_kernel - 1],
                        v_hist: vec![vec![0.0; cfg.n_householder * vd]; cfg.conv_kernel - 1],
                    }));
                    attn.push(None);
                }
                Mixer::Attn => {
                    gdp.push(None);
                    attn.push(Some(AttnState {
                        k: Vec::new(),
                        v: Vec::new(),
                        idx_k: Vec::new(),
                        n_pos: 0,
                    }));
                }
                Mixer::None => {
                    gdp.push(None);
                    attn.push(None);
                }
            }
        }
        Self {
            cfg,
            gdp,
            attn,
            wcache: std::collections::HashMap::new(),
            exgpu: None,
            dev: None,
        }
    }

    fn wvec(&mut self, w: &M5Weights, name: &str) -> Result<Vec<f32>> {
        if let Some(v) = self.wcache.get(name) {
            return Ok(v.clone());
        }
        let v = w.vec_f32(name)?;
        self.wcache.insert(name.to_string(), v.clone());
        Ok(v)
    }

    fn conv_step(hist: &mut Vec<Vec<f32>>, x: &[f32], cw: &[f32], ck: usize) -> Vec<f32> {
        let c_dim = x.len();
        let mut seq: Vec<&[f32]> = hist.iter().map(|h| h.as_slice()).collect();
        seq.push(x);
        // Short history (a fresh or reset conv state) is not a panic: the
        // missing oldest taps are mathematically zeros, which is exactly what
        // a zero-initialized state would have contributed. Padding here also
        // removes the nhist-1 subtraction underflow the shift below had.
        let zeros = vec![0f32; c_dim];
        while seq.len() < ck {
            seq.insert(0, zeros.as_slice());
        }
        let mut out = vec![0f32; c_dim];
        for c in 0..c_dim {
            let cb = c * ck;
            let mut s = 0f32;
            for t in 0..ck {
                s += cw[cb + t] * seq[t][c];
            }
            out[c] = silu(s);
        }
        // shift history: drop oldest, append x. nhist==0 is not a valid
        // conv state (the shift-and-append below would underflow); guard it
        // explicitly instead of panicking on subtraction overflow.
        let nhist = hist.len();
        if nhist == 0 {
            hist.push(x.to_vec());
            return out;
        }
        for i in 0..nhist - 1 {
            hist[i] = hist[i + 1].clone();
        }
        hist[nhist - 1] = x.to_vec();
        out
    }

    fn wr_read(r: &[Vec<f32>], logits: &[f32]) -> Vec<f32> {
        let e = r[0].len();
        let ws: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
        let mut out = vec![0f32; e];
        for (k, rk) in r.iter().enumerate() {
            let wk = ws[k];
            for d in 0..e {
                out[d] += wk * rk[d];
            }
        }
        out
    }

    fn wr_write(r: &mut [Vec<f32>], u: &[f32], write_l: &[f32], retain_l: &[f32], max_forget: f32) {
        for k in 0..r.len() {
            let gamma = 1.0 - max_forget * sigmoid(-retain_l[k]);
            let wr = 2.0 * sigmoid(write_l[k]);
            for d in 0..u.len() {
                r[k][d] = gamma * r[k][d] + wr * u[d];
            }
        }
    }

    /// One decode step for a single token embedding at position pos.
    /// Returns logits over vocab.
    pub fn forward_step(&mut self, w: &M5Weights, emb: &[f32], pos: usize) -> Result<Vec<f32>> {
        let cfg = self.cfg.clone();
        let e_dim = cfg.n_embd;
        let eps = cfg.eps;
        let wr_n = cfg.wide_residual;
        let mut r: Vec<Vec<f32>> = (0..wr_n).map(|_| emb.to_vec()).collect();

        for il in 0..cfg.n_layer {
            let blk = cfg.blocks[il];
            let r_block_in: Vec<Vec<f32>> = r.iter().map(|s| s.clone()).collect();

            // ---- mixer ----
            if blk.mixer != Mixer::None {
                let read_w = self.wvec(w, &format!("blk.{il}.attn_read.weight"))?;
                let norm_w = self.wvec(w, &format!("blk.{il}.attn_norm.weight"))?;
                let x = rmsnorm(&Self::wr_read(&r, &read_w), &norm_w, eps);
                let t_mix = std::time::Instant::now();
                let u = match blk.mixer {
                    Mixer::Attn => self.attn_step(w, il, &x, pos)?,
                    Mixer::Gdp => self.gdp_step(w, il, &x)?,
                    Mixer::None => unreachable!(),
                };
                let el = t_mix.elapsed().as_nanos() as u64;
                match blk.mixer {
                    Mixer::Attn => &T_ATTN,
                    Mixer::Gdp => &T_GDP,
                    Mixer::None => unreachable!(),
                }
                .fetch_add(el, std::sync::atomic::Ordering::Relaxed);
                let write_w = self.wvec(w, &format!("blk.{il}.attn_write.weight"))?;
                let retain_w = self.wvec(w, &format!("blk.{il}.attn_retain.weight"))?;
                Self::wr_write(&mut r, &u, &write_w, &retain_w, cfg.wr_max_forget);
            }

            // ---- ffn ----
            match blk.ffn {
                FfnKind::Dense => {
                    let t_df = std::time::Instant::now();
                    let read_w = self.wvec(w, &format!("blk.{il}.ffn_read.weight"))?;
                    let norm_w = self.wvec(w, &format!("blk.{il}.ffn_norm.weight"))?;
                    let fx = rmsnorm(&Self::wr_read(&r, &read_w), &norm_w, eps);
                    let h1 = sqrelu(&w.matvec_auto(&format!("blk.{il}.ffn_up.weight"), &fx)?, cfg.sqrelu_clamp);
                    let fu = w.matvec_auto(&format!("blk.{il}.ffn_down.weight"), &h1)?;
                    let write_w = self.wvec(w, &format!("blk.{il}.ffn_write.weight"))?;
                    let retain_w = self.wvec(w, &format!("blk.{il}.ffn_retain.weight"))?;
                    Self::wr_write(&mut r, &fu, &write_w, &retain_w, cfg.wr_max_forget);
                    T_DENSE_FFN.fetch_add(t_df.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                FfnKind::Moe => {
                    let t_moe = std::time::Instant::now();
                    let fu = self.moe_step(w, il, &r_block_in, &r)?;
                    T_MOE.fetch_add(t_moe.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    let write_w = self.wvec(w, &format!("blk.{il}.ffn_write.weight"))?;
                    let retain_w = self.wvec(w, &format!("blk.{il}.ffn_retain.weight"))?;
                    Self::wr_write(&mut r, &fu, &write_w, &retain_w, cfg.wr_max_forget);
                }
                FfnKind::None => {}
            }
        }

        let final_read = self.wvec(w, "output_wide_read.weight")?;
        let final_norm = self.wvec(w, "output_norm.weight")?;
        let fx = rmsnorm(&Self::wr_read(&r, &final_read), &final_norm, eps);
        let t_head = std::time::Instant::now();
        let logits = w.matvec_auto("output.weight", &fx)?;
        T_HEAD.fetch_add(t_head.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        T_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _ = e_dim;
        Ok(logits)
    }

    /// Device-resident GDP sublayer with host glue at the boundary:
    /// uploads x, runs the whole sublayer on device, downloads the output.
    fn gdp_step_dev(&mut self, w: &M5Weights, il: usize, x: &[f32]) -> Option<Vec<f32>> {
        // ensure dev state exists and weights/ctx are compatible
        let dev = self.dev.as_ref()?;
        let e = x.len();
        let xbuf = dev.cu.alloc_buf(e * 4)?;
        let obuf = dev.cu.alloc_buf(e * 4)?;
        if !dev.cu.upload(&xbuf, x) {
            return None;
        }
        if !dev.gdp_layer(w, il, xbuf.ptr(), obuf.ptr()) {
            return None;
        }
        dev.cu.sync_dev();
        let mut out = vec![0f32; e];
        if !dev.cu.download(&obuf, &mut out) {
            return None;
        }
        Some(out)
    }

    /// Device-resident attention sublayer with host glue at the boundary.
    fn attn_step_dev(&mut self, w: &M5Weights, il: usize, x: &[f32], pos: usize) -> Option<Vec<f32>> {
        let dev = self.dev.as_ref()?;
        let e = x.len();
        if pos >= 8192 {
            return None;
        }
        let xbuf = dev.cu.alloc_buf(e * 4)?;
        let obuf = dev.cu.alloc_buf(e * 4)?;
        if !dev.cu.upload(&xbuf, x) {
            return None;
        }
        if !dev.attn_layer(w, il, xbuf.ptr(), obuf.ptr(), pos) {
            return None;
        }
        dev.cu.sync_dev();
        let mut out = vec![0f32; e];
        if !dev.cu.download(&obuf, &mut out) {
            return None;
        }
        Some(out)
    }


    /// Fully device-resident decode step: embeddings in, logits out, with host
    /// intervention only for MoE router selection (data-dependent) and expert
    /// miss uploads. Returns None when unavailable — caller falls back.
    pub fn forward_step_dev(&mut self, w: &M5Weights, emb: &[f32], pos: usize) -> Option<Vec<f32>> {
        let cfg = self.cfg.clone();
        let Self { dev: dev_opt, exgpu: eg_opt, wcache, .. } = self;
        let devr = dev_opt.as_ref()?;
        let e = cfg.n_embd;
        let cu = devr.cu.clone();
        // init streams: r_k = emb for all k
        let emb_bytes: Vec<u8> = emb.iter().flat_map(|v| v.to_ne_bytes()).collect();
        for k in 0..devr.wr_k {
            let dst = unsafe { (devr.r_streams.ptr() as *mut u8).add(k * e * 4) } as *mut std::ffi::c_void;
            if !cu.upload_bytes_raw(dst, &emb_bytes) {
                return None;
            }
        }
        for il in 0..cfg.n_layer {
            let blk = cfg.blocks[il];
            let glue = devr.glue.get(il).and_then(|g| g.as_ref())?;
            let is_moe = blk.ffn == FfnKind::Moe;
            // MoE hoist: rx/router/latent depend only on block-in streams
            if is_moe {
                let sc_read = glue.moe_sc_read.as_ref()?;
                let sc_norm = glue.moe_sc_norm.as_ref()?;
                if !devr.wr_mix_norm(sc_read, sc_norm, &devr.rx_buf) {
                    return None;
                }
                if !devr.gemv_w(w, &format!("blk.{il}.ffn_gate_inp.weight"), devr.rx_buf.ptr(), devr.router_buf.ptr()) {
                    return None;
                }
                if !devr.gemv_w(w, &format!("blk.{il}.moe_down_proj.weight"), devr.rx_buf.ptr(), devr.latent_buf.ptr()) {
                    return None;
                }
            }
            if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] il{il} pre-mixer ok"); }
            // mixer
            if blk.mixer != Mixer::None {
                let mix_read = glue.mix_read.as_ref()?;
                let mix_norm = glue.mix_norm.as_ref()?;
                if !devr.wr_mix_norm(mix_read, mix_norm, &devr.x_buf) {
                    return None;
                }
                let ok = match blk.mixer {
                    Mixer::Gdp => devr.gdp_layer(w, il, devr.x_buf.ptr(), devr.u_buf.ptr()),
                    Mixer::Attn => devr.attn_layer(w, il, devr.x_buf.ptr(), devr.u_buf.ptr(), pos),
                    Mixer::None => false,
                };
                if !ok {
                    return None;
                }
                let mix_write = glue.mix_write.as_ref()?;
                let mix_retain = glue.mix_retain.as_ref()?;
                if !devr.wr_write(devr.u_buf.ptr(), mix_write, mix_retain) {
                    return None;
                }
            }
            if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] il{il} mixer done"); }
            // ffn
            match blk.ffn {
                FfnKind::Dense => {
                    if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] il{il} dense enter"); }
                    let fr = glue.ffn_read.as_ref()?;
                    let fnm = glue.ffn_norm.as_ref()?;
                    if !devr.wr_mix_norm(fr, fnm, &devr.x_buf) {
                        return None;
                    }
                    if !devr.gemv_w(w, &format!("blk.{il}.ffn_up.weight"), devr.x_buf.ptr(), devr.sh_h.ptr()) {
                        return None;
                    }
                    let up_t = w.t(&format!("blk.{il}.ffn_up.weight")).ok()?;
                    let up_rows: usize = up_t.dims[1..].iter().product::<u64>() as usize;
                    if !cu.launch_m5_sqrelu(devr.sh_h.ptr(), up_rows, cfg.sqrelu_clamp) {
                        return None;
                    }
                    if !devr.gemv_w(w, &format!("blk.{il}.ffn_down.weight"), devr.sh_h.ptr(), devr.fu_buf.ptr()) {
                        return None;
                    }
                    let fw = glue.ffn_write.as_ref()?;
                    let frt = glue.ffn_retain.as_ref()?;
                    if !devr.wr_write(devr.fu_buf.ptr(), fw, frt) {
                        return None;
                    }
                }
                FfnKind::Moe => {
                    // router select on host (sync) — gemvs long since enqueued
                    let ne = cfg.n_expert;
                    let t_sync = std::time::Instant::now();
                    cu.sync_dev();
                    T_DEV_SYNCWAIT.fetch_add(t_sync.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    let mut logits = vec![0f32; ne];
                    if !cu.download(&devr.router_buf, &mut logits) {
                        if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] il{il} router download FAIL"); }
                        return None;
                    }
                    if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] il{il} router downloaded"); }
                    let bname = format!("blk.{il}.ffn_exp_probs_b");
                    if !wcache.contains_key(&bname) {
                        let v = w.vec_f32(&bname).ok()?;
                        wcache.insert(bname.clone(), v);
                    }
                    let biases = match wcache.get(&bname) {
                        Some(v) => v,
                        None => {
                            if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] il{il} biases MISSING"); }
                            return None;
                        }
                    };
                    let mut sel: Vec<(f32, usize)> = (0..ne)
                        .map(|ei| {
                            let base = if cfg.bias_logit_space { logits[ei] } else { sigmoid(logits[ei]) };
                            (base + biases[ei], ei)
                        })
                        .collect();
                    sel.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    let topk = cfg.expert_used;
                    let ranked: Vec<usize> = sel[..topk].iter().map(|t| t.1).collect();
                    let lsigs: Vec<f32> = ranked.iter().map(|&ei| logsigmoid(logits[ei])).collect();
                    let m_ls = lsigs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = lsigs.iter().map(|v| (v - m_ls).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    let weights: Vec<f32> = exps.iter().map(|v| cfg.routed_scale * v / denom).collect();
                    if std::env::var_os("TENSORHIVE_M5_ROUTE_STATS").is_some() {
                        let mm = ROUTE_HIST.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
                        if let Ok(mut h) = mm.lock() {
                            for &e in ranked.iter() {
                                *h.entry((il, e)).or_insert(0) += 1;
                            }
                        }
                    }
                    if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] il{il} router done"); }
                    let up_name = format!("blk.{il}.ffn_up_exps.weight");
                    let dn_name = format!("blk.{il}.ffn_down_exps.weight");
                    let t_chain = std::time::Instant::now();
                    let ok_chain = match (dev_opt.as_ref(), eg_opt.as_ref()) {
                        (Some(dv), Some(egg)) => Self::moe_chain_dev_run(dv, egg, &cfg, il, w, &up_name, &dn_name, &ranked, &weights),
                        _ => false,
                    };
                    if !ok_chain {
                        return None;
                    }
                    T_DEV_CHAIN.fetch_add(t_chain.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    // routed post-processing on device: rmsnorm then up-proj
                    // straight into fu_buf (shared expert output added after)
                    let up_norm = glue.moe_up_norm.as_ref()?;
                    if !cu.rmsnorm_dev(&devr.routed_buf, up_norm, &devr.rx_buf, cfg.expert_latent, cfg.eps) {
                        return None;
                    }
                    if !devr.gemv_w(w, &format!("blk.{il}.moe_up_proj.weight"), devr.rx_buf.ptr(), devr.fu_buf.ptr()) {
                        return None;
                    }
                    if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] il{il} chain done"); }
                    // shared expert in full space
                    let fr = glue.ffn_read.as_ref()?;
                    let fnm = glue.ffn_norm.as_ref()?;
                    if !devr.wr_mix_norm(fr, fnm, &devr.sx_buf) {
                        return None;
                    }
                    if !devr.gemv_w(w, &format!("blk.{il}.ffn_up_shexp.weight"), devr.sx_buf.ptr(), devr.sh_h.ptr()) {
                        return None;
                    }
                    let sh_t = w.t(&format!("blk.{il}.ffn_up_shexp.weight")).ok()?;
                    let sh_rows: usize = sh_t.dims[1..].iter().product::<u64>() as usize;
                    if !cu.launch_m5_sqrelu(devr.sh_h.ptr(), sh_rows, cfg.sqrelu_clamp) {
                        return None;
                    }
                    if !devr.gemv_w(w, &format!("blk.{il}.ffn_down_shexp.weight"), devr.sh_h.ptr(), devr.sh_out.ptr()) {
                        return None;
                    }
                    if !cu.add_dev(&devr.fu_buf, &devr.sh_out, e) {
                        return None;
                    }
                    let fw = glue.ffn_write.as_ref()?;
                    let frt = glue.ffn_retain.as_ref()?;
                    if !devr.wr_write(devr.fu_buf.ptr(), fw, frt) {
                        return None;
                    }
                }
                FfnKind::None => {}
            }
        }
        if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] layers done"); }
        // head
        if !devr.wr_mix_norm(&devr.head_read, &devr.head_norm, &devr.x_buf) {
            if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] head wr_mix FAIL"); }
            return None;
        }
        if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] head mix ok"); }
        let out_t = w.t("output.weight").ok()?;
        let vocab_out: usize = out_t.dims[1..].iter().product::<u64>() as usize;
        if !devr.gemv_w(w, "output.weight", devr.x_buf.ptr(), devr.logits_buf.ptr()) {
            if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] head gemv FAIL"); }
            return None;
        }
        if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() { eprintln!("[devfull] head gemv ok"); }
        let t_hsync = std::time::Instant::now();
        cu.sync_dev();
        T_DEV_HEAD.fetch_add(t_hsync.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        T_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut logits = vec![0f32; vocab_out];
        if !cu.download(&devr.logits_buf, &mut logits) {
            return None;
        }
        Some(logits)
    }

    /// Device-native expert chain: latent already on device in dev.latent_buf,
    /// weighted sum written on device into dev.routed_buf. Handles residency,
    /// miss uploads and the two fused kernels.
    fn moe_chain_dev_run(dev: &crate::m5dev::M5Dev, eg: &M5ExpertGpu, cfg: &M5Config, il: usize, w: &M5Weights, up_name: &str, dn_name: &str, ranked: &[usize], weights: &[f32]) -> bool {
        let fe = cfg.expert_ff;
        let ld = cfg.expert_latent;
        let k = ranked.len();
        if k > 16 || k == 0 {
            return false;
        }
        let up_t = match w.t(up_name) {
            Ok(t) => t,
            Err(_) => return false,
        };
        let dn_t = match w.t(dn_name) {
            Ok(t) => t,
            Err(_) => return false,
        };
        if up_t.dtype != 10 || dn_t.dtype != 10 {
            return false;
        }
        let up_cols = up_t.dims[0] as usize;
        let dn_cols = dn_t.dims[0] as usize;
        let up_rb = match quant::nbytes(up_t.dtype, up_cols) {
            Ok(v) => v,
            Err(_) => return false,
        };
        let dn_rb = match quant::nbytes(dn_t.dtype, dn_cols) {
            Ok(v) => v,
            Err(_) => return false,
        };
        let up_data = match w.g.tensor_bytes(up_t) {
            Ok(d) => d,
            Err(_) => return false,
        };
        let dn_data = match w.g.tensor_bytes(dn_t) {
            Ok(d) => d,
            Err(_) => return false,
        };
        let cu = &eg.cuda;
        if !cu.upload(&eg.wgt_dev, weights) {
            return false;
        }
        let slot_bytes = eg.up_bytes + eg.dn_bytes;
        let mut table: Vec<u64> = Vec::with_capacity(k);
        let mut miss_jobs: Vec<(usize, usize, usize)> = Vec::new();
        let staged = eg.pinned_bytes >= slot_bytes && eg.pinned.len() >= 16 && !eg.upload_stream.is_null();
        for &ex in ranked.iter() {
            if let Some((up_ptr, _)) = eg.resident.get(&(il, ex)).copied() {
                table.push(up_ptr as u64);
                continue;
            }
            if miss_jobs.len() >= 16 {
                return false;
            }
            let tp = table.len();
            table.push(0);
            miss_jobs.push((tp, ex, miss_jobs.len()));
        }
        if !miss_jobs.is_empty() {
            if staged {
                use rayon::prelude::*;
                let jobs2: Vec<(usize, usize)> = miss_jobs.iter().map(|(_, ex, slot)| (*ex, *slot)).collect();
                let pinned_usize: Vec<usize> = eg.pinned.iter().map(|p| *p as usize).collect();
                let up_b = eg.up_bytes;
                let dn_b = eg.dn_bytes;
                // per-slot pipeline: submit each slot's DMA immediately after its
                // staging memcpy completes — the copy engine drains the queue while
                // remaining slots are still being staged. cudaMemcpyAsync submission
                // is thread-safe; ordering within the stream is submission order,
                // which does not matter here (slots are disjoint).
                struct SendUsize(usize);
                unsafe impl Send for SendUsize {}
                unsafe impl Sync for SendUsize {}
                let scratch_base = SendUsize(eg.up_scratch.ptr() as usize);
                let stream_us = SendUsize(eg.upload_stream as usize);
                let n_dma_fail = std::sync::atomic::AtomicUsize::new(0);
                jobs2.par_iter().for_each(|(ex, slot)| {
                    let up_off = ex * fe * up_rb;
                    let dn_off = ex * ld * dn_rb;
                    let pin = pinned_usize[*slot] as *mut u8;
                    let ok = unsafe {
                        std::ptr::copy_nonoverlapping(up_data[up_off..].as_ptr(), pin, up_b);
                        std::ptr::copy_nonoverlapping(dn_data[dn_off..].as_ptr(), pin.add(up_b), dn_b);
                        let slot_base = (scratch_base.0 as *mut u8).add(slot * slot_bytes);
                        cu.memcpy_async_htod(
                            slot_base as *mut std::ffi::c_void,
                            pin as *const std::ffi::c_void,
                            slot_bytes,
                            stream_us.0 as *mut std::ffi::c_void,
                        )
                    };
                    if !ok {
                        n_dma_fail.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                });
                if n_dma_fail.load(std::sync::atomic::Ordering::Relaxed) > 0 {
                    return false;
                }
                for (tp, _ex, slot) in miss_jobs.iter().copied() {
                    let slot_base = unsafe { (eg.up_scratch.ptr() as *mut u8).add(slot * slot_bytes) };
                    table[tp] = slot_base as u64;
                }
                cu.sync_stream(eg.upload_stream);
            } else {
                for (tp, ex, slot) in miss_jobs.iter().copied() {
                    let slot_base = unsafe { (eg.up_scratch.ptr() as *mut u8).add(slot * slot_bytes) };
                    let ud = slot_base as *mut std::ffi::c_void;
                    let dd = unsafe { slot_base.add(eg.up_bytes) } as *mut std::ffi::c_void;
                    let up_off = ex * fe * up_rb;
                    let dn_off = ex * ld * dn_rb;
                    if !cu.upload_bytes_raw(ud, &up_data[up_off..up_off + eg.up_bytes]) {
                        return false;
                    }
                    if !cu.upload_bytes_raw(dd, &dn_data[dn_off..dn_off + eg.dn_bytes]) {
                        return false;
                    }
                    table[tp] = ud as u64;
                }
            }
        }
        {
            use std::sync::atomic::Ordering;
            M5_HIT.fetch_add((ranked.len() - miss_jobs.len()) as u64, Ordering::Relaxed);
            M5_MISS.fetch_add(miss_jobs.len() as u64, Ordering::Relaxed);
        }
        let table_bytes: Vec<u8> = table.iter().flat_map(|p| p.to_le_bytes()).collect();
        if !cu.upload_bytes_raw(eg.ptrs_dev.ptr(), &table_bytes) {
            return false;
        }
        if !cu.launch_m5_moe_up(eg.h_dev.ptr(), dev.latent_buf.ptr(), eg.ptrs_dev.ptr(), k, fe, ld, cfg.sqrelu_clamp) {
            return false;
        }
        // down projection: weighted partials per expert into y_dev, then a
        // deterministic fixed-order reduction into routed_buf
        if !cu.launch_m5_moe_down(eg.y_dev.ptr(), eg.h_dev.ptr(), eg.ptrs_dev.ptr(), eg.wgt_dev.ptr(), k, fe, ld, eg.up_bytes) {
            return false;
        }
        cu.launch_m5_moe_down_reduce(dev.routed_buf.ptr(), eg.y_dev.ptr(), k, ld)
    }

    /// Device expert chain: upload missing expert slices, batched gemv on
    /// device, sqrelu/accumulate on device, one readback per layer.
    /// Returns false when the path is unavailable (caller falls back).
    fn moe_experts_gpu(
        &mut self,
        w: &M5Weights,
        up_name: &str,
        dn_name: &str,
        latent: &[f32],
        ranked: &[usize],
        weights: &[f32],
        routed_acc: &mut [f32],
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let fe = cfg.expert_ff;
        let ld = cfg.expert_latent;
        let k = ranked.len();
        let eg = match &self.exgpu {
            Some(v) => v,
            None => return Ok(false),
        };
        if k > 16 {
            return Ok(false);
        }
        let up_t = w.t(up_name)?;
        let dn_t = w.t(dn_name)?;
        let up_cols = up_t.dims[0] as usize;
        let dn_cols = dn_t.dims[0] as usize;
        let up_rb = quant::nbytes(up_t.dtype, up_cols)?;
        let dn_rb = quant::nbytes(dn_t.dtype, dn_cols)?;
        let up_data = w.g.tensor_bytes(up_t)?;
        let dn_data = w.g.tensor_bytes(dn_t)?;
        let cu = &eg.cuda;
        // upload latent + weights
        if !cu.upload(&eg.x_dev, latent) {
            return Ok(false);
        }
        if !cu.upload(&eg.wgt_dev, weights) {
            return Ok(false);
        }
        // fused path requires q2_k experts (dtype 10); otherwise fall back
        if up_t.dtype != 10 || dn_t.dtype != 10 {
            if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() {
                eprintln!("[m5gpu] fallback: dtype {}/{}", up_t.dtype, dn_t.dtype);
            }
            return Ok(false);
        }
        if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() {
            eprintln!("[m5gpu] fused path: layer {}", up_name);
        }
        // build pointer table: resident hit or freshly uploaded scratch slot
        let il: usize = up_name.split('.').nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
        let slot_bytes = eg.up_bytes + eg.dn_bytes;
        let mut table: Vec<u64> = Vec::with_capacity(k);
        let mut miss_jobs: Vec<(usize, usize, usize)> = Vec::new(); // (slot, e, table_pos)
        let staged = eg.pinned_bytes >= slot_bytes && eg.pinned.len() >= 16 && !eg.upload_stream.is_null();
        for &e in ranked.iter() {
            if let Some((up_ptr, _)) = eg.resident.get(&(il, e)).copied() {
                table.push(up_ptr as u64);
                continue;
            }
            if miss_jobs.len() >= 16 {
                return Ok(false);
            }
            let tp = table.len();
            table.push(0);
            miss_jobs.push((tp, e, miss_jobs.len()));
        }
        if !miss_jobs.is_empty() {
            if staged {
                // parallel host memcpy mmap->pinned (RAM-bandwidth bound, scales
                // with cores), then serial copy-engine DMA submissions.
                use rayon::prelude::*;
                let jobs2: Vec<(usize, usize)> = miss_jobs.iter().map(|(_, e, slot)| (*e, *slot)).collect();
                let pinned_usize: Vec<usize> = eg.pinned.iter().map(|p| *p as usize).collect();
                let up_b = eg.up_bytes;
                let dn_b = eg.dn_bytes;
                jobs2.par_iter().for_each(|(e, slot)| {
                    let up_off = e * fe * up_rb;
                    let dn_off = e * ld * dn_rb;
                    let pin = pinned_usize[*slot] as *mut u8;
                    unsafe {
                        std::ptr::copy_nonoverlapping(up_data[up_off..].as_ptr(), pin, up_b);
                        std::ptr::copy_nonoverlapping(dn_data[dn_off..].as_ptr(), pin.add(up_b), dn_b);
                    }
                });
                for (tp, _e, slot) in miss_jobs.iter().copied() {
                    let slot_base = unsafe { (eg.up_scratch.ptr() as *mut u8).add(slot * slot_bytes) };
                    let ud = slot_base as *mut std::ffi::c_void;
                    let pin = eg.pinned[slot];
                    if !cu.memcpy_async_htod(ud, pin as *const std::ffi::c_void, slot_bytes, eg.upload_stream) {
                        return Ok(false);
                    }
                    table[tp] = ud as u64;
                }
                cu.sync_stream(eg.upload_stream);
            } else {
                for (tp, e, slot) in miss_jobs.iter().copied() {
                    let slot_base = unsafe { (eg.up_scratch.ptr() as *mut u8).add(slot * slot_bytes) };
                    let ud = slot_base as *mut std::ffi::c_void;
                    let dd = unsafe { slot_base.add(eg.up_bytes) } as *mut std::ffi::c_void;
                    let up_off = e * fe * up_rb;
                    let dn_off = e * ld * dn_rb;
                    if !cu.upload_bytes_raw(ud, &up_data[up_off..up_off + eg.up_bytes]) {
                        return Ok(false);
                    }
                    if !cu.upload_bytes_raw(dd, &dn_data[dn_off..dn_off + eg.dn_bytes]) {
                        return Ok(false);
                    }
                    table[tp] = ud as u64;
                }
            }
        }
        // upload pointer table + weights, launch the two fused kernels
        {
            use std::sync::atomic::Ordering;
            M5_HIT.fetch_add((ranked.len() - miss_jobs.len()) as u64, Ordering::Relaxed);
            M5_MISS.fetch_add(miss_jobs.len() as u64, Ordering::Relaxed);
        }
        let table_bytes: Vec<u8> = table.iter().flat_map(|p| p.to_le_bytes()).collect();
        if !cu.upload_bytes_raw(eg.ptrs_dev.ptr(), &table_bytes) {
            return Ok(false);
        }
        if !cu.upload(&eg.wgt_dev, weights) {
            return Ok(false);
        }
        if !cu.launch_m5_moe_up(eg.h_dev.ptr(), eg.x_dev.ptr(), eg.ptrs_dev.ptr(), k, fe, ld, cfg.sqrelu_clamp) {
            return Ok(false);
        }
        if !cu.launch_m5_moe_down(eg.y_dev.ptr(), eg.h_dev.ptr(), eg.ptrs_dev.ptr(), eg.wgt_dev.ptr(), k, fe, ld, eg.up_bytes) {
            return Ok(false);
        }
        // T1-07: m5_moe_down writes one weighted PARTIAL per expert slot
        // (layout out[ki*LD+row]); downloading y_dev[0..ld] directly yielded
        // only expert slot 0's contribution — the model silently ran without
        // the MoE sum. Reduce first. In-place is safe here by the kernel's
        // access pattern: thread `row` reads every part[k*LD+row] strictly
        // before its single write to out[row], and no thread ever touches
        // another row — there is no cross-thread aliasing.
        if !cu.launch_m5_moe_down_reduce(eg.y_dev.ptr(), eg.y_dev.ptr(), k, ld) {
            return Ok(false);
        }
        cu.sync_dev();
        let mut buf = vec![0u8; ld * 4];
        if !cu.download_ptr(eg.y_dev.ptr(), &mut buf) {
            return Ok(false);
        }
        for (d, ch) in buf.chunks_exact(4).enumerate() {
            routed_acc[d] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        }
        if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() {
            eprintln!("[m5gpu] expert chain COMPLETED on device");
        }
        Ok(true)
    }

    fn attn_step(&mut self, w: &M5Weights, il: usize, x: &[f32], pos: usize) -> Result<Vec<f32>> {
        if self.dev.is_some() && m5_dev_enabled() {
            if let Some(out) = self.attn_step_dev(w, il, x, pos) {
                return Ok(out);
            }
            if std::env::var_os("TENSORHIVE_M5_DEV_STRICT").is_some() {
                panic!("m5dev strict: attn layer {il} fell back to host");
            }
            if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() {
                eprintln!("[m5dev] attn layer {il} device path failed — host fallback");
            }
        }
        let cfg = self.cfg.clone();
        let cfg = &cfg;
        let h = cfg.n_head;
        let hd = cfg.head_dim;
        let names: Vec<String> = ["attn_q", "attn_k", "attn_v"]
            .iter().map(|s| format!("blk.{il}.{s}.weight")).collect();
        let projs = match w.matvec_many(&names, x) {
            Some(v) => v,
            None => names.iter().map(|n| w.matvec(n, x).unwrap()).collect(),
        };
        let mut it = projs.into_iter();
        let q = it.next().unwrap();
        let k = it.next().unwrap();
        let v = it.next().unwrap();

        // indexer before borrowing state mutably
        let dsa = cfg.dsa_heads > 0;
        let mut sel: Vec<usize> = Vec::new();
        {
            let st = self.attn[il].as_mut().unwrap();
            st.k.extend_from_slice(&k);
            st.v.extend_from_slice(&v);
            st.n_pos += 1;
        }

        if dsa {
            let qn_w = self.wvec(w, &format!("blk.{il}.idx_q_norm.weight"))?;
            let qn_b = self.wvec(w, &format!("blk.{il}.idx_q_norm.bias"))?;
            let kn_w = self.wvec(w, &format!("blk.{il}.idx_k_norm.weight"))?;
            let kn_b = self.wvec(w, &format!("blk.{il}.idx_k_norm.bias"))?;
            let qin = layernorm(x, &qn_w, &qn_b, 1e-6);
            let qi = w.matvec_auto(&format!("blk.{il}.idx_wq_b.weight"), &qin)?;
            let ki_raw = w.matvec_auto(&format!("blk.{il}.idx_wk.weight"), x)?;
            let ki = layernorm(&ki_raw, &kn_w, &kn_b, 1e-6);
            let wi_raw = w.matvec_auto(&format!("blk.{il}.idx_weights.weight"), x)?;
            let w_scale = 1.0 / ((cfg.dsa_dim * cfg.dsa_heads) as f32).sqrt();
            let wi: Vec<f32> = wi_raw.iter().map(|v| v * w_scale).collect();

            let st = self.attn[il].as_mut().unwrap();
            st.idx_k.extend_from_slice(&ki);
            let n_keys = pos + 1;
            if n_keys > cfg.dsa_topk {
                let mut scored: Vec<(f32, usize)> = Vec::with_capacity(n_keys);
                for j in 0..n_keys {
                    let kj = &st.idx_k[j * cfg.dsa_dim..(j + 1) * cfg.dsa_dim];
                    let mut sc = 0f32;
                    for hh in 0..cfg.dsa_heads {
                        let qb = hh * cfg.dsa_dim;
                        let mut dot = 0f32;
                        for d in 0..cfg.dsa_dim {
                            dot += qi[qb + d] * kj[d];
                        }
                        if dot > 0.0 {
                            sc += wi[hh] * dot;
                        }
                    }
                    scored.push((sc, j));
                }
                scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                sel = scored[..cfg.dsa_topk].iter().map(|t| t.1).collect();
                sel.sort_unstable();
            } else {
                sel = (0..n_keys).collect();
            }
        } else {
            sel = (0..pos + 1).collect();
        }

        let st = self.attn[il].as_ref().unwrap();
        let inv_sqrt = 1.0 / (hd as f32).sqrt();
        let mut attn_o = vec![0f32; h * hd];
        // parallel over heads
        let head_outs: Vec<Vec<f32>> = (0..h)
            .into_par_iter()
            .map(|hh| {
                let qh = &q[hh * hd..(hh + 1) * hd];
                let mut scores = Vec::with_capacity(sel.len());
                for &j in &sel {
                    let kj = &st.k[j * hd..(j + 1) * hd];
                    let mut dot = 0f32;
                    for d in 0..hd {
                        dot += qh[d] * kj[d];
                    }
                    scores.push(dot * inv_sqrt);
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let denom: f32 = exps.iter().sum();
                let mut oh = vec![0f32; hd];
                for (si, &j) in sel.iter().enumerate() {
                    let p = exps[si] / denom;
                    let vj = &st.v[j * hd..(j + 1) * hd];
                    for d in 0..hd {
                        oh[d] += p * vj[d];
                    }
                }
                oh
            })
            .collect();
        for (hh, oh) in head_outs.iter().enumerate() {
            attn_o[hh * hd..(hh + 1) * hd].copy_from_slice(oh);
        }
        w.matvec_auto(&format!("blk.{il}.attn_output.weight"), &attn_o)
    }

    fn gdp_step(&mut self, w: &M5Weights, il: usize, x: &[f32]) -> Result<Vec<f32>> {
        if self.dev.is_some() && m5_dev_enabled() {
            if let Some(out) = self.gdp_step_dev(w, il, x) {
                return Ok(out);
            }
            if std::env::var_os("TENSORHIVE_M5_DEV_STRICT").is_some() {
                panic!("m5dev strict: gdp layer {il} fell back to host");
            }
            if std::env::var_os("TENSORHIVE_M5_DEBUG_GPU").is_some() {
                eprintln!("[m5dev] gdp layer {il} device path failed — host fallback");
            }
        }
        let cfg = self.cfg.clone();
        let cfg = &cfg;
        let qk_heads = cfg.qk_heads;
        let qk_d = cfg.qk_dim;
        let v_heads = cfg.v_heads;
        let v_d = cfg.v_dim;
        let nh = cfg.n_householder;
        let qk_dim = qk_heads * qk_d;
        let v_dim = v_heads * v_d;
        let ck = cfg.conv_kernel;
        let eps = cfg.eps;

        let names: Vec<String> = ["gdp_q", "gdp_k", "gdp_v", "gdp_decay", "gdp_beta", "gdp_gate"]
            .iter().map(|s| format!("blk.{il}.{s}.weight")).collect();
        let projs = match w.matvec_many(&names, x) {
            Some(v) => v,
            None => names.iter().map(|n| w.matvec(n, x).unwrap()).collect(),
        };
        let mut it = projs.into_iter();
        let q_raw = it.next().unwrap();
        let k_raw = it.next().unwrap();
        let v_raw = it.next().unwrap();
        let dec_raw = it.next().unwrap();
        let beta_raw = it.next().unwrap();
        let gate_raw = it.next().unwrap();

        let qcw = self.wvec(w, &format!("blk.{il}.gdp_q_conv.weight"))?;
        let kcw = self.wvec(w, &format!("blk.{il}.gdp_k_conv.weight"))?;
        let vcw = self.wvec(w, &format!("blk.{il}.gdp_v_conv.weight"))?;
        let a_log = self.wvec(w, &format!("blk.{il}.gdp_a_log.weight"))?;
        let dt_b = self.wvec(w, &format!("blk.{il}.gdp_dt_bias.weight"))?;
        let o_norm_w = self.wvec(w, &format!("blk.{il}.gdp_o_norm.weight"))?;

        let st = self.gdp[il].as_mut().unwrap();
        let mut q = Self::conv_step(&mut st.q_hist, &q_raw, &qcw, ck);
        let mut k = Self::conv_step(&mut st.k_hist, &k_raw, &kcw, ck);
        let v = Self::conv_step(&mut st.v_hist, &v_raw, &vcw, ck);

        // l2 norm q per qk-head (+scale), k per (qk-head, householder)
        let q_scale = 1.0 / (qk_d as f32).sqrt();
        for hh in 0..qk_heads {
            let qb = hh * qk_d;
            let mut ss = 0f32;
            for d in 0..qk_d {
                ss += q[qb + d] * q[qb + d];
            }
            let inv = 1.0 / (ss + 1e-6).sqrt();
            for d in 0..qk_d {
                q[qb + d] = q[qb + d] * inv * q_scale;
            }
            for u in 0..nh {
                let kb = (hh * nh + u) * qk_d;
                let mut sk = 0f32;
                for d in 0..qk_d {
                    sk += k[kb + d] * k[kb + d];
                }
                let invk = 1.0 / (sk + 1e-6).sqrt();
                for d in 0..qk_d {
                    k[kb + d] *= invk;
                }
            }
        }

        let group_rep = v_heads / qk_heads;
        let mut o = vec![0f32; v_dim];
        for hh in 0..v_heads {
            let qkh = hh / group_rep;
            let ld = -a_log[hh].exp() * softplus(dec_raw[hh] + dt_b[hh]);
            let ld = if cfg.decay_lower_bound < 0.0 && ld < cfg.decay_lower_bound {
                cfg.decay_lower_bound
            } else {
                ld
            };
            let g_decay = ld.exp();
            let s = &mut st.s[hh * qk_d * v_d..(hh + 1) * qk_d * v_d];
            for val in s.iter_mut() {
                *val *= g_decay;
            }
            for u in 0..nh {
                let beta = sigmoid(beta_raw[hh * nh + u]);
                let kb = (qkh * nh + u) * qk_d;
                let vb = (hh * nh + u) * v_d;
                // v_pred[j] = sum_i S[i,j] k[i]; S += k x (v - v_pred)*beta
                for j in 0..v_d {
                    let mut v_pred = 0f32;
                    for i in 0..qk_d {
                        v_pred += s[i * v_d + j] * k[kb + i];
                    }
                    let diff = (v[vb + j] - v_pred) * beta;
                    for i in 0..qk_d {
                        s[i * v_d + j] += k[kb + i] * diff;
                    }
                }
            }
            let qb = qkh * qk_d;
            let ob = hh * v_d;
            for j in 0..v_d {
                let mut acc = 0f32;
                for i in 0..qk_d {
                    acc += s[i * v_d + j] * q[qb + i];
                }
                o[ob + j] = acc;
            }
        }

        // mamba2-style gated rmsnorm in groups of v_dim/qk_heads
        let mut g_gated = vec![0f32; v_dim];
        for i in 0..v_dim {
            g_gated[i] = o[i] * silu(gate_raw[i]);
        }
        let grp = v_dim / qk_heads;
        let mut normed = vec![0f32; v_dim];
        for g in 0..qk_heads {
            let gb = g * grp;
            let ms: f32 = g_gated[gb..gb + grp].iter().map(|v| v * v).sum::<f32>() / grp as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for j in 0..grp {
                normed[gb + j] = g_gated[gb + j] * inv * o_norm_w[gb + j];
            }
        }
        w.matvec_auto(&format!("blk.{il}.gdp_out.weight"), &normed)
    }

    fn moe_step(
        &mut self,
        w: &M5Weights,
        il: usize,
        r_block_in: &[Vec<f32>],
        r: &[Vec<f32>],
    ) -> Result<Vec<f32>> {
        let cfg = self.cfg.clone();
        let cfg = &cfg;
        let eps = cfg.eps;
        let ne = cfg.n_expert;
        let topk = cfg.expert_used;
        let ld = cfg.expert_latent;
        let fe = cfg.expert_ff;
        let e_dim = cfg.n_embd;

        let sc_read = self.wvec(w, &format!("blk.{il}.moe_sc_read.weight"))?;
        let sc_norm = self.wvec(w, &format!("blk.{il}.moe_sc_norm.weight"))?;
        let ffn_read = self.wvec(w, &format!("blk.{il}.ffn_read.weight"))?;
        let ffn_norm = self.wvec(w, &format!("blk.{il}.ffn_norm.weight"))?;

        let rx = rmsnorm(&Self::wr_read(r_block_in, &sc_read), &sc_norm, eps);
        let sx = rmsnorm(&Self::wr_read(r, &ffn_read), &ffn_norm, eps);

        // router
        let logits = w.matvec_auto(&format!("blk.{il}.ffn_gate_inp.weight"), &rx)?;
        let biases = self.wvec(w, &format!("blk.{il}.ffn_exp_probs_b"))?;
        let mut sel: Vec<(f32, usize)> = (0..ne)
            .map(|e| {
                let base = if cfg.bias_logit_space {
                    logits[e]
                } else {
                    sigmoid(logits[e])
                };
                (base + biases[e], e)
            })
            .collect();
        sel.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let ranked: Vec<usize> = sel[..topk].iter().map(|t| t.1).collect();

        let lsigs: Vec<f32> = ranked.iter().map(|&e| logsigmoid(logits[e])).collect();
        let m_ls = lsigs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = lsigs.iter().map(|v| (v - m_ls).exp()).collect();
        let denom: f32 = exps.iter().sum();
        let weights: Vec<f32> = exps.iter().map(|v| cfg.routed_scale * v / denom).collect();

        let t_exp = std::time::Instant::now();
        // latent compression
        let latent = w.matvec_auto(&format!("blk.{il}.moe_down_proj.weight"), &rx)?;
        let up_t = w.t(&format!("blk.{il}.ffn_up_exps.weight"))?.clone();
        let dn_t = w.t(&format!("blk.{il}.ffn_down_exps.weight"))?.clone();
        let _ = (up_t, dn_t);

        if std::env::var_os("TENSORHIVE_M5_ROUTE_STATS").is_some() {
            let m = ROUTE_HIST.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
            if let Ok(mut h) = m.lock() {
                for &e in ranked.iter() {
                    *h.entry((il, e)).or_insert(0) += 1;
                }
            }
        }
        let up_name = format!("blk.{il}.ffn_up_exps.weight");
        let dn_name = format!("blk.{il}.ffn_down_exps.weight");
        let mut routed_acc = vec![0f32; ld];
        let mut gpu_done = false;
        if self.exgpu.is_some() {
            gpu_done = self.moe_experts_gpu(w, &up_name, &dn_name, &latent, &ranked, &weights, &mut routed_acc)?;
        }
        if !gpu_done {
            let up_windows: Vec<(usize, usize)> = ranked.iter().map(|&e| (e * fe, fe)).collect();
            let hs = w.matvec_windows(&up_name, &latent, &up_windows)?;
            let hs: Vec<Vec<f32>> = hs.iter().map(|h| sqrelu(h, cfg.sqrelu_clamp)).collect();
            let dn_windows: Vec<(usize, usize)> = ranked.iter().map(|&e| (e * ld, ld)).collect();
            let ys = w.matvec_windows_multi(&dn_name, &hs, &dn_windows)?;
            for (ki, y_e) in ys.iter().enumerate() {
                let wk = weights[ki];
                for d in 0..ld {
                    routed_acc[d] += wk * y_e[d];
                }
            }
        }
        T_MOE_EXPERTS.fetch_add(t_exp.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let up_norm = self.wvec(w, &format!("blk.{il}.moe_up_norm.weight"))?;
        let routed_norm = rmsnorm(&routed_acc, &up_norm, eps);
        let routed_out = w.matvec_auto(&format!("blk.{il}.moe_up_proj.weight"), &routed_norm)?;

        // shared expert in full space from sx
        let sh_h = sqrelu(
            &w.matvec_auto(&format!("blk.{il}.ffn_up_shexp.weight"), &sx)?,
            cfg.sqrelu_clamp,
        );
        let sh_out = w.matvec_auto(&format!("blk.{il}.ffn_down_shexp.weight"), &sh_h)?;

        let mut fu = vec![0f32; e_dim];
        for d in 0..e_dim {
            fu[d] = routed_out[d] + sh_out[d];
        }
        Ok(fu)
    }
}

/// Launch helper for the elementwise clamped squared-relu kernel.
fn launch_m5_sqrelu(cu: &crate::cuda::Cuda, ptr: *mut std::ffi::c_void, n: usize, clamp: f32) -> bool {
    cu.launch_m5_sqrelu(ptr, n, clamp)
}
