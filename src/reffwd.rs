//! Standalone CPU reference forward for MoE models, extracted from
//! examples/r0oracle.rs for the drift-trajectory harness (examples/drift.rs).
//! Numerics are identical to the engine's CPU path -- verified bit-identical
//! over multiple positions (see r0oracle --selftest). Research scaffolding:
//! examples/r0oracle.rs still carries its own copy; unify when the harness
//! family stabilizes. GPU is never used.
//!
//! The substitution set selects layers where routing is replaced by the
//! greedy top-1 single expert (weight renormalized to 1 per mixtral rules).
//! Everything else is the exact teacher computation.

use std::sync::Arc;
use crate::model::Model;
use crate::tier::ExpertWeightsZc;

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let sum = crate::simd::sum_sq(x);
    let scale = 1.0 / ((sum / n as f32) + eps).sqrt();
    x.iter().enumerate().map(|(i, v)| v * scale * w[i]).collect()
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn softmax(v: &mut [f32]) {
    let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for x in v.iter_mut() {
        *x = (*x - mx).exp();
        s += *x;
    }
    for x in v.iter_mut() {
        *x /= s;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rope(v: &mut [f32], heads: usize, hd: usize, pos: usize, theta: f32, neox: bool,
            stype: &str, factor: f32, low: f32, high: f32, orig_len: f32) {
    for h in 0..heads {
        let base = h * hd;
        for j in 0..hd / 2 {
            let freq = crate::engine::rope_freq_scaled(theta, j, hd, stype, factor, low, high, orig_len);
            let angle = pos as f32 * freq;
            let (s, c) = angle.sin_cos();
            let (i0, i1) = if neox { (j, j + hd / 2) } else { (2 * j, 2 * j + 1) };
            let x0 = v[base + i0];
            let x1 = v[base + i1];
            v[base + i0] = x0 * c - x1 * s;
            v[base + i1] = x0 * s + x1 * c;
        }
    }
}

/// full-vocabulary KL(P || Q) on raw logits
pub fn kl_vocab(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let mut p = p_logits.to_vec();
    let mut q = q_logits.to_vec();
    softmax(&mut p);
    softmax(&mut q);
    let mut kl = 0.0f64;
    for i in 0..p.len() {
        if p[i] > 0.0 && q[i] > 0.0 {
            kl += (p[i] as f64) * ((p[i] / q[i]) as f64).ln();
        } else if p[i] > 0.0 {
            kl += (p[i] as f64) * 30.0;
        }
    }
    kl
}

pub fn entropy(logits: &[f32]) -> f64 {
    let mut p = logits.to_vec();
    softmax(&mut p);
    -p.iter().filter(|&&x| x > 0.0).map(|&x| (x as f64) * (x as f64).ln()).sum::<f64>()
}

/// One tapped MoE evaluation: everything needed to verify the combination
/// math independently (correctness gate for the renorm fix).
pub struct TapRow {
    pub l: usize,
    pub pos: usize,
    pub z: Vec<f32>,
    pub probs: Vec<f32>,
    pub order: Vec<usize>,
    pub outs: Vec<Vec<f32>>,
    pub moe: Vec<f32>,
}

pub struct RefFwd {
    pub model: Arc<Model>,
    kc: Vec<Vec<f32>>,
    vc: Vec<Vec<f32>>,
    kv_dim: usize,
    /// layers where the routed pair is replaced by greedy top-1 single
    pub subst: std::collections::HashSet<usize>,
    /// positions where substitution is suspended (oracle/causal abstention);
    /// router output is left untouched there
    pub abstain: std::collections::HashSet<usize>,
    /// layers whose entire MoE FFN contribution is dropped (residual passes
    /// unchanged) -- the ladder rung below top-1 substitution
    pub skip: std::collections::HashSet<usize>,
    /// Pre-renorm-fix reproduction mode: ignore expert_weights_norm and use
    /// raw gate probabilities (the behavior before commit 1cc3b3e). Research
    /// probe only -- explains the historical KL 2.65 measurement.
    pub raw_weights: bool,
    /// Force renormalization ON regardless of metadata: the HF/mistral
    /// reference behavior for mixtral. Overrides raw_weights.
    pub force_norm: bool,
    /// When true, every MoE evaluation is recorded into tap_rows.
    pub tap: bool,
    pub tap_rows: std::cell::RefCell<Vec<TapRow>>,
    /// mean-ablation compensation: [layer][expert][embd] mean expert outputs.
    /// When substitution drops the second expert, its contribution is
    /// replaced by this mean instead of nothing (full-pair renormalization).
    pub comp: Option<Vec<Vec<Vec<f32>>>>,
    /// collect routed-expert output statistics during forward passes
    pub collect: bool,
    acc: std::cell::RefCell<Vec<Vec<(Vec<f32>, f32)>>>,
}

impl RefFwd {
    pub fn new(model: Arc<Model>, ctx: usize) -> Self {
        let cfg = model.cfg.clone();
        let kv_dim = cfg.n_head_kv * cfg.head_dim();
        Self {
            kc: vec![vec![0f32; ctx * kv_dim]; cfg.n_layer],
            vc: vec![vec![0f32; ctx * kv_dim]; cfg.n_layer],
            kv_dim,
            model,
            subst: std::collections::HashSet::new(),
            abstain: std::collections::HashSet::new(),
            skip: std::collections::HashSet::new(),
            raw_weights: false,
            force_norm: false,
            tap: false,
            tap_rows: std::cell::RefCell::new(Vec::new()),
            comp: None,
            collect: false,
            acc: std::cell::RefCell::new(vec![
                vec![(vec![0f32; cfg.n_embd], 0.0); 16];
                cfg.n_layer
            ]),
        }
    }

    /// mean expert outputs accumulated while `collect` was set;
    /// experts never routed get a zero vector (never substituted-away anyway)
    pub fn comp_means(&self) -> Vec<Vec<Vec<f32>>> {
        self.acc
            .borrow()
            .iter()
            .map(|per_layer| {
                per_layer
                    .iter()
                    .map(|(sum, cnt)| {
                        if *cnt > 0.0 {
                            sum.iter().map(|v| v / cnt).collect()
                        } else {
                            vec![0f32; sum.len()]
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// copy the KV entries for positions < upto from another instance:
    /// probe passes are bit-identical to the teacher before the perturbed
    /// position, so the prefix state can be transplanted instead of recomputed
    pub fn kv_copy_prefix_from(&mut self, other: &RefFwd, upto: usize) {
        for l in 0..self.kc.len() {
            let n = upto * self.kv_dim;
            self.kc[l][..n].copy_from_slice(&other.kc[l][..n]);
            self.vc[l][..n].copy_from_slice(&other.vc[l][..n]);
        }
    }

    fn linear(&self, name: &str, bias: &str, x: &[f32]) -> Vec<f32> {
        let mut y = self.model.matvec_cpu(name, x).unwrap();
        if let Some(b) = self.model.small(bias) {
            for (v, b) in y.iter_mut().zip(b) {
                *v += b;
            }
        }
        y
    }

    fn attention(&mut self, l: usize, x: &[f32], pos: usize) -> Vec<f32> {
        let cfg = self.model.cfg.clone();
        let hd = cfg.head_dim();
        let norm = rmsnorm(x, self.model.small(&format!("blk.{l}.attn_norm.weight")).unwrap(), cfg.eps);
        let mut q = self.linear(&format!("blk.{l}.attn_q.weight"), &format!("blk.{l}.attn_q.bias"), &norm);
        let mut k = self.linear(&format!("blk.{l}.attn_k.weight"), &format!("blk.{l}.attn_k.bias"), &norm);
        let v = self.linear(&format!("blk.{l}.attn_v.weight"), &format!("blk.{l}.attn_v.bias"), &norm);
        if let Some(qn) = self.model.small(&format!("blk.{l}.attn_q_norm.weight")) {
            for h in 0..cfg.n_head {
                let s = &mut q[h * hd..(h + 1) * hd];
                let n = rmsnorm(s, qn, cfg.eps);
                s.copy_from_slice(&n);
            }
        }
        if let Some(kn) = self.model.small(&format!("blk.{l}.attn_k_norm.weight")) {
            for h in 0..cfg.n_head_kv {
                let s = &mut k[h * hd..(h + 1) * hd];
                let n = rmsnorm(s, kn, cfg.eps);
                s.copy_from_slice(&n);
            }
        }
        let theta = cfg.rope_theta_layer(l);
        rope(&mut q, cfg.n_head, hd, pos, theta, cfg.rope_neox, &cfg.rope_scale_type,
             cfg.rope_factor, cfg.rope_low_freq, cfg.rope_high_freq, cfg.rope_orig_len);
        rope(&mut k, cfg.n_head_kv, hd, pos, theta, cfg.rope_neox, &cfg.rope_scale_type,
             cfg.rope_factor, cfg.rope_low_freq, cfg.rope_high_freq, cfg.rope_orig_len);
        self.kc[l][pos * self.kv_dim..(pos + 1) * self.kv_dim].copy_from_slice(&k);
        self.vc[l][pos * self.kv_dim..(pos + 1) * self.kv_dim].copy_from_slice(&v);
        let scale = 1.0 / (hd as f32).sqrt();
        let kvg = cfg.n_head / cfg.n_head_kv;
        let pstart = if cfg.is_swa(l) && pos + 1 > cfg.sliding_window {
            pos + 1 - cfg.sliding_window
        } else {
            0
        };
        let mut attn = vec![0f32; cfg.n_head * hd];
        use rayon::prelude::*;
        attn.par_chunks_mut(hd).enumerate().for_each(|(h, out)| {
            let kvh = h / kvg;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut scores = vec![0f32; pos + 1 - pstart];
            for (s, p) in scores.iter_mut().zip(pstart..=pos) {
                let kk = if p == pos {
                    &k[kvh * hd..(kvh + 1) * hd]
                } else {
                    &self.kc[l][p * self.kv_dim + kvh * hd..p * self.kv_dim + (kvh + 1) * hd]
                };
                *s = crate::simd::dot(kk, qh) * scale;
            }
            softmax(&mut scores);
            for (i, w) in scores.iter().enumerate() {
                let p = pstart + i;
                let vv = if p == pos {
                    &v[kvh * hd..(kvh + 1) * hd]
                } else {
                    &self.vc[l][p * self.kv_dim + kvh * hd..p * self.kv_dim + (kvh + 1) * hd]
                };
                for (o, x) in out.iter_mut().zip(vv) {
                    *o += w * x;
                }
            }
        });
        let mut o = self.model.matvec_cpu(&format!("blk.{l}.attn_output.weight"), &attn).unwrap();
        if let Some(pn) = self.model.small(&format!("blk.{l}.post_attention_norm.weight")) {
            o = rmsnorm(&o, pn, cfg.eps);
        }
        o
    }

    pub fn expert_out(&self, l: usize, e: usize, z: &[f32]) -> Vec<f32> {
        let w = ExpertWeightsZc::load(&self.model, l, e).unwrap();
        let gate = w.gate.matvec(z).unwrap();
        let up = w.up.matvec(z).unwrap();
        let mut act = vec![0f32; gate.len()];
        for i in 0..gate.len() {
            act[i] = silu(gate[i]) * up[i];
        }
        w.down.matvec(&act).unwrap()
    }

    pub fn route(&self, l: usize, z: &[f32]) -> (Vec<f32>, Vec<usize>) {
        let cfg = &self.model.cfg;
        let logits = self.model.matvec_cpu(&format!("blk.{l}.ffn_gate_inp.weight"), z).unwrap();
        let mut probs = logits.clone();
        softmax(&mut probs);
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
        order.truncate(cfg.n_expert_used.min(cfg.n_expert));
        (probs, order)
    }

    fn moe(&self, l: usize, z: &[f32], pos: usize) -> Vec<f32> {
        let cfg = self.model.cfg.clone();
        let (probs, order) = self.route(l, z);
        let substituting = self.subst.contains(&l) && !self.abstain.contains(&pos);
        let second = order.get(1).copied();
        let order: Vec<usize> = if substituting { vec![order[0]] } else { order };
        let outs: Vec<Vec<f32>> = order.iter().map(|&e| self.expert_out(l, e, z)).collect();
        if self.collect {
            let mut acc = self.acc.borrow_mut();
            for (oi, outv) in order.iter().zip(&outs) {
                let (sum, cnt) = &mut acc[l][*oi];
                for (s, &v) in sum.iter_mut().zip(outv) {
                    *s += v;
                }
                *cnt += 1.0;
            }
        }
        let norm: f32 = if (cfg.expert_weights_norm && !self.raw_weights) || self.force_norm {
            let s: f32 = order.iter().map(|&e| probs[e]).sum();
            if s > 0.0 { s } else { 1.0 }
        } else {
            1.0
        };
        let mut moe = vec![0f32; cfg.n_embd];
        for (oi, out) in order.iter().zip(&outs) {
            let w = probs[*oi] * cfg.expert_weights_scale / norm;
            for i in 0..cfg.n_embd {
                moe[i] += w * out[i];
            }
        }
        // mean-ablation compensation: reconstruct the dropped second expert's
        // contribution from its mean output, with full-pair normalization.
        // Note norm above was computed over the truncated order; here the
        // original pair norm is rebuilt explicitly.
        if substituting {
            if let (Some(comp), Some(e2)) = (&self.comp, second) {
                let e1 = order[0];
                let s = if cfg.expert_weights_norm && !self.raw_weights { probs[e1] + probs[e2] } else { 1.0 };
                if s > 0.0 {
                    // undo the truncated-norm weighting of expert 1, then apply
                    // full-pair weights to both the real e1 output and the mean
                    let w1_trunc = probs[e1] * cfg.expert_weights_scale / norm;
                    let w1 = probs[e1] * cfg.expert_weights_scale / s;
                    let w2 = probs[e2] * cfg.expert_weights_scale / s;
                    let corr = w1 - w1_trunc;
                    for i in 0..cfg.n_embd {
                        moe[i] += corr * outs[0][i] + w2 * comp[l][e2][i];
                    }
                }
            }
        }
        if self.tap {
            self.tap_rows.borrow_mut().push(TapRow {
                l,
                pos,
                z: z.to_vec(),
                probs: probs.clone(),
                order: order.clone(),
                outs: outs.clone(),
                moe: moe.clone(),
            });
        }
        if let Some(pn) = self.model.small(&format!("blk.{l}.post_ffw_norm.weight")) {
            moe = rmsnorm(&moe, pn, cfg.eps);
        }
        moe
    }

    pub fn head(&self, x: &[f32]) -> Vec<f32> {
        let cfg = &self.model.cfg;
        let h = rmsnorm(x, self.model.small("output_norm.weight").unwrap(), cfg.eps);
        if self.model.has("output.weight") {
            self.model.matvec_cpu("output.weight", &h).unwrap()
        } else {
            self.model.matvec_cpu("token_embd.weight", &h).unwrap()
        }
    }

    /// full forward of one token at position pos, writing own KV.
    /// returns (logits, final hidden pre-head)
    pub fn forward(&mut self, token: u32, pos: usize) -> (Vec<f32>, Vec<f32>) {
        let cfg = self.model.cfg.clone();
        let mut x = self.model.embedding(token).unwrap();
        if cfg.embedding_scale != 1.0 {
            for v in x.iter_mut() {
                *v *= cfg.embedding_scale;
            }
        }
        for l in 0..cfg.n_layer {
            let o = self.attention(l, &x, pos);
            for i in 0..cfg.n_embd {
                x[i] += o[i];
            }
            if !self.skip.contains(&l) {
                let z = rmsnorm(&x, self.model.small(&format!("blk.{l}.ffn_norm.weight")).unwrap(), cfg.eps);
                let moe = self.moe(l, &z, pos);
                for i in 0..cfg.n_embd {
                    x[i] += moe[i];
                }
            }
        }
        let logits = self.head(&x);
        (logits, x)
    }
}
