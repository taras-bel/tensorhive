// R0 oracle experiment (docs/LEARNED-CONTROLLER-RU.md, section R0): for one
// MoE layer L of a mixtral-family model, measure how much routing freedom
// exists AT ALL before any controller is trained. CPU-only reference forward
// built purely on the public library API -- the engine is not touched, no
// GPU is used, and the harness validates itself two independent ways:
//   1. --validate writes ref_hidden_l{L}_p{P}.bin (x after each layer) for
//      comparison against the engine's TENSORHIVE_DUMP_HIDDEN files.
//   2. every position re-evaluates the ORIGINAL expert pair as a control
//      branch whose KL against the teacher must stay ~0; a violation means
//      the harness itself is broken, not that routing is free.
//
// Protocol per decode position (all causal, no future anywhere):
//   teacher forward -> capture u (post-attention residual at L), z (normed
//   MoE input), p (router probs), order -> compute all 8 expert outputs once
//   -> for each of 8 single + 28 pair actions: y(S) = u + sum alpha*E_e(z),
//   branch layers L+1.. with isolated KV writes, full-vocab KL vs teacher.
//
//   r0oracle <model.gguf> <layer> <n_decode_positions> [prompt] [--validate]
//
// Output: r0out.jsonl, one object per position with every action's KL.

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::tier::ExpertWeightsZc;

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let sum = tensorhive::simd::sum_sq(x);
    let scale = 1.0 / ((sum / n as f32) + eps).sqrt();
    x.iter().enumerate().map(|(i, v)| v * scale * w[i]).collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softmax(v: &mut [f32]) {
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
fn rope(v: &mut [f32], heads: usize, hd: usize, pos: usize, theta: f32, neox: bool,
        stype: &str, factor: f32, low: f32, high: f32, orig_len: f32) {
    for h in 0..heads {
        let base = h * hd;
        for j in 0..hd / 2 {
            let freq = tensorhive::engine::rope_freq_scaled(theta, j, hd, stype, factor, low, high, orig_len);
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

struct Ref {
    model: Arc<Model>,
    // shared teacher KV: per layer contiguous [pos * kv_dim + ch]
    kc: Vec<Vec<f32>>,
    vc: Vec<Vec<f32>>,
    kv_dim: usize,
}

impl Ref {
    fn linear(&self, name: &str, bias: &str, x: &[f32]) -> Vec<f32> {
        let mut y = self.model.matvec_cpu(name, x).unwrap();
        if let Some(b) = self.model.small(bias) {
            for (v, b) in y.iter_mut().zip(b) {
                *v += b;
            }
        }
        y
    }

    /// Attention block of layer l at position pos. Reads the shared cache for
    /// positions < pos; the current position's own k/v come from this call.
    /// Writes the shared cache only when `store` (teacher mode); branch
    /// forwards pass store=false and stay isolated by construction.
    fn attention(&mut self, l: usize, x: &[f32], pos: usize, store: bool) -> Vec<f32> {
        let cfg = &self.model.cfg;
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
        if store {
            self.kc[l][pos * self.kv_dim..(pos + 1) * self.kv_dim].copy_from_slice(&k);
            self.vc[l][pos * self.kv_dim..(pos + 1) * self.kv_dim].copy_from_slice(&v);
        }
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
                // the current position's k is this call's own; everything
                // older lives in the shared cache (branches never write it)
                let kk = if p == pos {
                    &k[kvh * hd..(kvh + 1) * hd]
                } else {
                    &self.kc[l][p * self.kv_dim + kvh * hd..p * self.kv_dim + (kvh + 1) * hd]
                };
                *s = tensorhive::simd::dot(kk, qh) * scale;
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

    fn expert_out(&self, l: usize, e: usize, z: &[f32]) -> Vec<f32> {
        let w = ExpertWeightsZc::load(&self.model, l, e).unwrap();
        let gate = w.gate.matvec(z).unwrap();
        let up = w.up.matvec(z).unwrap();
        let mut act = vec![0f32; gate.len()];
        for i in 0..gate.len() {
            act[i] = silu(gate[i]) * up[i];
        }
        w.down.matvec(&act).unwrap()
    }

    fn route(&self, l: usize, z: &[f32]) -> (Vec<f32>, Vec<usize>) {
        let cfg = &self.model.cfg;
        let logits = self.model.matvec_cpu(&format!("blk.{l}.ffn_gate_inp.weight"), z).unwrap();
        let mut probs = logits.clone();
        softmax(&mut probs);
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
        order.truncate(cfg.n_expert_used.min(cfg.n_expert));
        (probs, order)
    }

    /// combine expert outputs for action S with mixtral renormalization
    fn combine(&self, probs: &[f32], action: &[usize], outs: &[Vec<f32>]) -> Vec<f32> {
        let cfg = &self.model.cfg;
        let norm: f32 = if cfg.expert_weights_norm {
            let s: f32 = action.iter().map(|&e| probs[e]).sum();
            if s > 0.0 { s } else { 1.0 }
        } else {
            1.0
        };
        let mut y = vec![0f32; cfg.n_embd];
        for &e in action {
            let w = probs[e] * cfg.expert_weights_scale / norm;
            for i in 0..cfg.n_embd {
                y[i] += w * outs[e][i];
            }
        }
        y
    }

    /// downstream of layer L: x enters layer lstart, runs to the head.
    /// never writes the shared cache -> branch isolation by construction.
    fn downstream(&mut self, mut x: Vec<f32>, pos: usize, lstart: usize,
                  subst: &std::collections::HashSet<usize>) -> Vec<f32> {
        let cfg = self.model.cfg.clone();
        for l in lstart..cfg.n_layer {
            let o = self.attention(l, &x, pos, false);
            for i in 0..cfg.n_embd {
                x[i] += o[i];
            }
            let h = rmsnorm(&x, self.model.small(&format!("blk.{l}.ffn_norm.weight")).unwrap(), cfg.eps);
            let (probs, order) = self.route(l, &h);
            let order: Vec<usize> = if subst.contains(&l) { vec![order[0]] } else { order };
            let outs: Vec<Vec<f32>> = order.iter().map(|&e| self.expert_out(l, e, &h)).collect();
            let mut moe = vec![0f32; cfg.n_embd];
            let norm: f32 = if cfg.expert_weights_norm {
                let s: f32 = order.iter().map(|&e| probs[e]).sum();
                if s > 0.0 { s } else { 1.0 }
            } else {
                1.0
            };
            for (oi, out) in order.iter().zip(&outs) {
                let w = probs[*oi] * cfg.expert_weights_scale / norm;
                for i in 0..cfg.n_embd {
                    moe[i] += w * out[i];
                }
            }
            if let Some(pn) = self.model.small(&format!("blk.{l}.post_ffw_norm.weight")) {
                moe = rmsnorm(&moe, pn, cfg.eps);
            }
            for i in 0..cfg.n_embd {
                x[i] += moe[i];
            }
        }
        self.head(&x)
    }

    fn head(&self, x: &[f32]) -> Vec<f32> {
        let cfg = &self.model.cfg;
        let h = rmsnorm(x, self.model.small("output_norm.weight").unwrap(), cfg.eps);
        if self.model.has("output.weight") {
            self.model.matvec_cpu("output.weight", &h).unwrap()
        } else {
            self.model.matvec_cpu("token_embd.weight", &h).unwrap()
        }
    }
}

fn kl_vocab(teacher: &[f32], branch: &[f32]) -> f64 {
    let mut pt = teacher.to_vec();
    let mut pb = branch.to_vec();
    softmax(&mut pt);
    softmax(&mut pb);
    let mut kl = 0.0f64;
    for i in 0..pt.len() {
        if pt[i] > 0.0 && pb[i] > 0.0 {
            kl += (pt[i] as f64) * ((pt[i] / pb[i]) as f64).ln();
        } else if pt[i] > 0.0 {
            kl += (pt[i] as f64) * 30.0; // branch assigns ~zero: large but bounded penalty
        }
    }
    kl
}

fn main() {
    use std::cell::RefCell;
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: r0oracle <model.gguf> <layer> <n_decode_positions> [prompt] [--validate]");
        std::process::exit(2);
    }
    let layer: usize = a[2].parse().unwrap();
    let npos: usize = a[3].parse().unwrap();
    let prompt = a.iter().skip(4).find(|s| !s.starts_with("--")).cloned().unwrap_or_else(|| {
        "The history of the steam engine begins in the first century with simple devices. \
         Centuries later, industrial engineers refined the design until it could power \
         factories, ships, and trains across entire continents. One important aspect".to_string()
    });
    let validate = a.iter().any(|s| s == "--validate");
    let selftest = a.iter().any(|s| s == "--selftest");
    let multi = a.iter().any(|s| s == "--multi");
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let cfg = model.cfg.clone();
    eprintln!("[r0] arch={} layers={} embd={} experts={} topk={} head={}/{} hd={} rope_neox={}",
        cfg.arch, cfg.n_layer, cfg.n_embd, cfg.n_expert, cfg.n_expert_used,
        cfg.n_head, cfg.n_head_kv, cfg.head_dim(), cfg.rope_neox);
    assert!(cfg.is_moe(), "r0oracle needs a MoE model");
    assert!(layer >= 1 && layer + 1 < cfg.n_layer, "target layer must be internal");
    let hd = cfg.head_dim();
    let kv_dim = cfg.n_head_kv * hd;

    let mut ids = model.tok.encode(&prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let ctx = ids.len() + npos + 8;
    eprintln!("[r0] prompt {} tokens, ctx {}, kv {} MB", ids.len(), ctx,
        cfg.n_layer * 2 * ctx * kv_dim * 4 / (1 << 20));

    let mut engine = if selftest {
        let m2 = Model::open(&std::path::PathBuf::from(&a[1])).unwrap();
        Some(tensorhive::engine::Engine::new(m2, ctx, false, 0).unwrap())
    } else {
        None
    };

    let refr = RefCell::new(Ref {
        kc: vec![vec![0f32; ctx * kv_dim]; cfg.n_layer],
        vc: vec![vec![0f32; ctx * kv_dim]; cfg.n_layer],
        kv_dim,
        model: model.clone(),
    });

    let outname = if multi { "r0multi.jsonl" } else { "r0out.jsonl" };
    let mut out = std::io::BufWriter::new(std::fs::File::create(outname).unwrap());
    use std::io::Write;
    let total_positions = ids.len() + npos;
    let mut pos = 0usize;
    let mut token = ids[0];
    let mut experimented = 0usize;
    while pos < total_positions {
        if pos < ids.len() {
            token = ids[pos];
        }
        // ---- teacher forward, writing shared KV
        let (logits, cap) = {
            let mut r = refr.borrow_mut();
            let mut x = model.embedding(token).unwrap();
            if cfg.embedding_scale != 1.0 {
                for v in x.iter_mut() {
                    *v *= cfg.embedding_scale;
                }
            }
            let mut capture = None;
            let mut hidden_trace = Vec::new();
            for l in 0..cfg.n_layer {
                let x_in = if l == layer { x.clone() } else { Vec::new() };
                let o = r.attention(l, &x, pos, true);
                for i in 0..cfg.n_embd {
                    x[i] += o[i];
                }
                let z = rmsnorm(&x, model.small(&format!("blk.{l}.ffn_norm.weight")).unwrap(), cfg.eps);
                let (probs, order) = r.route(l, &z);
                if l == layer {
                    capture = Some((x_in, x.clone(), z.clone(), probs.clone(), order.clone()));
                }
                let outs: Vec<Vec<f32>> = order.iter().map(|&e| r.expert_out(l, e, &z)).collect();
                let mut moe = vec![0f32; cfg.n_embd];
                let norm: f32 = if cfg.expert_weights_norm {
                    let s: f32 = order.iter().map(|&e| probs[e]).sum();
                    if s > 0.0 { s } else { 1.0 }
                } else {
                    1.0
                };
                for (oi, oout) in order.iter().zip(&outs) {
                    let w = probs[*oi] * cfg.expert_weights_scale / norm;
                    for i in 0..cfg.n_embd {
                        moe[i] += w * oout[i];
                    }
                }
                if let Some(pn) = model.small(&format!("blk.{l}.post_ffw_norm.weight")) {
                    moe = rmsnorm(&moe, pn, cfg.eps);
                }
                for i in 0..cfg.n_embd {
                    x[i] += moe[i];
                }
                if validate {
                    hidden_trace.push((l, x.clone()));
                }
            }
            if validate {
                for (l, h) in hidden_trace {
                    let mut f = std::fs::File::create(format!("ref_hidden_l{l}_p{pos}.bin")).unwrap();
                    for v in &h {
                        f.write_all(&v.to_le_bytes()).unwrap();
                    }
                }
            }
            let lg = r.head(&x);
            (lg, capture)
        };
        // greedy continuation
        let next = logits.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i as u32).unwrap();

        if let Some(eng) = engine.as_mut() {
            let el = eng.forward(token).unwrap();
            let dot: f64 = logits.iter().zip(&el).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
            let n1: f64 = logits.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
            let n2: f64 = el.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
            let cos = dot / (n1 * n2).max(1e-30);
            let maxd = logits.iter().zip(&el).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let etop = el.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i as u32).unwrap();
            let kl = kl_vocab(&el, &logits);
            eprintln!("[selftest] pos {pos} cos={cos:.6} maxdiff={maxd:.4} kl_eng_ref={kl:.2e} top1 ref={next} eng={etop} {}", 
                if next == etop { "MATCH" } else { "MISMATCH" });
        }

        // ---- compounding-law mode: joint greedy substitution at layer sets
        if pos >= ids.len() && multi {
            let mut r = refr.borrow_mut();
            let (x_in, _u, _z, _p, _o) = cap.clone().unwrap();
            let l2 = (layer + 8).min(cfg.n_layer - 2);
            let mut configs: Vec<(String, std::collections::HashSet<usize>)> = Vec::new();
            configs.push(("ctrl".into(), std::collections::HashSet::new()));
            let s1: std::collections::HashSet<usize> = [layer].into_iter().collect();
            configs.push((format!("s{layer}"), s1.clone()));
            let s2set: std::collections::HashSet<usize> = [l2].into_iter().collect();
            configs.push((format!("s{l2}"), s2set.clone()));
            let mut pair = s1.clone();
            pair.insert(l2);
            configs.push((format!("p{layer}_{l2}"), pair));
            for span in [2usize, 4, 8] {
                let s: std::collections::HashSet<usize> = (0..span)
                    .map(|d| layer + d)
                    .filter(|&ll| ll + 1 < cfg.n_layer)
                    .collect();
                configs.push((format!("c{span}"), s));
            }
            let mut fields = Vec::new();
            for (name, set) in &configs {
                let bl = r.downstream(x_in.clone(), pos, layer, set);
                let kl = kl_vocab(&logits, &bl);
                fields.push(format!("\"{}\":{:.5}", name, kl));
            }
            let rec = format!("{{\"pos\":{pos},{}}}", fields.join(","));
            writeln!(out, "{rec}").unwrap();
            out.flush().unwrap();
            eprintln!("[multi] pos {pos} {}", fields.join(" "));
            experimented += 1;
            token = next;
            pos += 1;
            continue;
        }

        // ---- R0 experiment at decode positions only
        if pos >= ids.len() {
            let (_xin, u, z, probs, order) = cap.unwrap();
            let mut r = refr.borrow_mut();
            // all 8 expert outputs once
            let outs: Vec<Vec<f32>> = (0..cfg.n_expert).map(|e| r.expert_out(layer, e, &z)).collect();
            // actions: 8 singles + all unordered pairs
            let mut actions: Vec<Vec<usize>> = (0..cfg.n_expert).map(|e| vec![e]).collect();
            for i in 0..cfg.n_expert {
                for j in (i + 1)..cfg.n_expert {
                    actions.push(vec![i, j]);
                }
            }
            let mut kls = Vec::new();
            for act in &actions {
                let moe = r.combine(&probs, act, &outs);
                let mut y = u.clone();
                for i in 0..cfg.n_embd {
                    y[i] += moe[i];
                }
                let bl = r.downstream(y, pos, layer + 1, &std::collections::HashSet::new());
                kls.push(kl_vocab(&logits, &bl));
            }
            // control: original pair must reproduce the teacher (~0 KL)
            let mut orig = order.clone();
            orig.sort_unstable();
            let ctrl_idx = actions.iter().position(|ac| {
                if ac.len() != order.len() {
                    return false;
                }
                let mut s = ac.clone();
                s.sort_unstable();
                s == orig
            });
            let ctrl_kl = ctrl_idx.map(|i| kls[i]).unwrap_or(f64::NAN);
            // oracle aggregates
            let single_kls: Vec<f64> = kls[..cfg.n_expert].to_vec();
            let best_single = single_kls.iter().enumerate().min_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap();
            let pair_start = cfg.n_expert;
            let mut best_pair = (usize::MAX, usize::MAX, f64::INFINITY);
            for (ai, act) in actions[pair_start..].iter().enumerate() {
                let mut s = act.clone();
                s.sort_unstable();
                let mut o = order.clone();
                o.sort_unstable();
                if kls[pair_start + ai] < best_pair.2 && s != o {
                    best_pair = (act[0], act[1], kls[pair_start + ai]);
                }
            }
            let rec = jsonl(pos, token, next, &probs, &order, ctrl_kl,
                            best_single.0, *best_single.1, &single_kls,
                            &actions[pair_start..], &kls[pair_start..]);
            writeln!(out, "{rec}").unwrap();
            out.flush().unwrap();
            experimented += 1;
            eprintln!("[r0] pos {pos} ctrl_kl={ctrl_kl:.2e} best_single=e{}@{:.4} best_pair={}{}@{:.4} orig_pair={:?}",
                best_single.0, best_single.1, best_pair.0, best_pair.1, best_pair.2, order);
        }
        token = next;
        pos += 1;
    }
    eprintln!("[r0] done, {experimented} positions in r0out.jsonl");
}

#[allow(clippy::too_many_arguments)]
fn jsonl(pos: usize, token: u32, next: u32, probs: &[f32], order: &[usize],
         ctrl: f64, be: usize, bk: f64, singles: &[f64],
         pair_actions: &[Vec<usize>], pair_kls: &[f64]) -> String {
    let pf: Vec<String> = probs.iter().map(|p| format!("{p:.4}")).collect();
    let sf: Vec<String> = singles.iter().map(|k| format!("{k:.5}")).collect();
    let pairs: Vec<String> = pair_actions.iter().zip(pair_kls)
        .map(|(a, k)| format!("\"{},{}\":{:.5}", a[0], a[1], k))
        .collect();
    format!("{{\"pos\":{pos},\"tok\":{token},\"next\":{next},\"p\":[{}],\"order\":{:?},\"ctrl\":{ctrl:.3e},\"best_single\":[{be},{bk:.5}],\"singles\":[{}],\"pairs\":{{{}}}}}",
        pf.join(","), order, sf.join(","), pairs.join(","))
}
