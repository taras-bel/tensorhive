// Oracle mixture-error probe (docs/LEARNED-CONTROLLER-RU.md R0.28 followup):
// router statistics failed to predict knife-edge positions. Next candidate:
// the actual perturbation magnitude of the substitution at each position --
// err = || correct_mix - subst_mix || per MoE layer, computable analytically
// from a single tapped teacher pass:
//   correct = (p1*E1 + p2*E2)/(p1+p2) * scale      [renorm reference]
//   subst   = E1 * scale                            [top-1 truncation: w=p1/p1=1]
//   err     = || correct - subst || = scale * p2/(p1+p2) * ||E2 - E1||
// If err@68 is extreme, the knife is an oracle-magnitude phenomenon; if not,
// the explosion is downstream sensitivity (decision-boundary/circuit), which
// no input-side error metric can predict.
//
//   oraprobe <model.gguf> [npos]
// Output: oraprobe.jsonl rows {"pos","err_mean","err_max","relerr_mean",
//   "relerr_max","e12cos_mean","n_layers"}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::RefFwd;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: oraprobe <model.gguf> [npos]");
        std::process::exit(2);
    }
    let npos: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(40);
    let prompt = concat!(
        "The history of the steam engine begins in the first century with simple devices. ",
        "Centuries later, industrial engineers refined the design until it could power ",
        "factories, ships, and trains across entire continents. One important aspect");
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let scale = model.cfg.expert_weights_scale;
    let mut ids = model.tok.encode(prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();
    let total = plen + npos;
    eprintln!("[oraprobe] prompt {plen}, {npos} positions, scale {scale}");

    let mut f = RefFwd::new(model.clone(), total + 8);
    f.tap = true;
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        }
        let (logits, _h) = f.forward(tok, pos);
        tok = logits.iter().enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i as u32).unwrap();
    }

    let rows = f.tap_rows.borrow();
    eprintln!("[oraprobe] tapped {} rows", rows.len());

    let mut out = String::new();
    for pos in plen.saturating_sub(1)..total {
        let mut errs = Vec::new();
        let mut rels = Vec::new();
        let mut coss = Vec::new();
        for r in rows.iter().filter(|r| r.pos == pos) {
            if r.order.len() < 2 || r.outs.len() < 2 {
                continue;
            }
            let p1 = r.probs[r.order[0]];
            let p2 = r.probs[r.order[1]];
            let s = p1 + p2;
            if s < 1e-9 {
                continue;
            }
            let (o1, o2) = (&r.outs[0], &r.outs[1]);
            // correct - subst = scale * p2/s * (o2 - o1)  [elementwise]
            let mut e2sum = 0f64;
            let mut c2sum = 0f64;
            let mut d12 = 0f64;
            let mut n1 = 0f64;
            let mut n2 = 0f64;
            for i in 0..o1.len() {
                let d = (o2[i] - o1[i]) as f64;
                let coeff = (scale * p2 / s) as f64;
                e2sum += coeff * coeff * d * d;
                let corr_i = ((p1 * o1[i] + p2 * o2[i]) / s * scale) as f64;
                c2sum += corr_i * corr_i;
                d12 += (o1[i] as f64) * (o2[i] as f64);
                n1 += (o1[i] as f64) * (o1[i] as f64);
                n2 += (o2[i] as f64) * (o2[i] as f64);
            }
            let err = e2sum.sqrt();
            errs.push(err);
            rels.push(err / c2sum.sqrt().max(1e-30));
            coss.push(d12 / (n1.sqrt() * n2.sqrt()).max(1e-30));
        }
        if errs.is_empty() {
            continue;
        }
        let em = errs.iter().sum::<f64>() / errs.len() as f64;
        let ex = errs.iter().cloned().fold(0.0f64, f64::max);
        let rm = rels.iter().sum::<f64>() / rels.len() as f64;
        let rx = rels.iter().cloned().fold(0.0f64, f64::max);
        let cm = coss.iter().sum::<f64>() / coss.len() as f64;
        out.push_str(&format!(
            "{{\"pos\":{},\"err_mean\":{:.4},\"err_max\":{:.4},\"relerr_mean\":{:.4},\"relerr_max\":{:.4},\"e12cos_mean\":{:.4},\"n_layers\":{}}}\n",
            pos, em, ex, rm, rx, cm, errs.len()));
    }
    std::fs::write("oraprobe.jsonl", out).unwrap();
    eprintln!("[oraprobe] wrote oraprobe.jsonl");

    // entropy comparison: teacher greedy tokens collected first, then a
    // teacher-forced n4 student pass on the same continuation — tests the
    // hyperconfidence mechanism (entropy collapse at knife-edge positions)
    let mut tf_tokens: Vec<u32> = Vec::new();
    let mut tprobs: Vec<Vec<f32>> = Vec::new();
    {
        let mut f = RefFwd::new(model.clone(), total + 8);
        let mut tok = ids[0];
        for pos in 0..total {
            if pos < plen {
                tok = ids[pos];
            }
            let (logits, _h) = f.forward(tok, pos);
            let am = logits.iter().enumerate()
                .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                .map(|(i, _)| i as u32).unwrap();
            if pos >= plen - 1 {
                let mut probs = logits.clone();
                tensorhive::reffwd::softmax(&mut probs);
                tprobs.push(probs);
                tf_tokens.push(am);
            }
            tok = am;
        }
    }
    let mut sprobs: Vec<Vec<f32>> = Vec::new();
    {
        let mut f = RefFwd::new(model.clone(), total + 8);
        f.subst = (0..model.cfg.n_layer).collect();
        f.abstain = (0..=total).filter(|&pp| pp % 4 != 0 || pp < plen).collect();
        let mut tok = ids[0];
        for pos in 0..total {
            if pos < plen {
                tok = ids[pos];
            } else {
                tok = tf_tokens[pos - plen];
            }
            let (logits, _h) = f.forward(tok, pos);
            if pos >= plen - 1 {
                let mut probs = logits.clone();
                tensorhive::reffwd::softmax(&mut probs);
                sprobs.push(probs);
            }
        }
    }
    let mut out2 = String::new();
    for (i, (pt, ps)) in tprobs.iter().zip(sprobs.iter()).enumerate() {
        let pos = plen - 1 + i;
        let ent = |p: &Vec<f32>| -> f64 {
            p.iter().filter(|&&x| x > 0.0).map(|&x| -(x as f64) * (x as f64).ln()).sum::<f64>()
        };
        out2.push_str(&format!(
            "{{\"pos\":{},\"ent_t\":{:.4},\"ent_s\":{:.4},\"peak_t\":{:.5},\"peak_s\":{:.5}}}
",
            pos, ent(pt), ent(ps),
            pt.iter().cloned().fold(0.0f32, f32::max),
            ps.iter().cloned().fold(0.0f32, f32::max)));
    }
    std::fs::write("oraent.jsonl", out2).unwrap();
    eprintln!("[oraprobe] wrote oraent.jsonl");
}
