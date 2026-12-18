// Tie hypothesis probe (docs/LEARNED-CONTROLLER-RU.md R0.25 knife68 result):
// position 68's KL~5 explosion is purely local. Hypothesis: substitution is
// dangerous where the router's top-2 split is near-tie -- cutting e2 then
// redistributes ~half the mixture mass into e1, a large perturbation; where
// p1 dominates, the cut is cheap. If confirmed, the dominance ratio
// r = p1/(p1+p2) is a zero-cost risk signal available at runtime BEFORE the
// substitution decision -- the natural input feature for a learned
// abstention controller.
//
// One teacher pass over the standard research prompt, tap on, export
// per-position router statistics aggregated across MoE layers.
//
//   tieprobe <model.gguf> [npos]
// Output: tieprobe.jsonl rows {"pos","mean_ratio","min_ratio","frac_tie",
//   "mean_mass","mean_entropy","n_layers"}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::RefFwd;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: tieprobe <model.gguf> [npos]");
        std::process::exit(2);
    }
    let npos: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(40);
    let prompt = concat!(
        "The history of the steam engine begins in the first century with simple devices. ",
        "Centuries later, industrial engineers refined the design until it could power ",
        "factories, ships, and trains across entire continents. One important aspect");
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let mut ids = model.tok.encode(prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();
    let total = plen + npos;
    eprintln!("[tieprobe] prompt {plen}, {npos} positions");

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
    let n_layers = rows.iter().map(|r| r.l).max().unwrap_or(0) + 1;
    eprintln!("[tieprobe] tapped {} rows over {} layers", rows.len(), n_layers);

    let mut out = String::new();
    for pos in plen.saturating_sub(1)..total {
        let mut ratios = Vec::new();
        let mut masses = Vec::new();
        let mut ents = Vec::new();
        for r in rows.iter().filter(|r| r.pos == pos) {
            let p1 = r.probs[r.order[0]];
            let p2 = if r.order.len() > 1 { r.probs[r.order[1]] } else { 0.0 };
            if p1 + p2 > 1e-9 {
                ratios.push(p1 / (p1 + p2));
                masses.push(p1 + p2);
            }
            let ent: f32 = r.probs.iter().filter(|&&p| p > 0.0)
                .map(|&p| -p * p.ln()).sum::<f32>();
            ents.push(ent);
        }
        if ratios.is_empty() {
            continue;
        }
        let mean_ratio = ratios.iter().sum::<f32>() / ratios.len() as f32;
        let min_ratio = ratios.iter().cloned().fold(1.0f32, f32::min);
        let frac_tie = ratios.iter().filter(|&&r| r < 0.65).count() as f32 / ratios.len() as f32;
        let mean_mass = masses.iter().sum::<f32>() / masses.len() as f32;
        let mean_ent = ents.iter().sum::<f32>() / ents.len() as f32;
        out.push_str(&format!(
            "{{\"pos\":{},\"mean_ratio\":{:.4},\"min_ratio\":{:.4},\"frac_tie\":{:.4},\"mean_mass\":{:.4},\"mean_entropy\":{:.4},\"n_layers\":{}}}\n",
            pos, mean_ratio, min_ratio, frac_tie, mean_mass, mean_ent, ratios.len()));
    }
    std::fs::write("tieprobe.jsonl", out).unwrap();
    eprintln!("[tieprobe] wrote tieprobe.jsonl");
}
