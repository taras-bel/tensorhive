// Mean-ablation compensation test (docs/LEARNED-CONTROLLER-RU.md):
// when substitution drops the second routed expert, replace its contribution
// with the expert's mean output (calibrated in-distribution) instead of zero.
// If the perturbation is mostly the missing mean, compensation should cut the
// teacher-forced KL per substituted position substantially.
//
//   pass 1: teacher greedy pass with collect=true (calibration + reference)
//   pass 2: student blanket teacher-forced, plain substitution (baseline)
//   pass 3: student blanket teacher-forced, compensated substitution
//
//   comptest <model.gguf> [n_positions] [prompt]
// Output: comptest.jsonl rows {"cfg":"plain"|"comp","pos","kl","agree"}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::{kl_vocab, RefFwd};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: comptest <model.gguf> [n_positions] [prompt]");
        std::process::exit(2);
    }
    let npos: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(40);
    let prompt = a.get(3).cloned().unwrap_or_else(|| {
        "The history of the steam engine begins in the first century with simple devices. \
         Centuries later, industrial engineers refined the design until it could power \
         factories, ships, and trains across entire continents. One important aspect".to_string()
    });
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let cfg = model.cfg.clone();
    assert!(cfg.is_moe(), "comptest needs a MoE model");

    let mut ids = model.tok.encode(&prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();
    let ctx = plen + npos + 8;
    let total = plen + npos;
    eprintln!("[comptest] prompt {plen} tokens, {npos} decode positions");

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("comptest.jsonl").unwrap());

    // ---- pass 1: teacher + calibration collection
    eprintln!("[comptest] teacher+calibration pass");
    let mut teacher = RefFwd::new(model.clone(), ctx);
    teacher.collect = true;
    let mut t_logits: Vec<Vec<f32>> = Vec::new();
    let mut tt: Vec<u32> = Vec::new();
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        }
        let (logits, _h) = teacher.forward(tok, pos);
        let am = logits
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap();
        if pos >= plen - 1 {
            t_logits.push(logits);
            tt.push(am);
        }
        tok = am;
    }
    let means = teacher.comp_means();
    let nonzero = means
        .iter()
        .flatten()
        .filter(|v| v.iter().any(|&x| x != 0.0))
        .count();
    eprintln!("[comptest] calibration: {nonzero} of {} expert slots have means", means.len() * 16);

    // ---- passes 2/3: plain vs compensated substitution, teacher-forced
    for comp in [false, true] {
        let name = if comp { "comp" } else { "plain" };
        eprintln!("[comptest] {name} pass");
        let mut stu = RefFwd::new(model.clone(), ctx);
        stu.subst = (0..cfg.n_layer).collect();
        if comp {
            stu.comp = Some(means.clone());
        }
        let mut tok = ids[0];
        for pos in 0..total {
            if pos < plen {
                tok = ids[pos];
            } else {
                tok = tt[pos - plen];
            }
            let (logits, _h) = stu.forward(tok, pos);
            if pos >= plen - 1 {
                let ri = pos - (plen - 1);
                if ri < t_logits.len() {
                    let kl = kl_vocab(&t_logits[ri], &logits);
                    let am = logits
                        .iter()
                        .enumerate()
                        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                        .map(|(i, _)| i as u32)
                        .unwrap();
                    let agree = (Some(am) == tt.get(ri).copied()) as u8;
                    writeln!(out, "{{\"cfg\":\"{name}\",\"pos\":{pos},\"kl\":{kl:.5},\"agree\":{agree}}}").unwrap();
                }
            }
        }
        out.flush().unwrap();
    }
    eprintln!("[comptest] done, comptest.jsonl");
}
