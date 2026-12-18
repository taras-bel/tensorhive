// Dose-response test of the linear-accumulation law (docs/LEARNED-CONTROLLER-RU.md):
// if per-position pollution is additive, teacher-forced KL at substitution
// density 1/N should scale as ~1/N of the blanket density.
//
// Configs: substitute at all layers but only at positions with pos % N == 0
//   N=1  blanket (every position incl. prompt)
//   N=2  half density
//   N=4  quarter density
//   N=0  control (no substitution) -- must be exactly 0
// All teacher-forced over the same continuation, student KV.
//
//   doseresp <model.gguf> [n_positions] [prompt]
// Output: doseresp.jsonl rows {"cfg":"n2","pos","kl","agree"}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::{kl_vocab, RefFwd};


// comma-separated config filter (DOSERESP_ONLY=deconly,n4); empty = all
fn wanted(name: &str) -> bool {
    match std::env::var("DOSERESP_ONLY") {
        Ok(f) if !f.is_empty() => f.split(',').any(|c| c.trim() == name),
        _ => true,
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: doseresp <model.gguf> [n_positions] [prompt]");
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
    assert!(cfg.is_moe(), "doseresp needs a MoE model");

    let mut ids = model.tok.encode(&prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();
    let ctx = plen + npos + 8;
    let total = plen + npos;
    eprintln!("[doseresp] prompt {plen} tokens, {npos} decode positions");

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("doseresp.jsonl").unwrap());

    // teacher pass: greedy continuation + reference logits
    eprintln!("[doseresp] teacher pass");
    let mut teacher = RefFwd::new(model.clone(), ctx);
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

    // deployment-realistic config: substitute only during decode, never in
    // the prompt -- prefill is a one-time batch cost, and early positions
    // are the most fragile ones
    if wanted("deconly") {
        let mut stu = RefFwd::new(model.clone(), ctx);
        stu.subst = (0..cfg.n_layer).collect();
        stu.abstain = (0..plen).collect();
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
                    writeln!(out, "{{\"cfg\":\"deconly\",\"pos\":{pos},\"kl\":{kl:.5},\"agree\":{agree}}}").unwrap();
                }
            }
        }
        out.flush().unwrap();
    }

    // blanket-everywhere n=1 for the prompt-pollution comparison
    if wanted("ball") {
    eprintln!("[doseresp] blanket incl. prompt");
        let mut stu = RefFwd::new(model.clone(), ctx);
        stu.subst = (0..cfg.n_layer).collect();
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
                    writeln!(out, "{{\"cfg\":\"ball\",\"pos\":{pos},\"kl\":{kl:.5},\"agree\":0}}").unwrap();
                }
            }
        }
        out.flush().unwrap();
    }

    for n in [4usize, 2] {
        if !wanted(&format!("n{n}")) { continue; }
        eprintln!("[doseresp] density 1/{n}");
        let mut stu = RefFwd::new(model.clone(), ctx);
        stu.subst = (0..cfg.n_layer).collect();
        // abstain everywhere except positions divisible by n;
        // prompt positions never substituted: the dose law is about decode density
        stu.abstain = (0..=total).filter(|&p| p % n != 0 || p < plen).collect();
        let mut tok = ids[0];
        for pos in 0..total {
            if pos < plen {
                tok = ids[pos];
            } else {
                tok = tt[pos - plen]; // teacher-forced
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
                    writeln!(out, "{{\"cfg\":\"n{n}\",\"pos\":{pos},\"kl\":{kl:.5},\"agree\":{agree}}}").unwrap();
                }
            }
        }
        out.flush().unwrap();
    }
    eprintln!("[doseresp] done, doseresp.jsonl");
}
