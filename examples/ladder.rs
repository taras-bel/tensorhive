// Fidelity-edge ladder (docs/LEARNED-CONTROLLER-RU.md):
// blanket top-1 halves expert MACs at on-policy KL ~0.065 -- where is the
// actual edge? Rungs (decode-only, teacher-forced measurement):
//   t1half    top-1 on even layers only          -- 25% expert-MAC saving
//   t1all     top-1 everywhere                   -- 50%
//   skip12    top-1 everywhere + drop 12% of MoE blocks (interleaved) -- 56%
//   skip25    ... + drop 25%                     -- 62.5%
//   skip50    ... + drop 50%                     -- 75%
// Output: ladder.jsonl rows {"cfg","pos","kl","agree"}
//
//   ladder <model.gguf> [n_positions] [prompt]

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::{kl_vocab, RefFwd};

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: ladder <model.gguf> [n_positions] [prompt]");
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
    assert!(cfg.is_moe(), "ladder needs a MoE model");
    let nl = cfg.n_layer;

    let mut ids = model.tok.encode(&prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();
    let ctx = plen + npos + 8;
    let total = plen + npos;
    eprintln!("[ladder] prompt {plen} tokens, {npos} decode positions");

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("ladder.jsonl").unwrap());

    // teacher pass
    eprintln!("[ladder] teacher pass");
    let mut teacher = RefFwd::new(model.clone(), ctx);
    let mut t_logits: Vec<Vec<f32>> = Vec::new();
    let mut tt: Vec<u32> = Vec::new();
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        }
        let (logits, _h) = teacher.forward(tok, pos);
        let am = argmax(&logits);
        if pos >= plen - 1 {
            t_logits.push(logits);
            tt.push(am);
        }
        tok = am;
    }

    // rung definitions: (name, subst layers, skip layers)
    let spread = |frac: f64| -> Vec<usize> {
        // interleaved layer selection hitting the target fraction
        let n = (nl as f64 * frac).round() as usize;
        if n == 0 {
            return Vec::new();
        }
        let step = nl as f64 / n as f64;
        (0..n).map(|i| (i as f64 * step) as usize).collect()
    };
    let rungs: Vec<(String, Vec<usize>, Vec<usize>)> = vec![
        ("t1half".into(), (0..nl).filter(|l| l % 2 == 0).collect(), vec![]),
        ("t1all".into(), (0..nl).collect(), vec![]),
        ("skip12".into(), (0..nl).collect(), spread(0.12)),
        ("skip25".into(), (0..nl).collect(), spread(0.25)),
        ("skip50".into(), (0..nl).collect(), spread(0.50)),
    ];

    for (name, subst, skip) in &rungs {
        eprintln!("[ladder] rung {name}: subst {} skip {}", subst.len(), skip.len());
        let mut stu = RefFwd::new(model.clone(), ctx);
        stu.subst = subst.iter().copied().collect();
        stu.skip = skip.iter().copied().collect();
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
                    let am = argmax(&logits);
                    let agree = (Some(am) == tt.get(ri).copied()) as u8;
                    writeln!(out, "{{\"cfg\":\"{name}\",\"pos\":{pos},\"kl\":{kl:.5},\"agree\":{agree}}}").unwrap();
                }
            }
        }
        out.flush().unwrap();
    }
    eprintln!("[ladder] done, ladder.jsonl");
}
