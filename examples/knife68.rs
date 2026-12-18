// Knife-edge decomposition at position 68 (docs/LEARNED-CONTROLLER-RU.md
// R0.24): the KL ~5 explosion is dose-invariant -- is it caused locally
// (substitution AT 68) or inherited (polluted KV from earlier substituted
// positions)? Teacher-forced measurement, three student configs:
//   n4        density-1/4 baseline (positions 44,48,...,68 substituted)
//   n4abs68   same but abstain at 68 -- isolates inherited contribution
//   only68    substitution ONLY at 68 -- isolates local contribution
// If n4abs68 collapses the KL at 68, knife-edge prices are locally decidable
// and a "know where not to touch" controller has value even under linear
// erosion elsewhere.
//
//   knife68 <model.gguf> [npos]
// Output: knife68.jsonl rows {"cfg","pos","kl","agree"}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::{kl_vocab, RefFwd};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: knife68 <model.gguf> [npos]");
        std::process::exit(2);
    }
    let npos: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(40);
    let prompt = concat!(
        "The history of the steam engine begins in the first century with simple devices. ",
        "Centuries later, industrial engineers refined the design until it could power ",
        "factories, ships, and trains across entire continents. One important aspect");
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let cfg = model.cfg.clone();
    let mut ids = model.tok.encode(prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();
    let total = plen + npos;
    let ctx = total + 8;
    eprintln!("[knife68] prompt {plen}, {npos} positions, norm={}", cfg.expert_weights_norm);

    // teacher pass: greedy continuation + reference logits
    eprintln!("[knife68] teacher pass");
    let mut teacher = RefFwd::new(model.clone(), ctx);
    let mut t_logits: Vec<Vec<f32>> = Vec::new();
    let mut tt: Vec<u32> = Vec::new();
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        }
        let (logits, _h) = teacher.forward(tok, pos);
        let am = logits.iter().enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i as u32).unwrap();
        if pos >= plen - 1 {
            t_logits.push(logits);
            tt.push(am);
        }
        tok = am;
    }

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("knife68.jsonl").unwrap());
    let q = char::from(34);

    for cfgname in ["n4", "n4abs68", "only68"] {
        eprintln!("[knife68] student {cfgname}");
        let mut stu = RefFwd::new(model.clone(), ctx);
        stu.subst = (0..cfg.n_layer).collect();
        // decode-only baseline: prompt untouched
        stu.abstain = (0..plen).collect();
        match cfgname {
            "n4abs68" => {
                stu.abstain.insert(68);
            }
            "only68" => {
                // abstain everywhere except 68: encode by abstaining all
                // decode positions and removing 68
                for p in plen..total {
                    stu.abstain.insert(p);
                }
                stu.abstain.remove(&68);
            }
            _ => {}
        }
        // positional density control for n4 configs: substitution active
        // only at decode positions with pos % 4 == 0. The subst/abstain
        // mechanism is per-layer-per-position; emulate density by abstaining
        // all positions not divisible by 4.
        if cfgname != "only68" {
            for p in plen..total {
                if p % 4 != 0 {
                    stu.abstain.insert(p);
                }
            }
        }
        stu.kv_copy_prefix_from(&teacher, plen);
        let mut tok = ids[0];
        // positions before plen reproduce the prompt within the student
        // instance (substitution abstained there); decode teacher-forced
        let mut idx = 0usize;
        for pos in 0..total {
            if pos < plen {
                tok = ids[pos];
            } else {
                tok = tt[pos - plen];
            }
            let (logits, _h) = stu.forward(tok, pos);
            if pos >= plen - 1 {
                let kl = kl_vocab(&t_logits[idx], &logits);
                let am = logits.iter().enumerate()
                    .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                    .map(|(i, _)| i as u32).unwrap();
                let agree = (am == tt[idx]) as u32;
                writeln!(out, "{{{q}cfg{q}:{q}{cfgname}{q},{q}pos{q}:{pos},{q}kl{q}:{kl:.6},{q}agree{q}:{agree}}}").unwrap();
                idx += 1;
            }
        }
        out.flush().unwrap();
    }
    eprintln!("[knife68] written knife68.jsonl");
}
