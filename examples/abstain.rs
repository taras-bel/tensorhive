// Oracle-abstention experiment (docs/LEARNED-CONTROLLER-RU.md R0.5 sequel):
// if the quality collapse is driven by argmax flips at fragile positions,
// does suspending substitution at those positions preserve generation?
//
// Rules compared (free-running student, blanket top-1 substitution):
//   oracle-e2 / oracle-e1: abstain where teacher entropy exceeds 2.0 / 1.0
//   random-matched:        abstain at the same NUMBER of random positions
//                          (controls for mere substitution-count reduction)
//   never:                 no abstention, the baseline collapse
//   always:                never substitute (sanity: must survive perfectly)
//
// Survival = positions before the first agreement failure. Early stop after
// 6 consecutive misses: the rest is cross-context noise and costs minutes.
//
//   abstain <model.gguf> [n_positions] [prompt]
// Output: abstain.jsonl per-position rows + per-config summary rows.

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::{entropy, kl_vocab, RefFwd};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: abstain <model.gguf> [n_positions] [prompt]");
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
    assert!(cfg.is_moe(), "abstain needs a MoE model");

    let mut ids = model.tok.encode(&prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();
    let ctx = plen + npos + 8;
    eprintln!("[abstain] prompt {plen} tokens, {npos} decode positions");

    // ---- teacher generation: record tokens + per-row entropy
    eprintln!("[abstain] teacher generation");
    let mut teacher = RefFwd::new(model.clone(), ctx);
    let mut t_logits: Vec<Vec<f32>> = Vec::new();
    let mut t_tok: Vec<u32> = Vec::new();
    let total = plen + npos;
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        }
        let (logits, _h) = teacher.forward(tok, pos);
        if pos >= plen - 1 {
            let next = logits.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i as u32).unwrap();
            t_logits.push(logits);
            t_tok.push(next);
            tok = next;
        }
    }
    let rowpos: Vec<usize> = (plen - 1..total).collect();
    let ents: Vec<f64> = t_logits.iter().map(|l| entropy(l)).collect();
    eprintln!("[abstain] teacher entropies: {:?}", ents.iter().take(8).map(|e| (e * 10.0).round() / 10.0).collect::<Vec<_>>());

    // ---- abstention rules as position sets (positions are forward indices)
    let pos_of_row = |ri: usize| rowpos[ri];
    let oracle_set = |thr: f64| -> std::collections::HashSet<usize> {
        ents.iter().enumerate().filter(|(_, &e)| e > thr).map(|(ri, _)| pos_of_row(ri)).collect()
    };
    let oe2 = oracle_set(2.0);
    let oe1 = oracle_set(1.0);
    // deterministic pseudo-random control, same cardinality as oracle-e2
    let mut rndset = std::collections::HashSet::new();
    {
        let mut seed = 0x12345678u64;
        let target = oe2.len();
        while rndset.len() < target {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            rndset.insert(rowpos[(seed as usize) % rowpos.len()]);
        }
    }
    eprintln!("[abstain] oracle-e2 abstains at {} positions, oracle-e1 at {}", oe2.len(), oe1.len());

    let rules: Vec<(&str, std::collections::HashSet<usize>, bool)> = vec![
        ("never", std::collections::HashSet::new(), true),
        ("oracle-e2", oe2, true),
        ("oracle-e1", oe1, true),
        ("random-matched", rndset, true),
        ("always", std::collections::HashSet::new(), false),
    ];

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("abstain.jsonl").unwrap());

    for (name, abst, do_subst) in &rules {
        eprintln!("[abstain] rule {name}");
        let mut stu = RefFwd::new(model.clone(), ctx);
        if *do_subst {
            stu.subst = (0..cfg.n_layer).collect();
        }
        stu.abstain = abst.clone();
        let mut tok = ids[0];
        let mut miss_streak = 0usize;
        let mut first_flip: Option<usize> = None;
        let mut rows_done = 0usize;
        for pos in 0..total {
            if pos < plen {
                tok = ids[pos];
            }
            let (logits, _h) = stu.forward(tok, pos);
            if pos >= plen - 1 {
                let ri = pos - (plen - 1);
                if ri < t_logits.len() {
                    let tl = &t_logits[ri];
                    let kl = kl_vocab(tl, &logits);
                    let s1 = logits.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i as u32).unwrap();
                    let agree = s1 == t_tok[ri];
                    let abstained = abst.contains(&pos);
                    writeln!(out, "{{\"rule\":\"{name}\",\"pos\":{pos},\"kl\":{kl:.4},\"agree\":{},\"abstained\":{}}}", agree as u8, abstained as u8).unwrap();
                    out.flush().unwrap();
                    rows_done += 1;
                    if !agree {
                        if first_flip.is_none() {
                            first_flip = Some(pos);
                        }
                        miss_streak += 1;
                    } else {
                        miss_streak = 0;
                    }
                    if miss_streak >= 6 {
                        eprintln!("[abstain] rule {name}: diverged, early stop at pos {pos}");
                        break;
                    }
                }
            }
            tok = logits.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i as u32).unwrap();
        }
        let surv = first_flip.map(|p| p - (plen - 1)).unwrap_or(rows_done);
        writeln!(out, "{{\"rule\":\"{name}\",\"summary\":true,\"survived\":{surv},\"first_flip\":{}}}",
            first_flip.map(|p| p.to_string()).unwrap_or_else(|| "null".into())).unwrap();
        out.flush().unwrap();
        eprintln!("[abstain] rule {name}: survived {surv} positions, first_flip {first_flip:?}");
    }
    eprintln!("[abstain] done, abstain.jsonl");
}
