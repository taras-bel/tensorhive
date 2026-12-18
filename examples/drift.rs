// Drift-trajectory experiment (docs/LEARNED-CONTROLLER-RU.md): does the error
// of locally-cheap expert substitution stay bounded under continued
// autoregressive computation? Teacher-forced and free-running KL trajectories
// per position, per substitution config.
//
//   mode B (teacher-forced): teacher tokens, student-built KV -- isolates
//       compute-history corruption from token drift. blanket-top1 here should
//       reproduce the known steady-state KL ~2.65 if that number was
//       teacher-forced too.
//   mode C (free-running): student tokens, student KV -- the deployment
//       regime; positions are compared by index, KL is exact only while the
//       student still agrees with the teacher's tokens.
//
// Configs: teacher (zero control), blanket, early (0..19), late (37..56),
// spread (every even layer). 40 decode positions each.
//
//   drift <model.gguf> [n_positions] [prompt]
//
// Output: drift.jsonl -- one row per config/mode/position with kl, agreement,
// hidden cosine, relative residual diff, entropies. Incremental flush.

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::{entropy, kl_vocab, RefFwd};

struct Config {
    name: &'static str,
    layers: std::collections::HashSet<usize>,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: drift <model.gguf> [n_positions] [prompt]");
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
    assert!(cfg.is_moe(), "drift needs a MoE model");

    let mut ids = model.tok.encode(&prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();
    let ctx = plen + npos + 8;
    eprintln!("[drift] prompt {plen} tokens, {npos} decode positions, ctx {ctx}");

    let mut configs: Vec<Config> = Vec::new();
    configs.push(Config { name: "teacher", layers: std::collections::HashSet::new() });
    configs.push(Config { name: "blanket", layers: (0..cfg.n_layer).collect() });
    configs.push(Config { name: "early", layers: (0..20).collect() });
    configs.push(Config { name: "late", layers: (37..cfg.n_layer).collect() });
    configs.push(Config { name: "spread", layers: (0..cfg.n_layer).step_by(2).collect() });

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("drift.jsonl").unwrap());

    // ---- phase 1: teacher greedy generation, recording logits/hidden per position
    eprintln!("[drift] phase 1: teacher generation");
    let mut teacher = RefFwd::new(model.clone(), ctx);
    let mut t_tok: Vec<u32> = Vec::new();       // tokens at positions plen..
    let mut t_logits: Vec<Vec<f32>> = Vec::new();
    let mut t_hidden: Vec<Vec<f32>> = Vec::new();
    let mut tok = ids[0];
    let total = plen + npos;
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        }
        let (logits, hidden) = teacher.forward(tok, pos);
        if pos >= plen - 1 {
            // logits at pos predict the token at pos+1; record from the last
            // prompt position onwards so decode position t pairs correctly
            t_logits.push(logits.clone());
            t_hidden.push(hidden);
        }
        let next = logits.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i as u32).unwrap();
        if pos >= plen - 1 {
            t_tok.push(next);
        }
        tok = next;
        if pos % 20 == 0 {
            eprintln!("[drift] teacher pos {pos}/{total}");
        }
    }
    // the teacher sequence the student is forced on: prompt + teacher continuation
    let mut forced = ids.clone();
    forced.extend_from_slice(&t_tok[..npos.min(t_tok.len())]);
    eprintln!("[drift] teacher continuation: {:?} ({} tokens)", &t_tok[..6.min(t_tok.len())], t_tok.len());

    // helper: row writer
    let mut emit = |out: &mut std::io::BufWriter<std::fs::File>, cfgname: &str, mode: &str, pos: usize,
                    kl: f64, agree: bool, cos: f64, reln: f64, et: f64, es: f64, ts: u32, tt: u32, nsub: usize| {
        writeln!(out, "{{\"cfg\":\"{cfgname}\",\"mode\":\"{mode}\",\"pos\":{pos},\"kl\":{kl:.5},\"agree\":{},\"cos\":{cos:.5},\"relnorm\":{reln:.5},\"ent_t\":{et:.3},\"ent_s\":{es:.3},\"tok_s\":{ts},\"tok_t\":{tt},\"nsubst\":{nsub}}}", agree as u8).unwrap();
        out.flush().unwrap();
    };

    // ---- phase 2/3 per config
    for c in &configs {
        let nsub = c.layers.len();
        // mode B: teacher-forced tokens, student KV
        eprintln!("[drift] config {} mode B ({} subst layers)", c.name, nsub);
        let mut stu = RefFwd::new(model.clone(), ctx);
        stu.subst = c.layers.clone();
        for pos in 0..total {
            let token = forced[pos];
            let (logits, hidden) = stu.forward(token, pos);
            if pos >= plen - 1 {
                let ti = pos - (plen - 1);
                if ti < t_logits.len() {
                    let tl = &t_logits[ti];
                    let kl = kl_vocab(tl, &logits);
                    let s1 = logits.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i as u32).unwrap();
                    let t1 = tl.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i as u32).unwrap();
                    let th = &t_hidden[ti];
                    let dot: f64 = hidden.iter().zip(th).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
                    let n1: f64 = hidden.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
                    let n2: f64 = th.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
                    let cos = dot / (n1 * n2).max(1e-30);
                    let df: f64 = hidden.iter().zip(th).map(|(x, y)| { let d = *x as f64 - *y as f64; d * d }).sum::<f64>().sqrt();
                    emit(&mut out, c.name, "B", pos, kl, s1 == t1, cos, df / n2.max(1e-30),
                         entropy(tl), entropy(&logits), s1, t1, nsub);
                }
            }
        }
        // mode C: free-running student generation
        eprintln!("[drift] config {} mode C", c.name);
        let mut stu = RefFwd::new(model.clone(), ctx);
        stu.subst = c.layers.clone();
        let mut tok = ids[0];
        for pos in 0..total {
            if pos < plen {
                tok = ids[pos];
            }
            let (logits, hidden) = stu.forward(tok, pos);
            if pos >= plen - 1 {
                let ti = pos - (plen - 1);
                if ti < t_logits.len() {
                    let tl = &t_logits[ti];
                    let kl = kl_vocab(tl, &logits);
                    let s1 = logits.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i as u32).unwrap();
                    let t1 = tl.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i as u32).unwrap();
                    let th = &t_hidden[ti];
                    let dot: f64 = hidden.iter().zip(th).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
                    let n1: f64 = hidden.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
                    let n2: f64 = th.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
                    let cos = dot / (n1 * n2).max(1e-30);
                    let df: f64 = hidden.iter().zip(th).map(|(x, y)| { let d = *x as f64 - *y as f64; d * d }).sum::<f64>().sqrt();
                    emit(&mut out, c.name, "C", pos, kl, s1 == t1, cos, df / n2.max(1e-30),
                         entropy(tl), entropy(&logits), s1, t1, nsub);
                }
            }
            tok = logits.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).map(|(i, _)| i as u32).unwrap();
        }
        eprintln!("[drift] config {} done", c.name);
    }
    eprintln!("[drift] all done, drift.jsonl");
}
