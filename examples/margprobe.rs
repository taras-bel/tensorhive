// Margin + controlled-pollution experiment (docs/LEARNED-CONTROLLER-RU.md):
//   (a) flip probability as a function of the teacher margin — is there a
//       moderate-margin band where substitution decides the outcome?
//   (b) decay profile I(d) of ONE isolated position's substitution: fresh
//       instance, teacher KV transplanted up to s-1, substitution at position
//       s only, then clean teacher compute — the causal influence of one
//       polluted position on subsequent margins/logits.
//
// All passes teacher-forced: token drift is not the object here.
//
//   margprobe <model.gguf> [n_positions] [prompt]
// Output: margprobe.jsonl rows:
//   {"type":"blanket","pos","kl","agree","margin_t","margin_s","dmargin"}
//   {"type":"probe","s","d","kl","dmargin","cos","margin_t","margin_s"}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::{kl_vocab, RefFwd};

fn top12(logits: &[f32]) -> (u32, u32, f32) {
    let mut i1 = 0usize;
    let mut i2 = 1usize;
    if logits[i2] > logits[i1] {
        std::mem::swap(&mut i1, &mut i2);
    }
    for (i, &v) in logits.iter().enumerate().skip(2) {
        if v > logits[i1] {
            i2 = i1;
            i1 = i;
        } else if v > logits[i2] {
            i2 = i;
        }
    }
    (i1 as u32, i2 as u32, logits[i1] - logits[i2])
}

fn cosv(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
    let n1: f64 = a.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
    let n2: f64 = b.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
    dot / (n1 * n2).max(1e-30)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: margprobe <model.gguf> [n_positions] [prompt]");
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
    assert!(cfg.is_moe(), "margprobe needs a MoE model");

    let mut ids = model.tok.encode(&prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();
    let ctx = plen + npos + 8;
    let total = plen + npos;
    eprintln!("[margprobe] prompt {plen} tokens, {npos} decode positions");

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("margprobe.jsonl").unwrap());

    // ---- phase 1: teacher pass, keep the instance for KV transplant
    eprintln!("[margprobe] teacher pass");
    let mut teacher = RefFwd::new(model.clone(), ctx);
    let mut t_logits: Vec<Vec<f32>> = Vec::new();
    let mut t_margins: Vec<(u32, u32, f32)> = Vec::new();
    let mut t_tok: Vec<u32> = Vec::new();
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        }
        let (logits, _h) = teacher.forward(tok, pos);
        let (t1, t2, m) = top12(&logits);
        if pos >= plen - 1 {
            t_logits.push(logits);
            t_margins.push((t1, t2, m));
            t_tok.push(t1);
        }
        tok = t1;
    }
    eprintln!("[margprobe] teacher margins: {:?}", t_margins.iter().take(8).map(|m| (m.2 * 100.0).round() / 100.0).collect::<Vec<_>>());

    // ---- phase 2: blanket teacher-forced (margin response everywhere)
    eprintln!("[margprobe] blanket pass");
    let mut stu = RefFwd::new(model.clone(), ctx);
    stu.subst = (0..cfg.n_layer).collect();
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        }
        // teacher-forcing: use the teacher sequence, not the student's choice
        if pos >= plen {
            tok = t_tok[pos - plen];
        }
        let (logits, _h) = stu.forward(tok, pos);
        if pos >= plen - 1 {
            let ri = pos - (plen - 1);
            if ri < t_logits.len() {
                let (s1, _s2, ms) = top12(&logits);
                let (t1, _t2, mt) = t_margins[ri];
                let kl = kl_vocab(&t_logits[ri], &logits);
                writeln!(out, "{{\"type\":\"blanket\",\"pos\":{pos},\"kl\":{kl:.5},\"agree\":{},\"margin_t\":{mt:.4},\"margin_s\":{ms:.4},\"dmargin\":{:.4},\"top1t\":{t1},\"top1s\":{s1}}}",
                    (s1 == t1) as u8, mt - ms).unwrap();
                out.flush().unwrap();
            }
        }
    }

    // ---- phase 3: isolated single-position probes (skippable for statistics runs)
    let probes: &[usize] = if std::env::var("MARGPROBE_NOPROBES").is_ok() { &[] } else { &[2usize, 8, 14, 20, 26] };
    for &rel in probes {
        let s = plen - 1 + rel; // forward index of the perturbed position
        if s >= total - 6 {
            continue;
        }
        eprintln!("[margprobe] probe at pos {s}");
        let mut probe = RefFwd::new(model.clone(), ctx);
        probe.subst = (0..cfg.n_layer).collect();
        // substitute ONLY at position s: abstain everywhere else
        probe.abstain = (0..=total).filter(|&p| p != s).collect();
        probe.kv_copy_prefix_from(&teacher, s);
        for pos in s..total {
            // teacher-forced tokens
            let token = if pos < plen { ids[pos] } else { t_tok[pos - plen] };
            let (logits, _h) = probe.forward(token, pos);
            if pos >= plen - 1 {
                let ri = pos - (plen - 1);
                if ri < t_logits.len() {
                    let (_s1, _s2, ms) = top12(&logits);
                    let (_t1, _t2, mt) = t_margins[ri];
                    let kl = kl_vocab(&t_logits[ri], &logits);
                    let cos = cosv(&t_logits[ri], &logits);
                    writeln!(out, "{{\"type\":\"probe\",\"s\":{s},\"d\":{},\"pos\":{},\"kl\":{kl:.5},\"dmargin\":{:.4},\"cos\":{cos:.5},\"margin_t\":{mt:.4},\"margin_s\":{ms:.4}}}",
                        pos - s, pos, mt - ms).unwrap();
                    out.flush().unwrap();
                }
            }
        }
    }
    eprintln!("[margprobe] done, margprobe.jsonl");
}
