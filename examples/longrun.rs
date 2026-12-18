// Long-horizon free-running test (docs/LEARNED-CONTROLLER-RU.md):
// the remaining risk after on-policy fidelity: does the student's diverged
// trajectory degenerate (repetition loops, topic loss) at 100+ tokens?
// Degeneration in greedy decoding typically appears beyond the 20-30 token
// window of the onpolicy experiment.
//
// Two passes only (teacher greedy vs student free-running blanket top-1),
// texts + online repetition statistics dumped.
//
//   longrun <model.gguf> [n_positions=100] [prompt]
// Output: longrun.jsonl rows {"type":"text","kind","text","distinct","rep4","ntok"}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::RefFwd;

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn rep_stats(ids: &[u32]) -> (f64, usize) {
    let n = ids.len();
    if n == 0 {
        return (0.0, 0);
    }
    let distinct = ids.iter().collect::<std::collections::HashSet<_>>().len() as f64 / n as f64;
    let mut grams = std::collections::HashMap::new();
    let mut rep = 0usize;
    for w in ids.windows(4) {
        let c = grams.entry(w).or_insert(0usize);
        *c += 1;
        if *c == 2 {
            rep += 1;
        }
    }
    (distinct, rep)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: longrun <model.gguf> [n_positions] [prompt]");
        std::process::exit(2);
    }
    let npos: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(100);
    let prompt = a.get(3).cloned().unwrap_or_else(|| {
        "The history of the steam engine begins in the first century with simple devices. \
         Centuries later, industrial engineers refined the design until it could power \
         factories, ships, and trains across entire continents. One important aspect".to_string()
    });
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let cfg = model.cfg.clone();
    assert!(cfg.is_moe(), "longrun needs a MoE model");

    let mut ids = model.tok.encode(&prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();
    let ctx = plen + npos + 8;
    let total = plen + npos;
    eprintln!("[longrun] prompt {plen} tokens, {npos} decode positions");

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("longrun.jsonl").unwrap());

    let mut all: Vec<(u32, u32)> = Vec::new(); // per decode row: (teacher tok, student tok)
    let mut texts: Vec<(String, Vec<u32>)> = Vec::new();

    for kind in ["teacher", "student"] {
        eprintln!("[longrun] {kind} pass");
        let mut fwd = RefFwd::new(model.clone(), ctx);
        if kind == "student" {
            fwd.subst = (0..cfg.n_layer).collect();
            // decode-only substitution: the deployment-realistic regime
            fwd.abstain = (0..plen).collect();
        }
        let mut gen: Vec<u32> = Vec::new();
        let mut tok = ids[0];
        for pos in 0..total {
            if pos < plen {
                tok = ids[pos];
            }
            let (logits, _h) = fwd.forward(tok, pos);
            let am = argmax(&logits);
            if pos >= plen - 1 {
                gen.push(am);
                if kind == "teacher" {
                    all.push((am, 0));
                } else if let Some(row) = all.get_mut(gen.len() - 1) {
                    row.1 = am;
                }
            }
            tok = am;
        }
        let (distinct, rep4) = rep_stats(&gen);
        let text = model.tok.decode(&gen);
        writeln!(
            out,
            "{{\"type\":\"text\",\"kind\":\"{kind}\",\"text\":{},\"distinct\":{distinct:.3},\"rep4\":{rep4},\"ntok\":{}}}",
            serde_json::json!(text),
            gen.len()
        )
        .unwrap();
        out.flush().unwrap();
        texts.push((kind.to_string(), gen));
    }

    // divergence point + agreement tail
    let div = all.iter().position(|(t, s)| t != s);
    let agree: usize = all.iter().filter(|(t, s)| t == s).count();
    writeln!(
        out,
        "{{\"type\":\"summary\",\"first_divergence\":{},\"agree\":{agree},\"rows\":{}}}",
        div.map(|d| d as i64).unwrap_or(-1),
        all.len()
    )
    .unwrap();
    eprintln!(
        "[longrun] first divergence at row {:?}, token agreement {}/{}",
        div,
        agree,
        all.len()
    );
    eprintln!("[longrun] done, longrun.jsonl");
}
