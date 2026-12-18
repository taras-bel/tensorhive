// renorm probe: this gguf carries arch "llama" (llama.cpp conversion of
// mixtral), so the metadata fallback in model.rs never fires:
// expert_weights_norm=false and every expert weight is raw softmax mass.
// HF modeling_mixtral and mistral-inference both renormalize the selected
// weights to sum 1. With per-position gate probs nearly uniform (~0.126),
// raw mode scales the whole MoE contribution to ~25% of reference magnitude.
// Measures:
//   tdiff     KL between renorm-ON teacher and renorm-OFF teacher
//   subst_on  cost of blanket top-1 substitution under renorm-ON
//   subst_off same under renorm-OFF (current production config)
// plus greedy continuations as text for external comparison.
//
//   normprobe <model.gguf> [n_positions]
// Output: normprobe.jsonl rows {"cfg","idx","kl"} / {"cfg","text"}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::{kl_vocab, RefFwd};

struct Pass {
    logits: Vec<Vec<f32>>,
    toks: Vec<u32>,
}

fn run_pass(model: &Arc<Model>, ids: &[u32], npos: usize, subst: bool, force_norm: bool,
            ref_tokens: Option<&[u32]>) -> Pass {
    let cfg = model.cfg.clone();
    let plen = ids.len();
    let total = plen + npos;
    let mut f = RefFwd::new(model.clone(), total + 8);
    f.force_norm = force_norm;
    if subst {
        f.subst = (0..cfg.n_layer).collect();
    }
    let mut logits = Vec::new();
    let mut toks = Vec::new();
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        } else if let Some(rt) = ref_tokens {
            tok = rt[pos - plen];
        }
        let (lg, _h) = f.forward(tok, pos);
        let am = lg.iter().enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i as u32).unwrap();
        if pos >= plen - 1 {
            logits.push(lg);
            toks.push(am);
        }
        tok = am;
    }
    Pass { logits, toks }
}

fn esc(s: &str) -> String {
    let mut r = String::new();
    r.push(char::from(34));
    for c in s.chars() {
        let u = c as u32;
        if u == 34 || u == 92 {
            r.push(char::from(92));
            r.push(c);
        } else if u == 10 {
            r.push(char::from(92));
            r.push('n');
        } else if u == 13 {
            r.push(char::from(92));
            r.push('r');
        } else if u < 32 {
            r.push(char::from(92));
            r.push('u');
            r.push_str(&format!("{:04x}", u));
        } else {
            r.push(c);
        }
    }
    r.push(char::from(34));
    r
}

fn row(cfg: &str, idx: usize, kl: f64) -> String {
    let q = char::from(34);
    format!("{{{q}cfg{q}:{q}{cfg}{q},{q}idx{q}:{idx},{q}kl{q}:{kl:.6}}}")
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: normprobe <model.gguf> [n_positions]");
        std::process::exit(2);
    }
    let npos: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(15);
    let prompt = concat!(
        "The history of the steam engine begins in the first century with simple devices. ",
        "Centuries later, industrial engineers refined the design until it could power ",
        "factories, ships, and trains across entire continents. One important aspect");
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let mut ids = model.tok.encode(prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    eprintln!("[normprobe] prompt {} tokens, {npos} positions", ids.len());

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("normprobe.jsonl").unwrap());

    eprintln!("[normprobe] teacher passes (on/off)");
    let t_on = run_pass(&model, &ids, npos, false, true, None);
    let t_off = run_pass(&model, &ids, npos, false, false, None);
    for i in 0..npos + 1 {
        writeln!(out, "{}", row("tdiff", i, kl_vocab(&t_on.logits[i], &t_off.logits[i]))).unwrap();
    }
    let agree: usize = (0..npos + 1).filter(|&i| t_on.toks[i] == t_off.toks[i]).count();
    eprintln!("[normprobe] teacher on/off argmax agreement {agree}/{}", npos + 1);
    let q = char::from(34);
    writeln!(out, "{{{q}cfg{q}:{q}tagree{q},{q}agree{q}:{agree},{q}n{q}:{}}}", npos + 1).unwrap();

    eprintln!("[normprobe] student passes");
    let s_on = run_pass(&model, &ids, npos, true, true, Some(&t_on.toks));
    for i in 0..npos + 1 {
        writeln!(out, "{}", row("subst_on", i, kl_vocab(&t_on.logits[i], &s_on.logits[i]))).unwrap();
    }
    let s_off = run_pass(&model, &ids, npos, true, false, Some(&t_off.toks));
    for i in 0..npos + 1 {
        writeln!(out, "{}", row("subst_off", i, kl_vocab(&t_off.logits[i], &s_off.logits[i]))).unwrap();
    }
    let dec = |toks: &[u32]| -> String {
        toks.iter().map(|&t| model.tok.decode(&[t])).collect::<Vec<_>>().join("")
    };
    for (name, toks) in [("text_on", &t_on.toks), ("text_off", &t_off.toks),
                         ("text_son", &s_on.toks), ("text_soff", &s_off.toks)] {
        writeln!(out, "{{{q}cfg{q}:{q}{name}{q},{q}text{q}:{}}}", esc(&dec(toks))).unwrap();
    }
    out.flush().unwrap();
    eprintln!("[normprobe] written normprobe.jsonl");
}
