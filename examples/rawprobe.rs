// Decisive probe for the historical KL 2.65 measurement: was it an artifact
// of the pre-renorm bug fixed in 1cc3b3e (2026-12-15)? Before the fix, gate
// weights were NOT renormalized to sum to 1 over the selected experts, so
// hidden states were systematically scaled down -- by different factors in
// top-2 (sum~0.6-0.9) vs top-1 (single raw prob). The scale ratio compounds
// over 56 layers and inflates KL even with identical routing decisions.
//
// Configs over the same 15 teacher-forced positions:
//   raw    : both passes pre-fix style (no renorm), student blanket top-1
//   normed : same with correct renorm -- control, must reproduce ~0.09
//
//   rawprobe <model.gguf> [n_positions] [prompt]
// Output: rawprobe.jsonl rows {"cfg","pos","kl"}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::{kl_vocab, RefFwd};

fn run_pass(model: &Arc<Model>, ids: &[u32], npos: usize, subst: bool, raw: bool,
            ref_tokens: Option<&[u32]>) -> (Vec<Vec<f32>>, Vec<u32>) {
    let cfg = model.cfg.clone();
    let plen = ids.len();
    let total = plen + npos;
    let mut f = RefFwd::new(model.clone(), total + 8);
    f.raw_weights = raw;
    if subst {
        f.subst = (0..cfg.n_layer).collect();
    }
    let mut logits_out = Vec::new();
    let mut toks = Vec::new();
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        } else if let Some(rt) = ref_tokens {
            tok = rt[pos - plen];
        }
        let (logits, _h) = f.forward(tok, pos);
        let am = logits.iter().enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i as u32).unwrap();
        if pos >= plen - 1 {
            logits_out.push(logits);
            toks.push(am);
        }
        tok = am;
    }
    (logits_out, toks)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: rawprobe <model.gguf> [n_positions] [prompt]");
        std::process::exit(2);
    }
    let npos: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(15);
    let prompt = a.get(3).cloned().unwrap_or_else(|| {
        "The history of the steam engine begins in the first century with simple devices. \
         Centuries later, industrial engineers refined the design until it could power \
         factories, ships, and trains across entire continents. One important aspect".to_string()
    });
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    assert!(model.cfg.is_moe(), "rawprobe needs a MoE model");
    let mut ids = model.tok.encode(&prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    eprintln!("[rawprobe] prompt {} tokens, {npos} positions", ids.len());

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("rawprobe.jsonl").unwrap());

    for raw in [true, false] {
        let cfgname = if raw { "raw" } else { "normed" };
        eprintln!("[rawprobe] {cfgname} passes");
        // reference: teacher top-2 in the SAME weight mode (exact pre-fix reproduction)
        let (tlog, ttok) = run_pass(&model, &ids, npos, false, raw, None);
        // student: blanket top-1 teacher-forced on the teacher's own tokens
        let (slog, _st) = run_pass(&model, &ids, npos, true, raw, Some(&ttok));
        for i in 0..tlog.len().min(slog.len()) {
            let kl = kl_vocab(&tlog[i], &slog[i]);
            let rec = format!("{{\"cfg\":\"{cfgname}\",\"idx\":{i},\"kl\":{kl:.6}}}");
            writeln!(out, "{}", rec).unwrap();
        }
        eprintln!("[rawprobe] {cfgname} done");
    }
    eprintln!("[rawprobe] written rawprobe.jsonl");
}
