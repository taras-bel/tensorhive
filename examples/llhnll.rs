// Cross-validation of the renorm fix against llama.cpp WITHOUT rerunning
// llama-cli: teacher-forced NLL of the actual llama-cli continuation
// (generated before the reboot) under the harness teacher in two regimes:
// force_norm on/off. If the fixed regime is the llama.cpp-compatible one,
// it must assign clearly higher likelihood to llama.cpp's own output.
// Also NLL of the norm-off continuation as a control.
//
//   llhnll <model.gguf>
// Output: llhnll.jsonl rows {"cfg","mean_nll","n"}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::RefFwd;

fn nll_of(model: &Arc<Model>, force_norm: bool, prompt_ids: &[u32], cont_ids: &[u32]) -> (f64, usize) {
    let total = prompt_ids.len() + cont_ids.len();
    let mut f = RefFwd::new(model.clone(), total + 8);
    // post-fix semantics: metadata already defaults to norm-on, so the OFF
    // regime must be requested explicitly with raw_weights
    f.force_norm = force_norm;
    f.raw_weights = !force_norm;
    let mut all: Vec<u32> = prompt_ids.to_vec();
    all.extend_from_slice(cont_ids);
    let mut sum = 0.0f64;
    let mut n = 0usize;
    let mut prev_logits: Option<Vec<f32>> = None;
    for pos in 0..total {
        let (logits, _h) = f.forward(all[pos], pos);
        if let Some(pl) = &prev_logits {
            // prediction at pos-1 was for token all[pos]
            if pos >= prompt_ids.len() {
                let t = all[pos] as usize;
                let mx = pl.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + pl.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
                sum += (lse - pl[t]) as f64;
                n += 1;
            }
        }
        prev_logits = Some(logits);
    }
    (sum / n.max(1) as f64, n)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: llhnll <model.gguf>");
        std::process::exit(2);
    }
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let prompt = concat!(
        "The history of the steam engine begins in the first century with simple devices. ",
        "Centuries later, industrial engineers refined the design until it could power ",
        "factories, ships, and trains across entire continents. One important aspect");
    let mut pids = model.tok.encode(prompt);
    if let Some(bos) = model.bos_token() {
        pids.insert(0, bos);
    }
    // llama-cli continuation (renorm-correct reference implementation output),
    // captured 2024-12-18 before the reboot: "of the steam engine's history is
    // the development of steam turbines,"
    let llama_cont = "of the steam engine's history is the development of steam turbines,";
    // harness norm-off continuation (the pre-fix production behavior):
    // "of steam engine design is the pressure of the steam"
    let off_cont = "of steam engine design is the pressure of the steam";

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("llhnll.jsonl").unwrap());
    for (name, text) in [("llama", llama_cont), ("normoff", off_cont)] {
        let cids = model.tok.encode(text);
        for norm in [true, false] {
            let (nll, n) = nll_of(&model, norm, &pids, &cids);
            let q = char::from(34);
            writeln!(out, "{{{q}text{q}:{q}{name}{q},{q}force_norm{q}:{norm},{q}mean_nll{q}:{nll:.4},{q}n{q}:{n}}}").unwrap();
            eprintln!("[llhnll] text={name} force_norm={norm} mean_nll {nll:.4} (n={n})");
        }
    }
    eprintln!("[llhnll] written llhnll.jsonl");
}
