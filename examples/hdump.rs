// Harness-side logits matrix dump for the engine-vs-reference reconciliation
// in the post-renorm-fix regime. Teacher-forced over the exact prompt ids,
// writes positions x vocab f32 LE matrix -- same layout as the engine's
// `tensorhive logits --full` dump, so the two can be compared numerically.
//
//   hdump <model.gguf> <out.bin> [n_extra_greedy]
// Output: hdump.json with meta; <out.bin> the matrix

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::RefFwd;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: hdump <model.gguf> <out.bin> [prompt]");
        std::process::exit(2);
    }
    let prompt = a.get(3).cloned().unwrap_or_else(|| concat!(
        "The history of the steam engine begins in the first century with simple devices. ",
        "Centuries later, industrial engineers refined the design until it could power ",
        "factories, ships, and trains across entire continents. One important aspect").to_string());
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let mut ids = model.tok.encode(&prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let n = ids.len();
    let vocab = model.cfg.vocab;
    eprintln!("[hdump] {n} positions, vocab {vocab}, norm={}", model.cfg.expert_weights_norm);
    let mut f = RefFwd::new(model.clone(), n + 8);
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    use std::io::Write;
    for pos in 0..n {
        let (logits, _h) = f.forward(ids[pos], pos);
        let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
        out.write_all(&bytes).unwrap();
    }
    eprintln!("[hdump] written {} x {}", n, vocab);
}
