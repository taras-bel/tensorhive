// Correctness-gate probe for the renorm fix. Runs a REAL forward on the
// steam prompt with the reffwd tap enabled, then exports complete MoE
// evaluation records (z, router probs, selected order, expert outputs,
// combined output) for a few (layer, position) cases. A python verifier
// with zero shared code recomputes: softmax, top-k selection, renormalized
// weights (AFTER top-k), weighted sum -- and compares against the tapped
// output. This gates the exact regression chain of 21262f9/60103c5.
//
//   moeprobe <model.gguf>
// Output: moeprobe/*.bin + moeprobe/manifest.json + config.json

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::RefFwd;

fn dump(path: &str, v: &[f32]) {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, bytes).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: moeprobe <model.gguf>");
        std::process::exit(2);
    }
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let cfg = model.cfg.clone();
    assert!(cfg.is_moe());
    eprintln!("[moeprobe] norm={} scale={} n_expert={} used={}",
        cfg.expert_weights_norm, cfg.expert_weights_scale, cfg.n_expert, cfg.n_expert_used);
    std::fs::create_dir_all("moeprobe").unwrap();

    let prompt = concat!(
        "The history of the steam engine begins in the first century with simple devices. ",
        "Centuries later, industrial engineers refined the design until it could power ",
        "factories, ships, and trains across entire continents. One important aspect");
    let mut ids = model.tok.encode(prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();

    // real forward, greedy, 6 positions past the prompt; tap everything
    let total = plen + 6;
    let mut f = RefFwd::new(model.clone(), total + 8);
    f.tap = true;
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        }
        let (logits, _h) = f.forward(tok, pos);
        tok = logits.iter().enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i as u32).unwrap();
    }
    eprintln!("[moeprobe] tapped {} moe evaluations", f.tap_rows.borrow().len());

    // export a spread of cases: layers 0/27/55 x positions 5/20/44/last
    let want_pos: Vec<usize> = vec![5, 20, plen - 1, total - 1];
    let q = char::from(34);
    let mut cases = Vec::new();
    for row in f.tap_rows.borrow().iter() {
        if ![0usize, 27, 55].contains(&row.l) || !want_pos.contains(&row.pos) {
            continue;
        }
        let tag = format!("l{}p{}", row.l, row.pos);
        dump(&format!("moeprobe/{tag}_z.bin"), &row.z);
        dump(&format!("moeprobe/{tag}_probs.bin"), &row.probs);
        dump(&format!("moeprobe/{tag}_moe.bin"), &row.moe);
        let mut em = Vec::new();
        for (oi, out) in row.order.iter().zip(&row.outs) {
            dump(&format!("moeprobe/{tag}_out{oi}.bin"), out);
            em.push(format!("{{{q}e{q}:{oi},{q}p{q}:{:.10}}}", row.probs[*oi]));
        }
        cases.push(format!(
            "{{{q}tag{q}:{q}{tag}{q},{q}layer{q}:{},{q}pos{q}:{},{q}order{q}:{:?},{q}experts{q}:[{}]}}",
            row.l, row.pos, row.order, em.join(",")
        ));
    }
    let manifest = format!("{{{q}cases{q}:[{}]}}", cases.join(","));
    std::fs::write("moeprobe/manifest.json", manifest).unwrap();
    let meta = format!(
        "{{{q}norm{q}:{},{q}scale{q}:{},{q}n_expert{q}:{},{q}n_used{q}:{}}}",
        cfg.expert_weights_norm, cfg.expert_weights_scale, cfg.n_expert, cfg.n_expert_used
    );
    std::fs::write("moeprobe/config.json", meta).unwrap();
    eprintln!("[moeprobe] exported {} cases", cases.len());
}
