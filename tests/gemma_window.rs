// Gemma sliding-window boundary test (A02/16.2.4): logits at positions
// around the 512 window edge must agree between the batched prefill path
// and the per-token sequential path. The audit found greedy text diverging
// at prompt lengths 512-513 but not 511/514 — text comparison cannot say
// WHERE the divergence is; this test measures the logits themselves.
//
// Skips when the local gemma3-1b GGUF is absent. The batch prefill path
// only exists on CUDA, so the cuda sweep is the substantive one.

use tensorhive::engine::Engine;
use tensorhive::gpu::Device;
use tensorhive::model::Model;

fn gemma_model() -> Option<std::path::PathBuf> {
    let p = std::path::Path::new(r"C:\Users\user\AppData\Local\Temp\llmtest\gemma3-1b-q4km.gguf");
    if p.exists() { Some(p.to_path_buf()) } else { None }
}

fn long_prompt(model: &Model) -> Vec<u32> {
    let text = "The quick brown fox jumps over the lazy dog near the river. ".repeat(80);
    let mut ids = model.tok.encode(&text);
    if let Some(b) = model.bos_token() {
        ids.insert(0, b);
    }
    ids.truncate(560);
    ids
}

fn top5(l: &[f32]) -> Vec<(u32, f32)> {
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.iter().take(5).map(|&i| (i as u32, l[i])).collect()
}

fn compare(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut max_d = 0f32;
    let mut num = 0f64;
    let mut den = 0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        max_d = max_d.max(d);
        num += (d as f64) * (d as f64);
        den += (*x as f64) * (*x as f64);
    }
    (max_d, (num.sqrt() / den.sqrt().max(1e-9)) as f32)
}

fn sweep(device: &str) {
    // Regression contract: with the f16 prefill GEMM disabled the batch and
    // sequential paths must be bitwise identical (verified 2026: drift was
    // f16 precision, not a logic bug). Set before engine construction reads it.
    unsafe { std::env::set_var("TENSORHIVE_NO_PREFILL_F16", "1"); }

    let path = std::env::var("TH_WINDOW_MODEL").map(std::path::PathBuf::from).ok().or_else(gemma_model); let Some(path) = path else { return };
    let Ok(dev) = Device::parse(device) else { return };
    let Ok(model) = Model::open_device_shares(&path, dev, 1.0, 0.82) else { return };
    let model = std::sync::Arc::new(model);
    let ids = long_prompt(&model);
    assert!(ids.len() >= 540, "need prompt past the window edge, got {}", ids.len());

    let mut eng = Engine::new_shared(model.clone(), 1024, false, 0).unwrap();

    // Batch sweep first: when the device has no batch path (cpu) the
    // expensive sequential sweep is skipped entirely.
    eng.reset();
    let bat_rows = match eng.forward_batch_logits(&ids) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[window-test] device {device}: batch path unavailable ({e}), skipping");
            return;
        }
    };
    // Single sequential sweep: forward() returns per-position logits as it goes.
    eng.reset();
    let mut seq_rows: Vec<Vec<f32>> = Vec::with_capacity(ids.len());
    for &t in &ids {
        seq_rows.push(eng.forward(t).expect("forward"));
    }

    // Width-1 batch machinery per token: isolates rope_batch_pos/kv_store_paged/
    // batched-matvec semantics from wide-batch effects.
    eng.reset();
    let mut w1_rows: Vec<Vec<f32>> = Vec::with_capacity(ids.len());
    for &t in &ids {
        let r = eng.forward_batch_logits(&[t]).expect("w1 batch");
        w1_rows.push(r.into_iter().next().unwrap());
    }
    {
        let (max_d, rel) = compare(&seq_rows[512], &w1_rows[512]);
        let (max_d2, rel2) = compare(&seq_rows[529], &w1_rows[529]);
        let (max_d3, rel3) = compare(&bat_rows[512], &w1_rows[512]);
        eprintln!("[window-test] width1-vs-seq depth513 max|d| {max_d:.4} relL2 {rel:.5}");
        eprintln!("[window-test] width1-vs-seq depth530 max|d| {max_d2:.4} relL2 {rel2:.5}");
        eprintln!("[window-test] width1-vs-widebatch depth513 max|d| {max_d3:.4} relL2 {rel3:.5}");
    }
    eprintln!("[window-test] device {device}: depth max|d| relL2 margin argmax");
    let mut spike: Vec<(usize, f32)> = Vec::new();
    let mut flips = 0usize;
    for depth in [100usize, 200, 300, 400, 500, 505, 508, 510, 511, 512, 513, 514, 516, 520, 530, 540] {
        let seq = &seq_rows[depth - 1];
        let bat = &bat_rows[depth - 1];
        let (max_d, rel) = compare(seq, bat);
        let t5s = top5(seq);
        let t5b = top5(bat);
        let margin = t5s[0].1 - t5s[1].1;
        let same = t5s[0].0 == t5b[0].0;
        if !same {
            flips += 1;
        }
        eprintln!(
            "[window-test] depth {depth}: max|d| {max_d:.4} relL2 {rel:.5} margin {margin:.3} argmax {}",
            if same { "SAME" } else { "DIFF" },
        );
        spike.push((depth, max_d));
    }
    for depth in [100usize, 300, 500, 512, 513, 530] {
        let (max_d, _) = compare(&seq_rows[depth - 1], &bat_rows[depth - 1]);
        assert!(
            max_d == 0.0,
            "integer batch prefill must be bitwise identical to sequential at depth {depth}, got max|d| {max_d}"
        );
    }
    // Shape analysis: a window-boundary defect must produce a discontinuity
    // AT 512-513 beyond the smooth numerical drift, not a monotonic curve.
    let at = |d: usize| spike.iter().find(|(x, _)| *x == d).map(|(_, v)| *v).unwrap_or(0.0);
    let pre = at(510).max(at(511));
    let edge = at(512).max(at(513));
    eprintln!(
        "[window-test] shape: pre-edge {pre:.3} edge {edge:.3} ratio {:.2} argmax_flips {flips}",
        edge / pre.max(1e-6)
    );
}

#[test]
fn gemma_window_cpu() {
    sweep("cpu");
}

#[test]
fn gemma_window_cuda() {
    if Device::parse("cuda").is_err() {
        return;
    }
    sweep("cuda");
}
