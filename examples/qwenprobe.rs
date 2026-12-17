// Dump per-layer hidden xnorm + final logits for the sequential CPU forward.
// Usage: qwenprobe <model.gguf>
use tensorhive::engine::Engine;
use tensorhive::model::Model;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = Model::open(&std::path::PathBuf::from(&args[1])).unwrap();
    let mut eng = Engine::new(model, 512, false, 0).unwrap();
    let tokens: Vec<u32> = vec![785, 6722, 315, 9625, 374];
    let mut logits = Vec::new();
    for (i, &t) in tokens.iter().enumerate() {
        logits = eng.forward(t).unwrap();
        if i < tokens.len() - 1 {
            continue;
        }
    }
    // top-10 of final logits
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    eprintln!("th top10: {:?}", &idx[..10]);
    eprintln!("th top10 logits: {:?}", idx[..10].iter().map(|&i| (logits[i] * 1000.0).round() / 1000.0).collect::<Vec<_>>());
    // dump full logits for numpy comparison
    let mut f = std::fs::File::create(r"C:\Users\user\AppData\Local\Temp\qwenref\th_logits.f32").unwrap();
    use std::io::Write;
    for v in &logits {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
    eprintln!("logits dumped n={}", logits.len());
}
