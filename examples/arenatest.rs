// Byte-identity validation of arena-carved expert loads vs mmap source.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args.get(1).expect("usage: arenatest <model.gguf>");
    let dev = tensorhive::gpu::Device::parse("cpu").expect("cpu device");
    let model = std::sync::Arc::new(
        tensorhive::model::Model::open_device_shares(std::path::Path::new(model_path), dev, 0.0, 0.0)
            .expect("model open"),
    );
    let keys: Vec<(usize, usize)> = vec![(0, 0), (0, 3), (5, 7), (55, 2)];
    let mut lens = [0usize; 3];
    for &(l, e) in &keys {
        let ml = tensorhive::tier::expert_mat_byte_lens(&model, l, e).expect("lens");
        for i in 0..3 {
            lens[i] = lens[i].max(ml[i]);
        }
    }
    let regions: Vec<usize> = lens.iter().map(|&l| tensorhive::tier::AlignedBytes::alloc_total(l)).collect();
    let stride: usize = regions.iter().sum();
    let arena = tensorhive::tier::AlignedBytes::arena(stride * keys.len());
    let mut bad = 0usize;
    for (ei, &(l, e)) in keys.iter().enumerate() {
        let base = ei * stride;
        let offs = [base, base + regions[0], base + regions[0] + regions[1]];
        let w = tensorhive::tier::load_expert_copy_direct_arena(&model, l, e, &arena, offs).expect("load");
        for (mi, suffix) in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter().enumerate() {
            let name = format!("blk.{l}.{suffix}");
            let (_, _, _, db) = model.expert_matrix_raw(&name, e).expect("raw");
            let got = match mi {
                0 => &w.gate.data[..],
                1 => &w.up.data[..],
                _ => &w.down.data[..],
            };
            if got != db {
                bad += 1;
                let pos = got.iter().zip(db.iter()).position(|(a, b)| a != b).unwrap_or(0);
                eprintln!("MISMATCH key ({l},{e}) mat {mi} at byte {pos}");
            }
        }
    }
    println!("arena byte-identity: {}", if bad == 0 { "OK all 4 experts x 3 matrices" } else { "FAILED" });
}
