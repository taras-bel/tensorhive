// Byte-identity validation: overlapped direct reads must reproduce the exact
// expert bytes the mmap serves, including the unaligned head/tail handling.
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("usage: ovlvalid <model.gguf>");
    let dev = tensorhive::gpu::Device::parse("cpu").expect("cpu device");
    let model = std::sync::Arc::new(
        tensorhive::model::Model::open_device_shares(std::path::Path::new(&path), dev, 0.0, 0.0)
            .expect("model open"),
    );
    let mut rng: u64 = 0x12345678;
    let mut checked = 0usize;
    let mut bad = 0usize;
    let t0 = Instant::now();
    for _ in 0..12 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        let layer = (rng as usize) % 56;
        rng ^= rng << 13;
        rng ^= rng >> 7;
        let expert = (rng as usize) % 8;
        let w = tensorhive::tier::load_expert_copy_direct(&model, layer, expert).expect("direct load");
        // mmap reference bytes
        for (name, data) in [
            (format!("blk.{layer}.ffn_gate_exps.weight"), &w.gate.data),
            (format!("blk.{layer}.ffn_up_exps.weight"), &w.up.data),
            (format!("blk.{layer}.ffn_down_exps.weight"), &w.down.data),
        ] {
            let (_, _, _, mm) = model.expert_matrix_raw(&name, expert).expect("mmap bytes");
            if mm != data.as_slice() {
                bad += 1;
                let pos = mm.iter().zip(data.iter()).position(|(a, b)| a != b);
                eprintln!("MISMATCH L{layer}E{expert} {name} at byte {pos:?} mm_len {} copy_len {}", mm.len(), data.len());
            }
            checked += 1;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("checked {checked} matrices, mismatches {bad}, in {dt:.2}s");
    if bad > 0 {
        std::process::exit(1);
    }
    println!("BYTE-IDENTICAL");
}
