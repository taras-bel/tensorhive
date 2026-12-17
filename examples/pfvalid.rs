// Prefetch numerical identity check: batched-prefill logits fingerprint.
// Run twice with TENSORHIVE_NO_PREFETCH=1 and without; the logits must be
// BIT-identical because prefetch changes only upload timing, never kernel
// order or data. Any divergence is a memory-ordering bug.
fn main() {
    let path = std::env::args().nth(1).expect("usage: pfvalid <gguf> [ntok]");
    let ntok: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(300);
    let model = tensorhive::model::Model::open_device_shares(
        std::path::Path::new(&path),
        tensorhive::gpu::Device::parse("cuda").unwrap(),
        0.0, 0.0,
    ).expect("model");
    // deterministic pseudo-prompt: repeated vocab slice, no tokenizer variance
    let ids: Vec<u32> = (0..ntok).map(|i| 1000 + (i * 37 % 900) as u32).collect();
    let mut eng = tensorhive::engine::Engine::new(model, 2048, false, 8192).expect("engine");
    std::env::set_var("TENSORHIVE_BATCH_FORCE", "1");
    let logits = eng.prefill_batched(&ids).expect("batch");
    // fingerprint: first 12 logits at full precision + simple checksum
    let mut acc: u64 = 0;
    for (i, v) in logits.iter().enumerate().take(4096) {
        acc = acc.wrapping_add((v.to_bits() as u64).wrapping_mul(i as u64 + 1));
    }
    let head: Vec<String> = logits.iter().take(12).map(|v| format!("{:08x}", v.to_bits())).collect();
    println!("len {} checksum {:016x} head {}", logits.len(), acc, head.join(" "));
}
