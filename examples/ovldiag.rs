// Diagnose the down-matrix corruption: what's actually in the bad bytes?
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("usage: ovldiag <model.gguf>");
    let dev = tensorhive::gpu::Device::parse("cpu").expect("cpu device");
    let model = std::sync::Arc::new(
        tensorhive::model::Model::open_device_shares(std::path::Path::new(&path), dev, 0.0, 0.0)
            .expect("model open"),
    );
    let _t = Instant::now();
    // reproduce with a fixed expert that mismatched: L44E7
    for (layer, expert) in [(44usize, 7usize), (4, 2)] {
        let w = tensorhive::tier::load_expert_copy_direct(&model, layer, expert).expect("direct load");
        let name = format!("blk.{layer}.ffn_down_exps.weight");
        let (_, _, _, mm) = model.expert_matrix_raw(&name, expert).expect("mmap");
        let data = w.down.data.as_slice();
        if let Some(pos) = mm.iter().zip(data.iter()).position(|(a, b)| a != b) {
            println!("L{layer}E{expert} mismatch at {pos} (0x{pos:x})");
            let end = (pos + 64).min(mm.len());
            println!("  mmap: {:02x?}", &mm[pos..end]);
            println!("  copy: {:02x?}", &data[pos..end]);
            // is the copy block present anywhere nearby in the correct data?
            let probe = &data[pos..pos + 16];
            let window = 1 << 20;
            let lo = pos.saturating_sub(window);
            let hi = (pos + window).min(mm.len() - 16);
            let mut found = Vec::new();
            for i in lo..hi {
                if &mm[i..i + 16] == probe {
                    found.push((i as isize - pos as isize) as i64);
                    if found.len() > 3 { break; }
                }
            }
            println!("  copy-block found in correct data at relative offsets: {found:?}");
            // zeros? stale?
            let zeros = data[pos..end].iter().all(|&b| b == 0);
            println!("  all-zero: {zeros}");
            // how long is the mismatch run?
            let mut run = 0usize;
            for i in pos..mm.len() {
                if mm[i] != data[i] { run += 1; } else { break; }
            }
            println!("  contiguous mismatch run: {run} bytes (0x{run:x})");
            let tail_ok = mm[pos+run..].iter().zip(data[pos+run..].iter()).all(|(a,b)| a==b);
            println!("  everything after run correct: {tail_ok}");
        } else {
            println!("L{layer}E{expert} OK this time");
        }
    }
}
