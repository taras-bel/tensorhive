use std::path::Path;
use tensorhive::gguf::Gguf;
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let g = Gguf::open(Path::new(&path)).unwrap();
    let mut seen = std::collections::HashSet::new();
    for t in &g.tensors {
        let base = t.name.replace("blk.0.", "blk.N.");
        if (base.contains("attn") || base.contains("output") || base.contains("embd")) && seen.insert(base.clone()) {
            println!("{} dtype={} dims={:?}", base, t.dtype, t.dims);
        }
    }
}
