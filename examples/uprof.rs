// Microprofile: unpack vs kernel time split in the tiled GEMM.
use std::time::Instant;
use tensorhive::gguf::Gguf;
use tensorhive::quant;
use tensorhive::tiled::*;
use std::path::Path;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let g = Gguf::open(Path::new(&path)).unwrap();
    // find ffn gate of layer 0
    let t = g.tensors.iter().find(|t| t.name.contains("blk.0.ffn_gate_exps")).unwrap();
    println!("tensor {} dtype {} dims {:?}", t.name, t.dtype, t.dims);
}
