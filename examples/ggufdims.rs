fn main() {
    let path = std::env::args().nth(1).expect("usage: ggufdims <file>");
    let g = tensorhive::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    for name in std::env::args().skip(2) {
        match g.tensor(&name) {
            Some(t) => println!("{name}: dims {:?} dtype {} shard {}", t.dims, t.dtype, t.shard),
            None => println!("{name}: ABSENT"),
        }
    }
}
