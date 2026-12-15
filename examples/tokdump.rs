fn main() {
    let path = std::env::args().nth(1).unwrap();
    let text = std::env::args().nth(2).unwrap();
    let m = tensorhive::model::Model::open(&std::path::PathBuf::from(path)).unwrap();
    let ids = m.tok.encode(&text);
    println!("ids: {:?}", ids);
    println!("bos: {:?}", m.tok.bos);
}
