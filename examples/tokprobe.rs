//! Tokenizer differential probe: encode a string with the tensorhive
//! tokenizer and print ids + pieces, for comparison against llama-tokenize.
fn main() {
    let model = std::env::args().nth(1).expect("model path");
    let text = std::env::args().nth(2).unwrap_or_else(|| "привет, как дела?".into());
    let g = tensorhive::gguf::Gguf::open(std::path::Path::new(&model)).expect("gguf open");
    let tok = tensorhive::tokenizer::Tokenizer::from_gguf(&g).expect("tokenizer");
    let ids = tok.encode(&text);
    println!("encode: {:?}", ids);
    for id in &ids {
        let piece = tok.decode(&[*id]);
        println!("{:>7} -> {:?}", id, piece);
    }
}
