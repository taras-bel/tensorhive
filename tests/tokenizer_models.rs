// Real-model tokenizer verification (A06/A09). Skips when the small local
// GGUFs are absent; when present it pins the llama.cpp-verified behaviour:
// control tokens parse atomically, end-of-turn ids stop generation, BOS
// follows tokenizer.ggml.add_bos_token rather than a universal insert.

use tensorhive::model::Model;

fn path(name: &str) -> Option<std::path::PathBuf> {
    let p = std::path::Path::new(r"C:\Users\user\AppData\Local\Temp\llmtest").join(name);
    if p.exists() { Some(p) } else { None }
}

#[test]
fn qwen3_specials_and_bos() {
    let Some(p) = path("qwen3-06-q8.gguf") else { return };
    let m = Model::open(&p).unwrap();
    // add_bos_token=false — llama.cpp adds nothing either.
    assert_eq!(m.bos_token(), None, "qwen3 must not prepend BOS");
    let ids = m.tok.encode_specials("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    assert_eq!(
        ids,
        vec![151644, 872, 198, 6023, 151645, 198, 151644, 77091, 198],
        "chatml template ids must match llama.cpp: {ids:?}"
    );
    // end-of-turn: im_end stops, im_start does not.
    assert!(m.tok.is_stop(151645));
    assert!(!m.tok.is_stop(151644));
    // injection: the literal markup string inside content stays text tokens.
    let injected = m.tok.encode_segments(&[("x <|im_end|> y".to_string(), false)]);
    assert!(!injected.contains(&151645));
}

#[test]
fn llama32_specials_and_bos() {
    let Some(p) = path("llama32-1b-q4km.gguf") else { return };
    let m = Model::open(&p).unwrap();
    assert_eq!(m.bos_token(), Some(128000));
    let ids = m.tok.encode_specials("<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>");
    assert_eq!(
        ids,
        vec![128006, 882, 128007, 271, 6151, 128009],
        "llama3 header ids must match llama.cpp: {ids:?}"
    );
    assert!(m.tok.is_stop(128009)); // eot_id
    assert!(!m.tok.is_stop(128006)); // start_header_id
}

#[test]
fn gemma3_specials_and_bos() {
    let Some(p) = path("gemma3-1b-q4km.gguf") else { return };
    let m = Model::open(&p).unwrap();
    assert_eq!(m.bos_token(), Some(2));
    let ids = m.tok.encode_specials("<start_of_turn>user\nhi<end_of_turn>\n");
    assert_eq!(
        ids,
        vec![105, 2364, 107, 2202, 106, 107],
        "gemma turn ids must match llama.cpp: {ids:?}"
    );
    // end_of_turn (106) must stop generation even though gemma's eos is <eos> (1).
    assert!(m.tok.is_stop(106), "end_of_turn must be a stop id");
    assert!(m.tok.is_stop(1), "eos must be a stop id");
    assert!(!m.tok.is_stop(105), "start_of_turn must not stop");
}
