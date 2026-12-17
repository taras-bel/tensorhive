// tokenizer.rs — GPT-2/Llama style byte-level BPE read from GGUF metadata.
//
// The pretokenizer is a close approximation of the GPT-2 regex (without
// lookahead, which Rust's regex crate does not support). This is exact for
// plain prose and code; exotic punctuation runs may split differently.

use crate::gguf::Gguf;
use anyhow::{bail, Result};
use fancy_regex::Regex;
use std::collections::HashMap;

fn byte_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u16> = (b'!' as u16..=b'~' as u16)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u16> = bs.clone();
    let mut n = 0u16;
    for b in 0..=255u16 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut fwd = [' '; 256];
    let mut rev = HashMap::new();
    for i in 0..bs.len() {
        let ch = char::from_u32(cs[i] as u32).unwrap();
        fwd[bs[i] as usize] = ch;
        rev.insert(ch, bs[i] as u8);
    }
    (fwd, rev)
}

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub merges: HashMap<(String, String), usize>,
    pub scores: Vec<f32>,
    spm: bool,
    add_space_prefix: bool,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    tok_to_id: HashMap<String, u32>,
    byte_tok: HashMap<u8, u32>,
    byte_fwd: [char; 256],
    byte_rev: HashMap<char, u8>,
    pre: Regex,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let toks = g
            .get_array("tokenizer.ggml.tokens")
            .ok_or_else(|| anyhow::anyhow!("GGUF has no tokenizer.ggml.tokens"))?;
        let tokens: Vec<String> = toks
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect();
        if tokens.is_empty() {
            bail!("empty tokenizer vocabulary");
        }
        let mut tok_to_id = HashMap::with_capacity(tokens.len());
        let mut byte_tok = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            tok_to_id.entry(t.clone()).or_insert(i as u32);
            if let Some(hex) = t.strip_prefix("<0x").and_then(|x| x.strip_suffix('>')) {
                if hex.len() == 2 {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        byte_tok.insert(b, i as u32);
                    }
                }
            }
        }
        let mut merges = HashMap::new();
        if let Some(arr) = g.get_array("tokenizer.ggml.merges") {
            for (rank, m) in arr.iter().enumerate() {
                if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }
        let scores: Vec<f32> = g
            .get_array("tokenizer.ggml.scores")
            .map(|a| a.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect())
            .unwrap_or_default();
        let model_name = g.get_str("tokenizer.ggml.model").unwrap_or("");
        let spm = model_name.eq_ignore_ascii_case("llama")
            || tokens.iter().any(|t| t.contains('\u{2581}'));
        let add_space_prefix = match g.get("tokenizer.ggml.add_space_prefix") {
            Some(crate::gguf::MetaValue::Bool(b)) => *b,
            _ => true,
        };
        let bos = g.get_u64("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        let eos = g.get_u64("tokenizer.ggml.eos_token_id").map(|v| v as u32);
        // Pretokenizer regex per GGUF tokenizer.ggml.pre — llama.cpp uses
        // distinct patterns per family and the differences are load-bearing:
        // llama3 groups digits in runs of up to 3 (\p{N}{1,3}), qwen2 splits
        // every digit (\p{N}), gpt2 groups whole runs. Numbers, punctuation
        // and newline-adjacent whitespace tokenize WRONG under the wrong
        // pattern even though plain prose looks identical.
        let pre_name = g.get_str("tokenizer.ggml.pre").unwrap_or("gpt2");
        let pattern = match pre_name {
            "llama-bpe" | "llama3" | "llama-v" | "llama4" => {
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^
\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[
]*|\s*[
]+|\s+(?!\S)|\s+"
            }
            "qwen2" | "qwen2.5" | "qwen3" | "deepseek-llm" | "deepseek-coder" | "bailingmoe" => {
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^
\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[
]*|\s*[
]+|\s+(?!\S)|\s+"
            }
            "gpt2" | "mpt" | "olmo" | "jais" | "refact" | "starcoder" => {
                r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
            }
            other => {
                if !spm {
                eprintln!("[tokenizer] WARNING: unknown pre-tokenizer '{other}' — falling back to gpt2; numbers/punctuation may tokenize wrong");
                }
                r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
            }
        };
        let pre = Regex::new(pattern)?;
        let (byte_fwd, byte_rev) = byte_to_unicode();
        Ok(Self {
            tokens,
            merges,
            scores,
            spm,
            add_space_prefix,
            bos,
            eos,
            tok_to_id,
            byte_tok,
            byte_fwd,
            byte_rev,
            pre,
        })
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        loop {
            if symbols.len() < 2 {
                break;
            }
            let mut best: Option<(usize, usize)> = None;
            for i in 0..symbols.len() - 1 {
                if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                    if best.map(|(_, r)| rank < r).unwrap_or(true) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((_, rank)) = best else { break };
            let mut out: Vec<String> = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len()
                    && self
                        .merges
                        .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                        .map(|r| *r == rank)
                        .unwrap_or(false)
                {
                    out.push(format!("{}{}", symbols[i], symbols[i + 1]));
                    i += 2;
                } else {
                    out.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = out;
        }
        symbols
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if self.spm {
            return self.spm_encode(text);
        }
        let mut ids = Vec::new();
        for m in self.pre.find_iter(text).flatten() {
            let piece = m.as_str();
            // bytes -> byte-level unicode chars
            let encoded: String = piece
                .as_bytes()
                .iter()
                .map(|b| self.byte_fwd[*b as usize])
                .collect();
            for sym in self.bpe(&encoded) {
                if let Some(&id) = self.tok_to_id.get(&sym) {
                    ids.push(id);
                } else {
                    // Byte fallback: emit each underlying byte token.
                    for ch in sym.chars() {
                        if let Some(&b) = self.byte_rev.get(&ch) {
                            if let Some(&id) = self.byte_tok.get(&b) {
                                ids.push(id);
                            }
                        }
                    }
                }
            }
        }
        ids
    }

    /// SentencePiece-style greedy merge by token score (llama.cpp SPM).
    fn spm_encode(&self, text: &str) -> Vec<u32> {
        let mut normalized = text.replace(' ', "\u{2581}");
        if self.add_space_prefix && !normalized.starts_with('\u{2581}') {
            normalized.insert(0, '\u{2581}');
        }
        struct Sym {
            text: String,
            id: Option<u32>,
        }
        let mut syms: Vec<Sym> = normalized
            .chars()
            .map(|c| {
                let t = c.to_string();
                let id = self.tok_to_id.get(&t).copied();
                Sym { text: t, id }
            })
            .collect();
        loop {
            let mut best: Option<(usize, f32, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                let joined = format!("{}{}", syms[i].text, syms[i + 1].text);
                if let Some(&id) = self.tok_to_id.get(&joined) {
                    let score = self.scores.get(id as usize).copied().unwrap_or(f32::NEG_INFINITY);
                    if best.map(|(_, s, _)| score > s).unwrap_or(true) {
                        best = Some((i, score, id));
                    }
                }
            }
            let Some((i, _score, id)) = best else { break };
            let next = syms.remove(i + 1);
            syms[i].text.push_str(&next.text);
            syms[i].id = Some(id);
        }
        let mut ids = Vec::new();
        for sym in syms {
            match sym.id {
                Some(id) => ids.push(id),
                None => {
                    for b in sym.text.as_bytes() {
                        if let Some(&id) = self.byte_tok.get(b) {
                            ids.push(id);
                        }
                    }
                }
            }
        }
        ids
    }

    /// True for chat/control tokens such as `<|im_end|>`: they decode to no
    /// text, so generation must treat them as an end-of-turn marker. Only the
    /// `<|...|>` form counts; `<unk>`, `<s>` and `</s>` are ordinary special
    /// tokens that may legitimately be produced.
    pub fn is_control(&self, id: u32) -> bool {
        match self.tokens.get(id as usize) {
            Some(t) => t.starts_with("<|") && t.ends_with('|'),
            None => false,
        }
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {        let mut bytes = Vec::new();
        for &id in ids {
            if Some(id) == self.bos || Some(id) == self.eos {
                continue;
            }
            let Some(tok) = self.tokens.get(id as usize) else {
                continue;
            };
            if let Some(hex) = tok.strip_prefix("<0x").and_then(|x| x.strip_suffix('>')) {
                if hex.len() == 2 {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        bytes.push(b);
                    }
                }
                continue;
            }
            // Control/chat tokens (e.g. <|im_start|>) are not text.
            if tok.starts_with('<') && tok.ends_with('>') {
                continue;
            }
            if self.spm {
                let text = tok.replace('\u{2581}', " ");
                bytes.extend_from_slice(text.as_bytes());
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.byte_rev.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        bytes
    }
}

impl Tokenizer {
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Tokenizer {
        let tokens = vec![
            "a".to_string(),
            "b".to_string(),
            "ab".to_string(),
            "Ġ".to_string(),
            "Ġa".to_string(),
            "<0x62>".to_string(),
        ];
        let mut tok_to_id = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            tok_to_id.insert(t.clone(), i as u32);
        }
        let mut byte_tok = HashMap::new();
        byte_tok.insert(b'b', 5);
        let mut merges = HashMap::new();
        merges.insert(("a".to_string(), "b".to_string()), 0);
        merges.insert(("Ġ".to_string(), "a".to_string()), 1);
        let (byte_fwd, byte_rev) = byte_to_unicode();
        Tokenizer {
            tokens,
            merges,
            scores: Vec::new(),
            spm: false,
            add_space_prefix: true,
            bos: None,
            eos: None,
            tok_to_id,
            byte_tok,
            byte_fwd,
            byte_rev,
            pre: Regex::new(r"'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+").unwrap(),
        }
    }

    #[test]
    fn spm_merges_by_score() {
        let tokens: Vec<String> = ["<unk>", "▁", "▁a", "▁ab", "a", "b", "<0x62>"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let mut tok_to_id = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            tok_to_id.insert(t.clone(), i as u32);
        }
        let mut byte_tok = HashMap::new();
        byte_tok.insert(b'b', 6);
        let scores = vec![0.0, -1.0, -2.0, 10.0, -3.0, -4.0, 0.0];
        let (byte_fwd, byte_rev) = byte_to_unicode();
        let t = Tokenizer {
            tokens,
            merges: HashMap::new(),
            scores,
            spm: true,
            add_space_prefix: true,
            bos: None,
            eos: None,
            tok_to_id,
            byte_tok,
            byte_fwd,
            byte_rev,
            pre: Regex::new(r".").unwrap(),
        };
        assert_eq!(t.encode("ab"), vec![3]); // ▁ab wins on score
        assert_eq!(t.decode(&[3]), " ab");
    }

    #[test]
    fn merges_and_decodes() {
        let t = tiny();
        assert_eq!(t.encode("ab"), vec![2]);
        assert_eq!(t.decode(&[2]), "ab");
        assert_eq!(t.decode(&[4]), " a");
    }

    #[test]
    fn whitespace_kept() {
        let t = tiny();
        let ids = t.encode(" a");
        assert_eq!(ids, vec![4]);
        assert_eq!(t.decode(&ids), " a");
    }
}
