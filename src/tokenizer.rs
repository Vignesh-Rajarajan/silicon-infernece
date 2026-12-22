use std::collections::HashMap;
use std::io;

use crate::gguf::{GgufFile, MetadataValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    /// GPT-2 / Tiktoken byte-level BPE (`tokenizer.ggml.model == "gpt2"` or default).
    Bpe,
    /// SentencePiece unigram/BPE with `▁` space prefix & `<0xXX>` byte tokens (`"llama"`).
    SentencePiece,
}

/// GGUF-native tokenizer supporting both GPT-2 byte-level BPE (Inkling-2, Llama 3, Qwen 2/2.5/3,
/// SmolLM) and SentencePiece (Llama 2, Mistral, Gemma, Phi-3), with longest-match special-token
/// splitting so chat control markers always encode as single atomic token IDs.
pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub scores: Vec<f32>,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub bos_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub eos_token_id: u32,
    pub eot_token_id: u32,
    /// SentencePiece `add_dummy_prefix`: mark the start of input with a leading U+2581.
    pub add_dummy_prefix: bool,
    /// Special/control tokens sorted by descending length for greedy longest-match splitting.
    special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let model_name = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("gpt2");
        let kind = match model_name {
            "llama" | "spm" => TokenizerKind::SentencePiece,
            _ => TokenizerKind::Bpe,
        };

        let tokens_val = gguf.metadata.get("tokenizer.ggml.tokens").ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Missing tokenizer.ggml.tokens")
        })?;
        let id_to_token = match tokens_val {
            MetadataValue::Array(arr) => arr
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect::<Vec<_>>(),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "tokenizer.ggml.tokens was skipped or not an array (open GGUF with load_large_arrays=true)",
                ));
            }
        };

        let scores: Vec<f32> = match gguf.metadata.get("tokenizer.ggml.scores") {
            Some(MetadataValue::Array(arr)) => {
                arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect()
            }
            _ => vec![0.0; id_to_token.len()],
        };

        let mut token_to_id = HashMap::with_capacity(id_to_token.len());
        for (i, tok) in id_to_token.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }

        // Identify special/control tokens from `tokenizer.ggml.token_type` (3=CONTROL, 4=USER_DEFINED)
        // and fallback `<|...|>` pattern so chat markers always encode as atomic IDs.
        let token_types: Option<Vec<i32>> = match gguf.metadata.get("tokenizer.ggml.token_type") {
            Some(MetadataValue::Array(arr)) => Some(
                arr.iter()
                    .map(|v| v.as_u64().map(|x| x as i32).unwrap_or(1))
                    .collect(),
            ),
            _ => None,
        };

        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        for (i, tok) in id_to_token.iter().enumerate() {
            if tok.is_empty() {
                continue;
            }
            let is_ctrl = token_types
                .as_ref()
                .and_then(|tt| tt.get(i))
                .map(|&t| t == 3 || t == 4)
                .unwrap_or(false);
            let is_angle_special =
                (tok.starts_with("<|") && tok.ends_with("|>") && tok.len() >= 5)
                    || (tok.starts_with("<SPECIAL_") && tok.ends_with('>'))
                    || matches!(
                        tok.as_str(),
                        "<s>" | "</s>" | "[INST]" | "[/INST]" | "<think>" | "</think>"
                    );
            if is_ctrl || is_angle_special {
                // Skip SentencePiece byte fallback tokens `<0xXX>` from text-level special matching.
                if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                    continue;
                }
                special_tokens.push((tok.clone(), i as u32));
            }
        }
        // Longest-match first so overlapping special tokens never split prematurely.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merge_ranks = HashMap::new();
        if let Some(MetadataValue::Array(merges)) = gguf.metadata.get("tokenizer.ggml.merges") {
            merge_ranks.reserve(merges.len());
            for (rank, m) in merges.iter().enumerate() {
                if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merge_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let bos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32());

        let add_bos_token = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| match v {
                MetadataValue::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(matches!(kind, TokenizerKind::SentencePiece));

        let eos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(200006);

        let eot_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eot_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(eos_token_id);

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        Ok(Self {
            kind,
            id_to_token,
            token_to_id,
            scores,
            merge_ranks,
            bos_token_id,
            add_bos_token,
            eos_token_id,
            eot_token_id,
            add_dummy_prefix: true,
            special_tokens,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Builds a SentencePiece tokenizer from a LiteRT-LM / Gemma vocabulary dump.
    pub fn from_sentencepiece(
        pieces: &[crate::litertlm::proto::SpPiece],
        bos_token_id: u32,
        eos_token_id: u32,
    ) -> io::Result<Self> {
        if pieces.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "empty SentencePiece vocabulary",
            ));
        }
        let mut id_to_token = Vec::with_capacity(pieces.len());
        let mut scores = Vec::with_capacity(pieces.len());
        let mut token_to_id = HashMap::with_capacity(pieces.len());
        let mut special_tokens = Vec::new();
        for (i, p) in pieces.iter().enumerate() {
            id_to_token.push(p.piece.clone());
            scores.push(p.score);
            token_to_id.insert(p.piece.clone(), i as u32);
            let is_ctrl = p.typ == 3 || p.typ == 4;
            let is_angle = (p.piece.starts_with("<|") && p.piece.ends_with("|>") && p.piece.len() >= 5)
                || matches!(
                    p.piece.as_str(),
                    "<bos>" | "<eos>" | "<pad>" | "<|turn>" | "<turn|>" | "<|channel>" | "<channel|>"
                        | "<|image>" | "<image|>" | "<|audio>" | "<audio|>" | "<|think|>"
                );
            if (is_ctrl || is_angle) && !(p.piece.len() == 6 && p.piece.starts_with("<0x") && p.piece.ends_with('>'))
            {
                special_tokens.push((p.piece.clone(), i as u32));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        Ok(Self {
            kind: TokenizerKind::SentencePiece,
            id_to_token,
            token_to_id,
            scores,
            merge_ranks: HashMap::new(),
            bos_token_id: Some(bos_token_id),
            add_bos_token: true,
            eos_token_id,
            eot_token_id: eos_token_id,
            add_dummy_prefix: true,
            special_tokens,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Looks up the exact token ID for a vocabulary string (including special tokens).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub fn token_str(&self, id: u32) -> &str {
        self.id_to_token
            .get(id as usize)
            .map(|s| s.as_str())
            .unwrap_or("")
    }

    /// Encodes a prompt and optionally prepends `bos_token_id` when the GGUF specifies
    /// `add_bos_token = true` and the encoded sequence does not already begin with BOS.
    pub fn encode_prompt(&self, text: &str, prepend_bos: bool) -> Vec<u32> {
        let mut ids = self.encode(text);
        if prepend_bos && self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                if ids.first().copied() != Some(bos) {
                    ids.insert(0, bos);
                }
            }
        }
        ids
    }

    /// Encodes UTF-8 text as ordinary tokens, without treating control/special strings as atomic IDs.
    /// Used for untrusted decision-model `state` / `question` content.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        self.encode_plain(text, true)
    }

    /// Encodes UTF-8 text into token IDs, matching special/control tokens as single atomic IDs
    /// and running BPE / SentencePiece tokenization on the plain text segments between them.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.special_tokens.is_empty() {
            return self.encode_plain(text, true);
        }

        let mut ids = Vec::new();
        let mut rest = text;
        let mut is_start = true;
        while !rest.is_empty() {
            // Find the earliest occurrence of any special token (tie-broken by longest match).
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (st, id) in &self.special_tokens {
                if let Some(pos) = rest.find(st.as_str()) {
                    let replace = match earliest {
                        None => true,
                        Some((best_pos, best_len, _)) => {
                            pos < best_pos || (pos == best_pos && st.len() > best_len)
                        }
                    };
                    if replace {
                        earliest = Some((pos, st.len(), *id));
                    }
                }
            }

            if let Some((pos, len, id)) = earliest {
                if pos > 0 {
                    ids.extend(self.encode_plain(&rest[..pos], is_start));
                }
                ids.push(id);
                rest = &rest[pos + len..];
                is_start = false;
            } else {
                ids.extend(self.encode_plain(rest, is_start));
                break;
            }
        }
        ids
    }

    fn encode_plain(&self, text: &str, add_space_prefix: bool) -> Vec<u32> {
        match self.kind {
            TokenizerKind::Bpe => self.encode_plain_bpe(text),
            TokenizerKind::SentencePiece => self.encode_plain_spm(text, add_space_prefix),
        }
    }

    /// Encodes plain UTF-8 text (no special tokens) using greedy GPT-2 byte-level BPE merges.
    fn encode_plain_bpe(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut chunks: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch == ' ' && !cur.is_empty() {
                chunks.push(std::mem::take(&mut cur));
                cur.push(' ');
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }

        let mut ids = Vec::new();
        for chunk in chunks {
            let mut word: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();

            loop {
                if word.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..(word.len() - 1) {
                    if let Some(&rank) =
                        self.merge_ranks.get(&(word[i].clone(), word[i + 1].clone()))
                    {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(i);
                        }
                    }
                }
                let Some(idx) = best_idx else { break };
                let merged = format!("{}{}", word[idx], word[idx + 1]);
                word[idx] = merged;
                word.remove(idx + 1);
            }

            for piece in word {
                if let Some(&id) = self.token_to_id.get(&piece) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Encodes plain UTF-8 text using SentencePiece score-based BPE merges (`▁` space marker + `<0xXX>` byte fallback).
    fn encode_plain_spm(&self, text: &str, add_space_prefix: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut normalized = String::with_capacity(text.len() + 3);
        if add_space_prefix && self.add_dummy_prefix && !text.starts_with(' ') {
            normalized.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('\u{2581}');
            } else {
                normalized.push(ch);
            }
        }

        // Start with individual Unicode characters (or `<0xXX>` byte fallback if char not in vocab).
        let mut symbols: Vec<String> = Vec::new();
        for ch in normalized.chars() {
            let s = ch.to_string();
            if self.token_to_id.contains_key(&s) {
                symbols.push(s);
            } else {
                let mut buf = [0u8; 4];
                for &b in ch.encode_utf8(&mut buf).as_bytes() {
                    symbols.push(format!("<0x{b:02X}>"));
                }
            }
        }

        // Iteratively merge the adjacent pair whose merged token has the highest score.
        loop {
            if symbols.len() < 2 {
                break;
            }
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx = None;
            for i in 0..(symbols.len() - 1) {
                let mut cand = String::with_capacity(symbols[i].len() + symbols[i + 1].len());
                cand.push_str(&symbols[i]);
                cand.push_str(&symbols[i + 1]);
                if let Some(&id) = self.token_to_id.get(&cand) {
                    let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if score > best_score {
                        best_score = score;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else { break };
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
        }

        let mut ids = Vec::with_capacity(symbols.len());
        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                ids.push(id);
            }
        }
        ids
    }

    /// Decodes a sequence of token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32]) -> String {
        match self.kind {
            TokenizerKind::Bpe => {
                let mut bytes = Vec::new();
                for &id in ids {
                    if let Some(tok) = self.id_to_token.get(id as usize) {
                        for ch in tok.chars() {
                            if let Some(&b) = self.char_to_byte.get(&ch) {
                                bytes.push(b);
                            } else {
                                bytes.extend_from_slice(tok.as_bytes());
                                break;
                            }
                        }
                    }
                }
                String::from_utf8_lossy(&bytes).into_owned()
            }
            TokenizerKind::SentencePiece => {
                let mut bytes = Vec::new();
                for &id in ids {
                    if let Some(tok) = self.id_to_token.get(id as usize) {
                        if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                            if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                                bytes.push(b);
                                continue;
                            }
                        }
                        for ch in tok.chars() {
                            if ch == '\u{2581}' {
                                bytes.push(b' ');
                            } else {
                                let mut buf = [0u8; 4];
                                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                        }
                    }
                }
                String::from_utf8_lossy(&bytes).into_owned()
            }
        }
    }
}

/// Standard GPT-2 bytes_to_unicode mapping (maps all 256 byte values to printable Unicode chars).
fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1..=0xAC);
    bs.extend(0xAE..=0xFF);

    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::litertlm::proto::SpPiece;

    #[test]
    fn dummy_prefix_follows_the_flag() {
        let pieces: Vec<SpPiece> = ["<unk>", "\u{2581}", "a", "\u{2581}a"]
            .iter()
            .enumerate()
            .map(|(i, p)| SpPiece { piece: p.to_string(), score: i as f32, typ: 1 })
            .collect();
        let mut tok = Tokenizer::from_sentencepiece(&pieces, 0, 0).unwrap();
        assert_eq!(tok.encode("a"), vec![3]);
        tok.add_dummy_prefix = false;
        assert_eq!(tok.encode("a"), vec![2]);
        assert_eq!(tok.encode(" a"), vec![3]);
    }
}
