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

/// How BPE cuts text into the chunks that merges stay inside.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    /// Before every space. An approximation used for every model without its own rule here.
    Spaces,
    /// `tokenizer.ggml.pre == "qwen35"`.
    Qwen35,
    /// `"inkling2"`: the same rule, except that up to three digits stay together.
    Inkling2,
    /// `"pixtral"` or `"tekken"` (Mistral's Tekken: Nemotron 3.5).
    Tekken,
}

/// `\p{L}` or `\p{M}`: the standard library's `Alphabetic` misses the common combining accents.
fn is_letter(c: char) -> bool {
    (c.is_alphabetic() && !c.is_numeric())
        || matches!(c, '\u{300}'..='\u{36f}' | '\u{1ab0}'..='\u{1aff}' | '\u{20d0}'..='\u{20ff}' | '\u{fe00}'..='\u{fe0f}' | '\u{fe20}'..='\u{fe2f}')
}

/// The end of the chunk starting at `i`, trying the alternatives of Qwen 3.5's pattern in order
/// (`digits` is how many numbers one chunk may hold):
/// contractions, `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`, `\p{N}`, ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`,
/// `\s*[\r\n]+`, `\s+(?!\S)`, `\s+`.
fn qwen35_chunk_end(chars: &[char], i: usize, digits: usize) -> usize {
    let run = |from: usize, keep: fn(char) -> bool| {
        from + chars[from..].iter().take_while(|&&c| keep(c)).count()
    };
    let is_other = |c: char| !c.is_whitespace() && !is_letter(c) && !c.is_numeric();
    let is_newline = |c: char| c == '\r' || c == '\n';
    let c = chars[i];
    let next = chars.get(i + 1).copied();

    if c == '\'' {
        let tail: String = chars[i + 1..].iter().take(2).map(char::to_ascii_lowercase).collect();
        if let Some(t) = ["s", "t", "re", "ve", "m", "ll", "d"].iter().find(|t| tail.starts_with(*t)) {
            return i + 1 + t.len();
        }
    }
    if is_letter(c) {
        return run(i, is_letter);
    }
    if !is_newline(c) && !c.is_numeric() && next.is_some_and(is_letter) {
        return run(i + 1, is_letter);
    }
    if c.is_numeric() {
        return i + chars[i..].iter().take(digits).take_while(|c| c.is_numeric()).count();
    }
    let symbols = i + usize::from(c == ' ');
    if chars.get(symbols).copied().is_some_and(is_other) {
        return run(run(symbols, is_other), is_newline);
    }
    // Only whitespace is left.
    let end = run(i, char::is_whitespace);
    if let Some(last) = chars[i..end].iter().rposition(|&c| is_newline(c)) {
        return i + last + 1;
    }
    // Leave the last space to the word that follows.
    if end < chars.len() && end - i > 1 {
        end - 1
    } else {
        end
    }
}

/// `qwen35_chunk_end` for Tekken's pattern: camelCase splits, no contractions, one digit, and a
/// symbol run may end in `/`:
/// `[^\r\n\p{L}\p{N}]?U*L+`, `[^\r\n\p{L}\p{N}]?U+L*`, `\p{N}`, ` ?[^\s\p{L}\p{N}]+[\r\n/]*`,
/// then the same whitespace rules. `U` is `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`, `L` is
/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`: letters without case are both.
fn tekken_chunk_end(chars: &[char], i: usize) -> usize {
    let upper = |c: char| is_letter(c) && !c.is_lowercase();
    let lower = |c: char| is_letter(c) && !c.is_uppercase();
    let word = |from: usize| -> Option<usize> {
        let up = from + chars[from..].iter().take_while(|&&c| upper(c)).count();
        let low = |k: usize| k + chars[k..].iter().take_while(|&&c| lower(c)).count();
        // `upper* lower+`, backtracking over letters that have no case, else `upper+`.
        (from..=up).rev().find(|&k| chars.get(k).copied().is_some_and(lower)).map(low)
            .or((up > from).then_some(up))
    };
    let c = chars[i];
    if c != '\r' && c != '\n' && !is_letter(c) && !c.is_numeric() && i + 1 < chars.len() {
        if let Some(e) = word(i + 1) {
            return e;
        }
    }
    if let Some(e) = word(i) {
        return e;
    }
    if c.is_numeric() {
        return i + 1;
    }
    let other = |c: char| !c.is_whitespace() && !is_letter(c) && !c.is_numeric();
    let symbols = i + usize::from(c == ' ');
    if chars.get(symbols).copied().is_some_and(other) {
        let end = symbols + chars[symbols..].iter().take_while(|&&c| other(c)).count();
        return end + chars[end..].iter().take_while(|&&c| matches!(c, '\r' | '\n' | '/')).count();
    }
    qwen35_chunk_end(chars, i, 1)
}

fn split_chunks(pre: PreTokenizer, text: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    match pre {
        PreTokenizer::Spaces => {
            let mut cur = String::new();
            for ch in text.chars() {
                if ch == ' ' && !cur.is_empty() {
                    chunks.push(std::mem::take(&mut cur));
                }
                cur.push(ch);
            }
            if !cur.is_empty() {
                chunks.push(cur);
            }
        }
        PreTokenizer::Qwen35 | PreTokenizer::Inkling2 => {
            let digits = if pre == PreTokenizer::Inkling2 { 3 } else { 1 };
            let chars: Vec<char> = text.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                let end = qwen35_chunk_end(&chars, i, digits);
                chunks.push(chars[i..end].iter().collect());
                i = end;
            }
        }
        PreTokenizer::Tekken => {
            let chars: Vec<char> = text.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                let end = tekken_chunk_end(&chars, i);
                chunks.push(chars[i..end].iter().collect());
                i = end;
            }
        }
    }
    chunks
}

/// GGUF-native tokenizer supporting both GPT-2 byte-level BPE (Inkling-2, Llama 3, Qwen 2/2.5/3,
/// SmolLM) and SentencePiece (Llama 2, Mistral, Gemma, Phi-3), with longest-match special-token
/// splitting so chat control markers always encode as single atomic token IDs.
pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub pre: PreTokenizer,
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
                    .map(|v| v.as_u32().map_or(1, |x| x as i32))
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

        let pre = match gguf.metadata.get("tokenizer.ggml.pre").and_then(|v| v.as_str()) {
            Some("qwen35") => PreTokenizer::Qwen35,
            Some("inkling2") => PreTokenizer::Inkling2,
            Some("pixtral" | "tekken") => PreTokenizer::Tekken,
            _ => PreTokenizer::Spaces,
        };

        Ok(Self {
            kind,
            pre,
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
            pre: PreTokenizer::Spaces,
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
        let chunks = split_chunks(self.pre, text);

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
    /// What each token writes, indexed by id; special tokens write nothing here.
    pub fn text_token_bytes(&self) -> Vec<Vec<u8>> {
        let special: std::collections::HashSet<u32> = self.special_tokens.iter().map(|t| t.1).collect();
        (0..self.id_to_token.len() as u32)
            .map(|id| if special.contains(&id) { Vec::new() } else { self.decode_bytes(&[id]) })
            .collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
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
                bytes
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
                bytes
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

    #[test]
    fn qwen35_keeps_a_run_of_spaces_together() {
        // "\u{120}" is a space and "\u{10a}" a newline in the byte-level alphabet.
        let vocab = ["\u{10a}", "\u{120}", "x", "\u{120}x", "\u{120}\u{120}", "\u{120}\u{120}\u{120}"];
        let pieces: Vec<SpPiece> = vocab
            .iter()
            .map(|p| SpPiece { piece: p.to_string(), score: 0.0, typ: 1 })
            .collect();
        let mut tok = Tokenizer::from_sentencepiece(&pieces, 0, 0).unwrap();
        tok.kind = TokenizerKind::Bpe;
        tok.pre = PreTokenizer::Qwen35;
        tok.merge_ranks.insert(("\u{120}".into(), "\u{120}".into()), 0);
        tok.merge_ranks.insert(("\u{120}\u{120}".into(), "\u{120}".into()), 1);
        tok.merge_ranks.insert(("\u{120}".into(), "x".into()), 2);
        // An indent of four: three spaces as one token, the last space joins the word.
        assert_eq!(tok.encode("\n    x"), [0, 5, 3]);
    }

    #[test]
    fn tekken_chunks() {
        let chunks = |text| split_chunks(PreTokenizer::Tekken, text);
        assert_eq!(chunks("getName HTTPServer iPhone"), ["get", "Name", " HTTPServer", " i", "Phone"]);
        assert_eq!(chunks("it's a//b 12"), ["it", "'s", " a", "//", "b", " ", "1", "2"]);
        assert_eq!(chunks("x:\n\n    y  "), ["x", ":\n\n", "   ", " y", "  "]);
        // Letters without case stay together.
        assert_eq!(chunks("中文abc"), ["中文abc"]);
    }

    #[test]
    fn qwen35_chunks() {
        let chunks = |text| split_chunks(PreTokenizer::Qwen35, text);
        assert_eq!(chunks("it's  12 (&mut x);\n\n    y  "), [
            "it", "'s", " ", " ", "1", "2", " (&", "mut", " x", ");\n\n", "   ", " y", "  "
        ]);
        assert_eq!(chunks("a \n \n  b\t\tc\r\n"), ["a", " \n \n", " ", " b", "\t", "\tc", "\r\n"]);
        assert_eq!(split_chunks(PreTokenizer::Inkling2, "12345 6"), ["123", "45", " ", "6"]);
        // A combining accent stays with its letter.
        assert_eq!(chunks(" e\u{301}t"), [" e\u{301}t"]);
    }
}
