use std::collections::HashMap;
use std::io;

use crate::gguf::{GgufFile, MetadataValue};

/// Minimal GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata,
/// with longest-match special-token splitting so chat control tokens (e.g.
/// `<|message_user|>`, `<|content_text|>`, `<|end_message|>`, `<|content_model_end_sampling|>`)
/// always encode as single token IDs.
pub struct Tokenizer {
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub eos_token_id: u32,
    pub eot_token_id: u32,
    /// Special/control tokens sorted by descending length for greedy longest-match splitting.
    special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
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
            let is_angle_special = tok.starts_with("<|") && tok.ends_with("|>") && tok.len() >= 5;
            if is_ctrl || is_angle_special {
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
            id_to_token,
            token_to_id,
            merge_ranks,
            eos_token_id,
            eot_token_id,
            special_tokens,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Looks up the exact token ID for a vocabulary string (including special tokens).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Encodes UTF-8 text into token IDs, matching special/control tokens as single atomic IDs
    /// and running greedy BPE merges on the plain text segments between them.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.special_tokens.is_empty() || !text.contains("<|") {
            return self.encode_plain(text);
        }

        let mut ids = Vec::new();
        let mut rest = text;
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
                    ids.extend(self.encode_plain(&rest[..pos]));
                }
                ids.push(id);
                rest = &rest[pos + len..];
            } else {
                ids.extend(self.encode_plain(rest));
                break;
            }
        }
        ids
    }

    /// Encodes plain UTF-8 text (no special tokens) using greedy BPE merges.
    fn encode_plain(&self, text: &str) -> Vec<u32> {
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

    /// Decodes a sequence of token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(tok) = self.id_to_token.get(id as usize) {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        // Special tokens not in GPT-2 byte map
                        bytes.extend_from_slice(tok.as_bytes());
                        break;
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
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
