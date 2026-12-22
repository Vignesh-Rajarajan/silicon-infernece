//! Minimal protobuf wire reader for LiteRT-LM `LlmMetadataProto` and SentencePiece `ModelProto`.

use std::io;

#[derive(Debug, Clone, Default)]
pub struct LlmMetadata {
    pub start_token_id: Option<i32>,
    pub stop_token_ids: Vec<i32>,
    pub max_num_tokens: Option<i32>,
    pub jinja_template: String,
    pub thought_channel: String,
    pub thought_start: String,
    pub thought_end: String,
}

#[derive(Debug, Clone)]
pub struct SpPiece {
    pub piece: String,
    pub score: f32,
    pub typ: i32,
}

fn read_varint(buf: &[u8], i: &mut usize) -> io::Result<u64> {
    let mut x = 0u64;
    let mut s = 0;
    loop {
        if *i >= buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated protobuf varint",
            ));
        }
        let c = buf[*i];
        *i += 1;
        x |= ((c & 0x7f) as u64) << s;
        if c < 128 {
            return Ok(x);
        }
        s += 7;
        if s > 63 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "protobuf varint too long",
            ));
        }
    }
}

fn skip_field(buf: &[u8], i: &mut usize, wt: u8) -> io::Result<()> {
    match wt {
        0 => {
            let _ = read_varint(buf, i)?;
        }
        1 => {
            *i = i.saturating_add(8);
        }
        5 => {
            *i = i.saturating_add(4);
        }
        2 => {
            let n = read_varint(buf, i)? as usize;
            *i = i.saturating_add(n);
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported protobuf wire type {wt}"),
            ));
        }
    }
    if *i > buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated protobuf field",
        ));
    }
    Ok(())
}

fn read_len<'a>(buf: &'a [u8], i: &mut usize) -> io::Result<&'a [u8]> {
    let n = read_varint(buf, i)? as usize;
    let start = *i;
    *i = i.saturating_add(n);
    buf.get(start..*i).ok_or_else(|| {
        io::Error::new(io::ErrorKind::UnexpectedEof, "truncated protobuf bytes")
    })
}

fn first_varint_leaf(buf: &[u8]) -> Option<i32> {
    let mut i = 0;
    while i < buf.len() {
        let key = read_varint(buf, &mut i).ok()?;
        let fn_ = (key >> 3) as u32;
        let wt = (key & 7) as u8;
        if wt == 0 {
            let v = read_varint(buf, &mut i).ok()?;
            if fn_ == 1 {
                return Some(v as i32);
            }
        } else if wt == 2 {
            let chunk = read_len(buf, &mut i).ok()?;
            if let Some(v) = first_varint_leaf(chunk) {
                return Some(v);
            }
        } else {
            skip_field(buf, &mut i, wt).ok()?;
        }
    }
    None
}

fn first_string_leaf(buf: &[u8]) -> Option<String> {
    let mut i = 0;
    while i < buf.len() {
        let key = read_varint(buf, &mut i).ok()?;
        let wt = (key & 7) as u8;
        if wt == 2 {
            let chunk = read_len(buf, &mut i).ok()?;
            if let Ok(s) = std::str::from_utf8(chunk) {
                if !s.is_empty() && s.chars().all(|c| !c.is_control() || c == '\n') {
                    return Some(s.to_string());
                }
            }
            if let Some(s) = first_string_leaf(chunk) {
                return Some(s);
            }
        } else {
            skip_field(buf, &mut i, wt).ok()?;
        }
    }
    None
}

pub fn parse_llm_metadata(buf: &[u8]) -> io::Result<LlmMetadata> {
    let mut meta = LlmMetadata::default();
    let mut i = 0;
    while i < buf.len() {
        let key = read_varint(buf, &mut i)?;
        let fn_ = (key >> 3) as u32;
        let wt = (key & 7) as u8;
        match (fn_, wt) {
            (1, 2) => {
                let chunk = read_len(buf, &mut i)?;
                meta.start_token_id = first_varint_leaf(chunk);
            }
            (2, 2) => {
                let chunk = read_len(buf, &mut i)?;
                if let Some(id) = first_varint_leaf(chunk) {
                    meta.stop_token_ids.push(id);
                } else if let Some(s) = first_string_leaf(chunk) {
                    // Some dumps encode stop tokens as strings; keep going.
                    let _ = s;
                }
            }
            (5, 0) => {
                meta.max_num_tokens = Some(read_varint(buf, &mut i)? as i32);
            }
            (7, 2) => {
                let chunk = read_len(buf, &mut i)?;
                meta.jinja_template = String::from_utf8_lossy(chunk).into_owned();
            }
            (8, 2) => {
                let chunk = read_len(buf, &mut i)?;
                parse_thought_channel(chunk, &mut meta)?;
            }
            (_, wt) => skip_field(buf, &mut i, wt)?,
        }
    }
    Ok(meta)
}

fn parse_thought_channel(buf: &[u8], meta: &mut LlmMetadata) -> io::Result<()> {
    let mut i = 0;
    while i < buf.len() {
        let key = read_varint(buf, &mut i)?;
        let fn_ = (key >> 3) as u32;
        let wt = (key & 7) as u8;
        if wt == 2 {
            let chunk = read_len(buf, &mut i)?;
            let s = String::from_utf8_lossy(chunk).into_owned();
            match fn_ {
                1 => meta.thought_channel = s,
                2 => meta.thought_start = s,
                3 => meta.thought_end = s,
                _ => {}
            }
        } else {
            skip_field(buf, &mut i, wt)?;
        }
    }
    Ok(())
}

pub fn parse_sentencepiece(buf: &[u8]) -> io::Result<Vec<SpPiece>> {
    let mut pieces = Vec::new();
    let mut i = 0;
    while i < buf.len() {
        let key = read_varint(buf, &mut i)?;
        let fn_ = (key >> 3) as u32;
        let wt = (key & 7) as u8;
        if fn_ == 1 && wt == 2 {
            let chunk = read_len(buf, &mut i)?;
            pieces.push(parse_sp_piece(chunk)?);
        } else {
            skip_field(buf, &mut i, wt)?;
        }
    }
    Ok(pieces)
}

/// `ModelProto.normalizer_spec.add_dummy_prefix` (field 3 of field 3; proto default true).
pub fn parse_add_dummy_prefix(buf: &[u8]) -> io::Result<bool> {
    let mut add = true;
    let mut i = 0;
    while i < buf.len() {
        let key = read_varint(buf, &mut i)?;
        if key >> 3 == 3 && key & 7 == 2 {
            let spec = read_len(buf, &mut i)?;
            let mut j = 0;
            while j < spec.len() {
                let key = read_varint(spec, &mut j)?;
                if key >> 3 == 3 && key & 7 == 0 {
                    add = read_varint(spec, &mut j)? != 0;
                } else {
                    skip_field(spec, &mut j, (key & 7) as u8)?;
                }
            }
        } else {
            skip_field(buf, &mut i, (key & 7) as u8)?;
        }
    }
    Ok(add)
}

fn parse_sp_piece(buf: &[u8]) -> io::Result<SpPiece> {
    let mut piece = String::new();
    let mut score = 0.0f32;
    let mut typ = 1i32;
    let mut i = 0;
    while i < buf.len() {
        let key = read_varint(buf, &mut i)?;
        let fn_ = (key >> 3) as u32;
        let wt = (key & 7) as u8;
        match (fn_, wt) {
            (1, 2) => {
                let chunk = read_len(buf, &mut i)?;
                piece = String::from_utf8_lossy(chunk).into_owned();
            }
            (2, 5) => {
                if i + 4 > buf.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated sentencepiece score",
                    ));
                }
                score = f32::from_le_bytes(buf[i..i + 4].try_into().unwrap());
                i += 4;
            }
            (3, 0) => {
                typ = read_varint(buf, &mut i)? as i32;
            }
            (_, wt) => skip_field(buf, &mut i, wt)?,
        }
    }
    Ok(SpPiece { piece, score, typ })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_add_dummy_prefix() {
        assert!(parse_add_dummy_prefix(&[]).unwrap());
        // normalizer_spec { name: "x" add_dummy_prefix: <v> }
        for v in [0u8, 1] {
            let model = [0x1a, 0x05, 0x0a, 0x01, b'x', 0x18, v];
            assert_eq!(parse_add_dummy_prefix(&model).unwrap(), v == 1);
        }
    }

    #[test]
    fn parses_tiny_sentencepiece_piece() {
        // ModelProto { pieces { piece: "<bos>" score: 0 type: CONTROL } }
        let mut piece = Vec::new();
        piece.extend_from_slice(&[0x0a, 0x05]);
        piece.extend_from_slice(b"<bos>");
        piece.extend_from_slice(&[0x15, 0, 0, 0, 0]);
        piece.extend_from_slice(&[0x18, 0x03]);
        let mut model = Vec::new();
        model.push(0x0a);
        model.push(piece.len() as u8);
        model.extend_from_slice(&piece);
        let parsed = parse_sentencepiece(&model).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].piece, "<bos>");
        assert_eq!(parsed[0].typ, 3);
    }
}
