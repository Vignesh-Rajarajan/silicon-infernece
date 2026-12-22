//! LiteRT-LM (`.litertlm`) container parser, TFLite front-end, and Gemma 4 Core AI engine.

pub mod coreai;
pub mod fb;
pub mod gemma4;
pub mod interp;
pub mod proto;
pub mod tflite;
pub mod vision;

use std::collections::HashMap;
use std::io;
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

use crate::mmap::MmapFile;

use self::fb::{field_off, read_string, root_table, u32_le, u64_le, u8_at, vec_len, vec_table};

const BLOCK_SIZE: u64 = 16 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionType {
    None = 0,
    GenericBinaryData = 1,
    Deprecated = 2,
    TfLiteModel = 3,
    SpTokenizer = 4,
    LlmMetadataProto = 5,
    HfTokenizerZlib = 6,
    TfLiteWeights = 7,
    EmbeddingMetadataProto = 8,
    ExecutorMetadataProto = 9,
}

impl SectionType {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::GenericBinaryData,
            2 => Self::Deprecated,
            3 => Self::TfLiteModel,
            4 => Self::SpTokenizer,
            5 => Self::LlmMetadataProto,
            6 => Self::HfTokenizerZlib,
            7 => Self::TfLiteWeights,
            8 => Self::EmbeddingMetadataProto,
            9 => Self::ExecutorMetadataProto,
            _ => Self::None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Section {
    pub data_type: SectionType,
    pub begin: u64,
    pub end: u64,
    pub items: HashMap<String, String>,
}

impl Section {
    pub fn model_type(&self) -> Option<&str> {
        self.items.get("model_type").map(|s| s.as_str())
    }

    pub fn bytes<'a>(&self, file: &'a [u8]) -> io::Result<&'a [u8]> {
        let start = self.begin as usize;
        let end = self.end as usize;
        file.get(start..end).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("section [{start}..{end}] exceeds file"),
            )
        })
    }
}

/// Cheaply clonable read-only bytes. File-backed blobs keep the mmap alive, so weights stay
/// in clean, evictable pages instead of being copied into anonymous memory.
#[derive(Clone)]
pub struct Blob {
    src: BlobSrc,
    start: usize,
    len: usize,
}

#[derive(Clone)]
enum BlobSrc {
    Mmap(Arc<MmapFile>),
    Owned(Arc<Vec<u8>>),
}

impl Blob {
    /// Sub-range `[start, start + len)` sharing the same backing storage.
    pub fn slice(&self, start: usize, len: usize) -> io::Result<Blob> {
        if start.checked_add(len).map_or(true, |end| end > self.len) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("range {start}+{len} exceeds blob of {} bytes", self.len),
            ));
        }
        Ok(Blob { src: self.src.clone(), start: self.start + start, len })
    }
}

impl From<Vec<u8>> for Blob {
    fn from(v: Vec<u8>) -> Self {
        let len = v.len();
        Blob { src: BlobSrc::Owned(Arc::new(v)), start: 0, len }
    }
}

impl Deref for Blob {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        let all = match &self.src {
            BlobSrc::Mmap(m) => m.as_bytes(),
            BlobSrc::Owned(v) => v.as_slice(),
        };
        &all[self.start..self.start + self.len]
    }
}

impl std::fmt::Debug for Blob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Blob({} bytes)", self.len)
    }
}

pub struct LiteRtLmFile {
    pub mmap: Arc<MmapFile>,
    pub sections: Vec<Section>,
}

impl LiteRtLmFile {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mmap = Arc::new(MmapFile::open(path)?);
        let sections = parse_header(mmap.as_bytes())?;
        Ok(Self { mmap, sections })
    }

    pub fn bytes(&self) -> &[u8] {
        self.mmap.as_bytes()
    }

    /// Zero-copy view of the section with `model_type`.
    pub fn section_blob(&self, model_type: &str) -> io::Result<Blob> {
        let sec = self.section_by_model_type(model_type).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, format!("missing section {model_type}"))
        })?;
        let len = sec.bytes(self.bytes())?.len();
        Ok(Blob { src: BlobSrc::Mmap(self.mmap.clone()), start: sec.begin as usize, len })
    }

    pub fn section_by_type(&self, ty: SectionType) -> Option<&Section> {
        self.sections.iter().find(|s| s.data_type == ty)
    }

    pub fn section_by_model_type(&self, model_type: &str) -> Option<&Section> {
        self.sections
            .iter()
            .find(|s| s.model_type() == Some(model_type))
    }
}

pub fn is_litertlm_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("litertlm"))
        .unwrap_or(false)
}

pub fn looks_like_litertlm(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && &bytes[..8] == b"LITERTLM"
}

pub fn parse_header(file: &[u8]) -> io::Result<Vec<Section>> {
    if file.len() < 32 || &file[..8] != b"LITERTLM" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a LITERTLM container",
        ));
    }
    let hdr_end = u64_le(file, 24)? as usize;
    if hdr_end < 32 || hdr_end > file.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid LITERTLM header_end_offset",
        ));
    }
    let fb = &file[32..hdr_end];
    let root = root_table(fb)?;
    let sec_off = field_off(fb, root, 1).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "section_metadata field: {e} (file_len={}, hdr_end={}, fb_len={}, root={})",
                file.len(),
                hdr_end,
                fb.len(),
                root
            ),
        )
    })?;
    if sec_off == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "LITERTLM header missing section_metadata",
        ));
    }
    let sec_tab = fb::indirect(fb, sec_off)?;
    let objs_off = field_off(fb, sec_tab, 0).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("section objects field: {e} (sec_off={sec_off}, sec_tab={sec_tab}, fb_len={})", fb.len()),
        )
    })?;
    let n = vec_len(fb, objs_off)?;
    let mut sections = Vec::with_capacity(n);
    for i in 0..n {
        let tab = vec_table(fb, objs_off, i)?;
        let items_off = field_off(fb, tab, 0)?;
        let begin_off = field_off(fb, tab, 1)?;
        let end_off = field_off(fb, tab, 2)?;
        let dtype_off = field_off(fb, tab, 3)?;
        let begin = if begin_off != 0 {
            u64_le(fb, begin_off)?
        } else {
            0
        };
        let end = if end_off != 0 { u64_le(fb, end_off)? } else { 0 };
        let dtype = if dtype_off != 0 {
            SectionType::from_u8(u8_at(fb, dtype_off)?)
        } else {
            SectionType::None
        };
        if begin % BLOCK_SIZE != 0 && begin != 0 {
            // Alignment is part of the format; keep going so a slightly unusual file still loads.
        }
        let mut items = HashMap::new();
        if items_off != 0 {
            for j in 0..vec_len(fb, items_off)? {
                let kv = vec_table(fb, items_off, j)?;
                let key = read_string(fb, field_off(fb, kv, 0)?)?;
                let vtype_off = field_off(fb, kv, 1)?;
                let value_off = field_off(fb, kv, 2)?;
                let vtype = if vtype_off != 0 {
                    u8_at(fb, vtype_off)?
                } else {
                    0
                };
                let value = parse_vdata(fb, vtype, value_off)?;
                items.insert(key, value);
            }
        }
        sections.push(Section {
            data_type: dtype,
            begin,
            end,
            items,
        });
    }
    Ok(sections)
}

fn parse_vdata(fb: &[u8], vtype: u8, value_off: usize) -> io::Result<String> {
    if value_off == 0 {
        return Ok(String::new());
    }
    let tab = fb::indirect(fb, value_off)?;
    let field0 = field_off(fb, tab, 0)?;
    if field0 == 0 {
        return Ok(String::new());
    }
    // VData union: 9 = StringValue. Other scalars stringify.
    match vtype {
        9 => read_string(fb, field0),
        8 => Ok((u8_at(fb, field0)? != 0).to_string()),
        1 | 2 => Ok(u8_at(fb, field0)?.to_string()),
        _ => Ok(u32_le(fb, field0)?.to_string()),
    }
}

/// Extract the Apple Core AI `.aimodel` payload (`LCAI`) from a TFLite section.
pub fn extract_lcai(section: &[u8]) -> io::Result<LcaiAsset> {
    let magic = section
        .windows(4)
        .position(|w| w == b"LCAI")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "LCAI magic not found"))?;
    if magic < 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "LCAI header truncated",
        ));
    }
    let header_size = u32_le(section, magic - 8)? as usize;
    let toc = magic - 8;
    let data_start = toc + header_size + 4;
    if data_start > section.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "LCAI data_start exceeds section",
        ));
    }
    // TOC entries are length-prefixed names followed by u64 offset/size. Fall back to
    // scanning for the three well-known filenames if the structured walk fails.
    let mut files = parse_lcai_toc(section, toc, header_size, data_start).unwrap_or_default();
    let have_all = ["main.hash", "main.mlirb", "metadata.json"]
        .iter()
        .all(|want| files.iter().any(|(n, data)| n == want && !data.is_empty()));
    if !have_all {
        files = scan_lcai_files(section, data_start)?;
    }
    Ok(LcaiAsset { files })
}

#[derive(Debug, Clone)]
pub struct LcaiAsset {
    pub files: Vec<(String, Vec<u8>)>,
}

fn parse_lcai_toc(
    section: &[u8],
    toc: usize,
    header_size: usize,
    data_start: usize,
) -> io::Result<Vec<(String, Vec<u8>)>> {
    let mut files = Vec::new();
    let mut off = toc + 16;
    let toc_end = toc + header_size;
    while off + 8 < toc_end.min(section.len()) {
        // Try: u32 name_len, name, u64 offset, u64 size
        if off + 4 > section.len() {
            break;
        }
        let nlen = u32_le(section, off)? as usize;
        if nlen == 0 || nlen > 64 || off + 4 + nlen + 16 > section.len() {
            off += 1;
            continue;
        }
        let name_bytes = &section[off + 4..off + 4 + nlen];
        if !name_bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'.' || *b == b'_')
        {
            off += 1;
            continue;
        }
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        let meta = off + 4 + nlen;
        let offset = u64_le(section, meta)? as usize;
        let size = u64_le(section, meta + 8)? as usize;
        let start = match data_start.checked_add(offset) {
            Some(v) => v,
            None => {
                off += 1;
                continue;
            }
        };
        let end = match start.checked_add(size) {
            Some(v) => v,
            None => {
                off += 1;
                continue;
            }
        };
        if end <= section.len() && (name == "main.hash" || name == "main.mlirb" || name == "metadata.json")
        {
            let mut data = section[start..end].to_vec();
            if name == "metadata.json" {
                if let Some(pos) = data.iter().position(|&b| b == b'{') {
                    data = data[pos..].to_vec();
                }
            }
            files.push((name, data));
            off = meta + 16;
        } else {
            off += 1;
        }
    }
    Ok(files)
}

fn scan_lcai_files(section: &[u8], data_start: usize) -> io::Result<Vec<(String, Vec<u8>)>> {
    // Known layout from Gemma 4 E2B: hash 32 bytes, mlirb, metadata.json with optional leading NUL.
    if data_start + 32 > section.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "LCAI payload too small",
        ));
    }
    let hash = section[data_start..data_start + 32].to_vec();
    let rest = &section[data_start + 32..];
    if rest.windows(6).position(|w| w == b"MLIR22").is_none() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "MLIR22 magic not found"));
    }
    let json_key = rest
        .windows(14)
        .position(|w| w == b"\"assetVersion\"")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "metadata.json not found"))?;
    let json_pos = rest[..json_key]
        .iter()
        .rposition(|&b| b == b'{')
        .unwrap_or(json_key);
    // Keep the Core AI container prefix that precedes the MLIR22 magic.
    let mlir = rest[..json_pos].to_vec();
    // Trim trailing NULs before JSON.
    let mut mlir = mlir;
    while mlir.last() == Some(&0) {
        mlir.pop();
    }
    let mut json = rest[json_pos..].to_vec();
    if let Some(end) = json.iter().rposition(|&b| b == b'}') {
        json.truncate(end + 1);
    }
    Ok(vec![
        ("main.hash".into(), hash),
        ("main.mlirb".into(), mlir),
        ("metadata.json".into(), json),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_litertlm_magic() {
        let err = parse_header(b"GGUF............................").unwrap_err();
        assert!(err.to_string().contains("LITERTLM"));
    }
}
