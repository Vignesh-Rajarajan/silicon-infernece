//! Minimal FlatBuffers reader used by the LiteRT-LM container and TFLite parsers.

use std::io;

#[inline]
pub fn u16_le(buf: &[u8], off: usize) -> io::Result<u16> {
    buf.get(off..off + 2)
        .and_then(|s| s.try_into().ok())
        .map(u16::from_le_bytes)
        .ok_or_else(|| eof("u16"))
}

#[inline]
pub fn u32_le(buf: &[u8], off: usize) -> io::Result<u32> {
    buf.get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| eof("u32"))
}

#[inline]
pub fn i32_le(buf: &[u8], off: usize) -> io::Result<i32> {
    buf.get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .map(i32::from_le_bytes)
        .ok_or_else(|| eof("i32"))
}

#[inline]
pub fn u64_le(buf: &[u8], off: usize) -> io::Result<u64> {
    buf.get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .map(u64::from_le_bytes)
        .ok_or_else(|| eof("u64"))
}

#[inline]
pub fn i64_le(buf: &[u8], off: usize) -> io::Result<i64> {
    buf.get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .map(i64::from_le_bytes)
        .ok_or_else(|| eof("i64"))
}

#[inline]
pub fn f32_le(buf: &[u8], off: usize) -> io::Result<f32> {
    buf.get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .map(f32::from_le_bytes)
        .ok_or_else(|| eof("f32"))
}

#[inline]
pub fn u8_at(buf: &[u8], off: usize) -> io::Result<u8> {
    buf.get(off).copied().ok_or_else(|| eof("u8"))
}

fn eof(what: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::UnexpectedEof,
        format!("FlatBuffer truncated while reading {what}"),
    )
}

pub fn indirect(buf: &[u8], off: usize) -> io::Result<usize> {
    add_signed(off, i32_le(buf, off)?)
}

fn add_signed(base: usize, rel: i32) -> io::Result<usize> {
    let dest = base as i64 + rel as i64;
    if dest < 0 {
        Err(eof("signed offset"))
    } else {
        Ok(dest as usize)
    }
}

/// Byte offset of field `idx` inside table `tab`, or 0 if the field is absent.
pub fn field_off(buf: &[u8], tab: usize, idx: usize) -> io::Result<usize> {
    // Table soffset is signed: vtable = tab - soffset (soffset may be negative).
    let vtable = add_signed(tab, -i32_le(buf, tab)?)?;
    let vlen = u16_le(buf, vtable)? as usize;
    let slot = 4 + idx * 2;
    if slot + 2 > vlen {
        return Ok(0);
    }
    let fo = u16_le(buf, vtable + slot)? as usize;
    if fo == 0 {
        Ok(0)
    } else {
        Ok(tab + fo)
    }
}

pub fn read_string(buf: &[u8], off: usize) -> io::Result<String> {
    if off == 0 {
        return Ok(String::new());
    }
    let ptr = add_signed(off, i32_le(buf, off)?)?;
    let n = u32_le(buf, ptr)? as usize;
    let bytes = buf
        .get(ptr + 4..ptr + 4 + n)
        .ok_or_else(|| eof("string"))?;
    Ok(String::from_utf8_lossy(bytes).into_owned())
}

pub fn vec_len(buf: &[u8], off: usize) -> io::Result<usize> {
    if off == 0 {
        return Ok(0);
    }
    let ptr = add_signed(off, i32_le(buf, off)?)?;
    Ok(u32_le(buf, ptr)? as usize)
}

pub fn vec_table(buf: &[u8], off: usize, i: usize) -> io::Result<usize> {
    let ptr = add_signed(off, i32_le(buf, off)?)?;
    let elem = ptr + 4 + i * 4;
    add_signed(elem, i32_le(buf, elem)?)
}

pub fn vec_i32(buf: &[u8], off: usize) -> io::Result<Vec<i32>> {
    let n = vec_len(buf, off)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let ptr = add_signed(off, i32_le(buf, off)?)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(i32_le(buf, ptr + 4 + i * 4)?);
    }
    Ok(out)
}

pub fn vec_f32(buf: &[u8], off: usize) -> io::Result<Vec<f32>> {
    let n = vec_len(buf, off)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let ptr = add_signed(off, i32_le(buf, off)?)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(f32_le(buf, ptr + 4 + i * 4)?);
    }
    Ok(out)
}

pub fn vec_i64(buf: &[u8], off: usize) -> io::Result<Vec<i64>> {
    let n = vec_len(buf, off)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let ptr = add_signed(off, i32_le(buf, off)?)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(i64_le(buf, ptr + 4 + i * 8)?);
    }
    Ok(out)
}

pub fn root_table(buf: &[u8]) -> io::Result<usize> {
    Ok(u32_le(buf, 0)? as usize)
}
