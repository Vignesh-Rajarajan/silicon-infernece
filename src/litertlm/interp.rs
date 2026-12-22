//! CPU TFLite interpreter for Gemma 4 front-end graphs: embedder, PLE, aux
//! RoPE/mask/KV update, vision encoder, adapter, and EOI.
//!
//! Memory model: weights are zero-copy views of the mmap, constants are decoded when an op
//! first needs them, and every tensor is dropped after its last consumer. Dense buffers are
//! `Arc`s, so reshapes are free and an op holding the only reference works in place.
//!
//! Quantized activations are held as f32 already snapped to their integer grid ("fake
//! quant"), so any op can consume them without knowing the scale.

use std::borrow::Cow;
use std::io;
use std::sync::Arc;

use rayon::prelude::*;

use crate::quant::fp4::{f16_to_f32, f32_to_f16};

use super::tflite::{
    option_bool, option_f32, option_i32, option_i32_vec, Operator, Quantization, Tensor,
    TensorType, TfLiteModel,
};
use super::Blob;

#[derive(Clone, Debug)]
pub enum Data {
    F32(Arc<Vec<f32>>),
    F16(Arc<Vec<u16>>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
    /// Constant signed integers of `bits` width, packed LSB-first.
    Packed {
        raw: Blob,
        bits: usize,
        quant: Option<Arc<Quantization>>,
    },
}

impl Data {
    pub fn f32(v: Vec<f32>) -> Self {
        Data::F32(Arc::new(v))
    }
    fn f16(v: Vec<u16>) -> Self {
        Data::F16(Arc::new(v))
    }
    fn is_int(&self) -> bool {
        matches!(self, Data::I32(_) | Data::I64(_) | Data::Bool(_))
    }
}

#[derive(Clone, Debug)]
pub struct Value {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Value {
    fn new(shape: Vec<usize>, data: Data) -> Self {
        Value { shape, data }
    }

    /// Element count (1 for a scalar, 0 if any dimension is 0).
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn f32s(&self) -> io::Result<Vec<f32>> {
        Ok(self.f32_slice()?.into_owned())
    }

    /// Like `f32s`, but reuses the buffer when this is its only owner.
    fn into_f32s(self) -> io::Result<Vec<f32>> {
        match self.data {
            Data::F32(v) => Ok(Arc::try_unwrap(v).unwrap_or_else(|v| (*v).clone())),
            _ => self.f32s(),
        }
    }

    pub fn f32_slice(&self) -> io::Result<Cow<'_, [f32]>> {
        Ok(match &self.data {
            Data::F32(v) => Cow::Borrowed(v.as_slice()),
            Data::F16(v) => Cow::Owned(v.par_iter().map(|&x| f16_to_f32(x)).collect()),
            Data::I32(v) => Cow::Owned(v.iter().map(|&x| x as f32).collect()),
            Data::I64(v) => Cow::Owned(v.iter().map(|&x| x as f32).collect()),
            Data::Bool(v) => Cow::Owned(v.iter().map(|&x| x as u8 as f32).collect()),
            Data::Packed { raw, bits, quant } => {
                Cow::Owned(dequant(raw, *bits, quant.as_deref(), &self.shape)?)
            }
        })
    }

    fn i64s(&self) -> io::Result<Vec<i64>> {
        match &self.data {
            Data::I32(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            Data::I64(v) => Ok(v.clone()),
            Data::Bool(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            _ => Err(bad("expected integer tensor")),
        }
    }

    pub fn i32s(&self) -> io::Result<Vec<i32>> {
        match &self.data {
            Data::I32(v) => Ok(v.clone()),
            _ => Ok(self.i64s()?.into_iter().map(|x| x as i32).collect()),
        }
    }

    pub fn bools(&self) -> io::Result<Vec<bool>> {
        match &self.data {
            Data::Bool(v) => Ok(v.clone()),
            Data::I32(_) | Data::I64(_) => Ok(self.i64s()?.into_iter().map(|x| x != 0).collect()),
            _ => Ok(self.f32_slice()?.iter().map(|&x| x != 0.0).collect()),
        }
    }
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn as_usize_shape(shape: &[i32]) -> Vec<usize> {
    shape.iter().map(|&d| d.max(0) as usize).collect()
}

fn norm_axis(axis: i32, rank: usize) -> io::Result<usize> {
    let a = if axis < 0 { axis + rank as i32 } else { axis };
    if a < 0 || a as usize >= rank {
        return Err(bad(format!("axis {axis} out of range for rank {rank}")));
    }
    Ok(a as usize)
}

pub struct Interpreter<'a> {
    pub model: &'a TfLiteModel,
    pub bytes: &'a Blob,
}

impl<'a> Interpreter<'a> {
    pub fn new(model: &'a TfLiteModel, bytes: &'a Blob) -> Self {
        Self { model, bytes }
    }

    /// Run a signature. `inputs` follow the signature's declared input order.
    pub fn run_signature(&self, key: &str, inputs: Vec<Value>) -> io::Result<Vec<(String, Value)>> {
        let sig = self
            .model
            .signature(key)
            .ok_or_else(|| bad(format!("missing TFLite signature '{key}'")))?;
        let sg = self
            .model
            .subgraphs
            .get(sig.subgraph_index as usize)
            .ok_or_else(|| bad("signature subgraph index out of range"))?;
        if inputs.len() != sig.inputs.len() || inputs.len() != sg.inputs.len() {
            return Err(bad(format!(
                "signature '{key}' expected {} inputs, got {}",
                sig.inputs.len(),
                inputs.len()
            )));
        }
        let mut named: Vec<(u32, Value)> =
            sig.inputs.iter().map(|(_, t)| *t).zip(inputs).collect();
        let mut ordered = Vec::with_capacity(named.len());
        for &t in &sg.inputs {
            let i = named
                .iter()
                .position(|(n, _)| *n as i32 == t)
                .ok_or_else(|| bad(format!("signature '{key}' does not bind tensor {t}")))?;
            ordered.push(named.swap_remove(i).1);
        }
        let mut outs: Vec<Option<Value>> = self
            .run_subgraph(sig.subgraph_index as usize, ordered)?
            .into_iter()
            .map(Some)
            .collect();
        sig.outputs
            .iter()
            .map(|(name, t)| {
                let v = sg
                    .outputs
                    .iter()
                    .position(|&o| o == *t as i32)
                    .and_then(|i| outs[i].take())
                    .ok_or_else(|| bad(format!("signature '{key}' missing output '{name}'")))?;
                Ok((name.clone(), v))
            })
            .collect()
    }

    /// Run a subgraph with inputs and outputs in the subgraph's own order.
    pub fn run_subgraph(&self, sg_idx: usize, inputs: Vec<Value>) -> io::Result<Vec<Value>> {
        let sg = self
            .model
            .subgraphs
            .get(sg_idx)
            .ok_or_else(|| bad("subgraph index out of range"))?;
        if inputs.len() != sg.inputs.len() {
            return Err(bad(format!(
                "subgraph '{}' expected {} inputs, got {}",
                sg.name,
                sg.inputs.len(),
                inputs.len()
            )));
        }
        let mut regs: Vec<Option<Value>> = vec![None; sg.tensors.len()];
        for (&slot, value) in sg.inputs.iter().zip(inputs) {
            regs[slot as usize] = Some(value);
        }

        // Index of the last op reading each tensor; `usize::MAX` keeps subgraph outputs.
        let mut last_use: Vec<Option<usize>> = vec![None; sg.tensors.len()];
        for (op_i, op) in sg.operators.iter().enumerate() {
            for &t in op.inputs.iter().filter(|&&t| t >= 0) {
                last_use[t as usize] = Some(op_i);
            }
        }
        for &t in &sg.outputs {
            last_use[t as usize] = Some(usize::MAX);
        }

        let n_ops = sg.operators.len();
        for (op_i, op) in sg.operators.iter().enumerate() {
            if n_ops >= 1000 && op_i % 256 == 0 {
                eprintln!("  {} op {op_i}/{n_ops}", sg.name);
            }
            let mut ins = Vec::with_capacity(op.inputs.len());
            for (k, &t) in op.inputs.iter().enumerate() {
                if t < 0 {
                    ins.push(None);
                    continue;
                }
                let slot = &mut regs[t as usize];
                if slot.is_none() {
                    *slot = self.load_constant(&sg.tensors[t as usize])?;
                }
                // Hand over ownership on the final read so the op can reuse the buffer.
                let done = last_use[t as usize] == Some(op_i) && !op.inputs[k + 1..].contains(&t);
                // Still empty means an optional input, e.g. RESHAPE's placeholder shape tensor.
                // Ops that require the input report it as missing.
                ins.push(if done { slot.take() } else { slot.clone() });
            }
            let outs = self.exec_op(sg_idx, op, ins).map_err(|e| {
                io::Error::new(e.kind(), format!("'{}' op {op_i}: {e}", sg.name))
            })?;
            if outs.len() != op.outputs.len() {
                return Err(bad(format!(
                    "'{}' op {op_i} produced {} of {} outputs",
                    sg.name,
                    outs.len(),
                    op.outputs.len()
                )));
            }
            for (&t, v) in op.outputs.iter().zip(outs) {
                if t >= 0 && last_use[t as usize].is_some() {
                    regs[t as usize] = Some(v);
                }
            }
        }

        sg.outputs
            .iter()
            .map(|&t| {
                let tensor = &sg.tensors[t as usize];
                match regs[t as usize].clone() {
                    Some(v) => Ok(v),
                    None => self
                        .load_constant(tensor)?
                        .ok_or_else(|| bad(format!("output '{}' not computed", tensor.name))),
                }
            })
            .collect()
    }

    /// Decode a constant tensor, or `None` if the tensor has no buffer (an activation).
    fn load_constant(&self, tensor: &Tensor) -> io::Result<Option<Value>> {
        let Some((offset, len)) = self.model.buffer_range(tensor.buffer)? else {
            return Ok(None);
        };
        let blob = self.bytes.slice(offset, len)?;
        let shape = as_usize_shape(&tensor.shape);
        let n: usize = shape.iter().product();
        let raw: &[u8] = &blob;
        let need = match tensor.dtype {
            TensorType::Int4 => n.div_ceil(2),
            TensorType::Int2 => n.div_ceil(4),
            other => n * other.element_size(),
        };
        if raw.len() < need {
            return Err(bad(format!(
                "constant '{}' needs {need} bytes, has {}",
                tensor.name,
                raw.len()
            )));
        }
        let packed = |bits| Data::Packed { raw: blob.clone(), bits, quant: tensor.quant.clone() };
        let data = match tensor.dtype {
            TensorType::Float32 => Data::f32(le_words(raw, n, f32::from_le_bytes)),
            TensorType::Float16 => Data::f16(le_words(raw, n, u16::from_le_bytes)),
            TensorType::Int32 => Data::I32(le_words(raw, n, i32::from_le_bytes)),
            TensorType::Int64 => Data::I64(le_words(raw, n, i64::from_le_bytes)),
            TensorType::Bool => Data::Bool(raw[..n].iter().map(|&b| b != 0).collect()),
            TensorType::Int8 => packed(8),
            TensorType::Int4 => packed(4),
            TensorType::Int2 => packed(2),
            other => {
                return Err(bad(format!(
                    "unsupported constant dtype {other:?} for {}",
                    tensor.name
                )))
            }
        };
        Ok(Some(Value::new(shape, data)))
    }

    fn exec_op(&self, sg_idx: usize, op: &Operator, mut ins: Vec<Option<Value>>) -> io::Result<Vec<Value>> {
        let code = self
            .model
            .operator_codes
            .get(op.opcode_index as usize)
            .ok_or_else(|| bad("opcode index out of range"))?;
        let builtin = code.builtin;
        let opts = op.builtin_options;
        let out_tensor = op
            .outputs
            .first()
            .and_then(|&t| self.model.subgraphs[sg_idx].tensors.get(t as usize))
            .ok_or_else(|| bad(format!("op {builtin} has no output")))?;

        // Fused activation: field 0 of Add/FullyConnected/Mul/Sub/Div options.
        if matches!(builtin, 0 | 9 | 18 | 41 | 42) && option_i8(self.bytes, opts, 0)? != 0 {
            return Err(bad(format!("op {builtin}: fused activations are not supported")));
        }

        if builtin == 206 {
            // STABLEHLO_COMPOSITE: run its decomposition.
            let sub = option_i32(self.bytes, op.builtin_options_2, 1)? as usize;
            return self.run_subgraph(sub, ins.into_iter().flatten().collect());
        }

        let mut take = |k: usize| -> io::Result<Value> {
            ins.get_mut(k)
                .and_then(|v| v.take())
                .ok_or_else(|| bad(format!("op {builtin} missing input {k}")))
        };

        let out = match builtin {
            0 => arith(take(0)?, take(1)?, |a, b| a + b, |a, b| a.wrapping_add(b))?,
            2 => {
                let axis = option_i32(self.bytes, opts, 0)?;
                concat(ins.into_iter().flatten().collect(), axis)?
            }
            6 => {
                let v = take(0)?;
                Value::new(v.shape.clone(), Data::f32(v.into_f32s()?))
            }
            7 => embedding_lookup(&take(0)?, &take(1)?)?,
            9 => {
                let keep = option_bool(self.bytes, opts, 2)?;
                let (x, w) = (take(0)?, take(1)?);
                fully_connected(&x, &w, take(2).ok().as_ref(), keep)?
            }
            18 => arith(take(0)?, take(1)?, |a, b| a * b, |a, b| a.wrapping_mul(b))?,
            22 => {
                let v = take(0)?;
                let shape = match take(1) {
                    Ok(s) => s.i32s()?,
                    Err(_) => option_i32_vec(self.bytes, opts, 0)?,
                };
                reshape(v, &shape)?
            }
            25 => softmax(take(0)?, option_f32(self.bytes, opts, 0)?)?,
            36 => gather(&take(0)?, &take(1)?, option_i32(self.bytes, opts, 0)?)?,
            39 => transpose(&take(0)?, &take(1)?)?,
            41 => arith(take(0)?, take(1)?, |a, b| a - b, |a, b| a.wrapping_sub(b))?,
            42 => arith(take(0)?, take(1)?, |a, b| a / b, |a, b| a.checked_div(b).unwrap_or(0))?,
            53 => cast(take(0)?, out_tensor.dtype)?,
            58 => compare(&take(0)?, &take(1)?, |a, b| a < b, |a, b| a < b)?,
            59 => unary(take(0)?, |x| -x, Some(|x: i64| x.wrapping_neg()))?,
            61 => compare(&take(0)?, &take(1)?, |a, b| a > b, |a, b| a > b)?,
            62 => compare(&take(0)?, &take(1)?, |a, b| a >= b, |a, b| a >= b)?,
            63 => compare(&take(0)?, &take(1)?, |a, b| a <= b, |a, b| a <= b)?,
            64 | 123 => select(&take(0)?, &take(1)?, &take(2)?)?,
            65 => slice(&take(0)?, &take(1)?, &take(2)?)?,
            66 => unary(take(0)?, f32::sin, None)?,
            71 => compare(&take(0)?, &take(1)?, |a, b| a == b, |a, b| a == b)?,
            72 => compare(&take(0)?, &take(1)?, |a, b| a != b, |a, b| a != b)?,
            74 => {
                let keep = option_bool(self.bytes, opts, 0)?;
                reduce(&take(0)?, &take(1)?, keep, Reduce::Sum)?
            }
            76 => unary(take(0)?, |x| 1.0 / x.sqrt(), None)?,
            82 => {
                let keep = option_bool(self.bytes, opts, 0)?;
                reduce(&take(0)?, &take(1)?, keep, Reduce::Max)?
            }
            83 => {
                let axis = option_i32(self.bytes, opts, 1)?;
                pack(ins.into_iter().flatten().collect(), axis)?
            }
            84 => logical(&take(0)?, &take(1)?, |a, b| a || b)?,
            85 => {
                let axis = option_i32(self.bytes, opts, 0)?;
                one_hot(&take(0)?, &take(1)?, &take(2)?, &take(3)?, axis)?
            }
            86 => logical(&take(0)?, &take(1)?, |a, b| a && b)?,
            87 => {
                let v = take(0)?;
                let bits = v.bools()?.into_iter().map(|x| !x).collect();
                Value::new(v.shape, Data::Bool(bits))
            }
            95 => arith(
                take(0)?,
                take(1)?,
                |a, b| a - (a / b).floor() * b,
                |a, b| if b == 0 { 0 } else { (a % b + b) % b },
            )?,
            108 => unary(take(0)?, f32::cos, None)?,
            114 => {
                let v = take(0)?;
                Value::new(v.shape.clone(), Data::f32(v.into_f32s()?))
            }
            126 => {
                let adj_x = option_bool(self.bytes, opts, 0)?;
                let adj_y = option_bool(self.bytes, opts, 1)?;
                batch_matmul(&take(0)?, &take(1)?, adj_x, adj_y)?
            }
            140 => {
                let keep = option_bool(self.bytes, opts, 0)?;
                reduce(&take(0)?, &take(1)?, keep, Reduce::All)?
            }
            150 => {
                let approx = option_bool(self.bytes, opts, 0)?;
                unary(take(0)?, move |x| gelu(x, approx), None)?
            }
            151 => dynamic_update_slice(take(0)?, &take(1)?, &take(2)?)?,
            158 => unary(
                take(0)?,
                // Rust's `signum(0.0)` is 1.0; TFLite's SIGN(0) is 0.
                |x| if x == 0.0 { 0.0 } else { x.signum() },
                Some(|x: i64| x.signum()),
            )?,
            other => {
                return Err(bad(format!(
                    "unsupported TFLite opcode {other} ({})",
                    code.custom
                )))
            }
        };
        // Ops that compute new values must round and saturate to a quantized output's grid.
        // Data-movement ops keep values that are already on it.
        let computes = matches!(builtin, 0 | 9 | 18 | 25 | 41 | 42 | 114 | 126 | 150);
        Ok(vec![if computes { snap_to_grid(out, out_tensor)? } else { out }])
    }
}

fn option_i8(buf: &[u8], table: usize, field: usize) -> io::Result<i8> {
    Ok(if table == 0 {
        0
    } else {
        match super::fb::field_off(buf, table, field)? {
            0 => 0,
            off => super::fb::u8_at(buf, off)? as i8,
        }
    })
}

fn le_words<const W: usize, T>(raw: &[u8], n: usize, f: impl Fn([u8; W]) -> T) -> Vec<T> {
    raw.chunks_exact(W).take(n).map(|c| f(c.try_into().unwrap())).collect()
}

// ---------------------------------------------------------------------------------------
// Quantization
// ---------------------------------------------------------------------------------------

/// Round and saturate to the integer grid of a quantized activation tensor.
fn snap_to_grid(v: Value, tensor: &Tensor) -> io::Result<Value> {
    let (lo, hi) = match tensor.dtype {
        TensorType::Int8 => (-128.0f32, 127.0f32),
        TensorType::Int16 => (-32768.0, 32767.0),
        TensorType::UInt8 => (0.0, 255.0),
        _ => return Ok(v),
    };
    let q = tensor
        .quant
        .as_deref()
        .filter(|q| q.scale.len() == 1 && q.scale[0] > 0.0)
        .ok_or_else(|| bad(format!("'{}' needs a per-tensor scale", tensor.name)))?;
    let (scale, zp) = scale_zp(Some(q), 0);
    let zp = zp as f32;
    let inv = 1.0 / scale;
    unary(v, move |x| ((x * inv).round() + zp).clamp(lo, hi).mul_add(scale, -zp * scale), None)
}

fn scale_zp(q: Option<&Quantization>, row: usize) -> (f32, i64) {
    let Some(q) = q.filter(|q| !q.scale.is_empty()) else {
        return (1.0, 0);
    };
    let zp = match q.zero_point.len() {
        0 => 0,
        n => q.zero_point[row.min(n - 1)],
    };
    (q.scale[row.min(q.scale.len() - 1)], zp)
}

/// Decode `out.len()` packed integers starting at element `first`.
fn dequant_range(raw: &[u8], bits: usize, first: usize, (scale, zp): (f32, i64), out: &mut [f32]) -> io::Result<()> {
    if ((first + out.len()) * bits).div_ceil(8) > raw.len() {
        return Err(bad(format!("int{bits} data truncated")));
    }
    let real = |v: i8| (v as i64 - zp) as f32 * scale;
    match bits {
        8 => {
            for (o, &b) in out.iter_mut().zip(&raw[first..]) {
                *o = real(b as i8);
            }
        }
        2 | 4 => {
            let mut lut = [0.0f32; 16];
            for (v, l) in lut.iter_mut().enumerate().take(1 << bits) {
                // Sign-extend from `bits`.
                *l = real(((v as u8) << (8 - bits)) as i8 >> (8 - bits));
            }
            let mask = (1u8 << bits) - 1;
            for (k, o) in out.iter_mut().enumerate() {
                let bit = (first + k) * bits;
                *o = lut[((raw[bit / 8] >> (bit % 8)) & mask) as usize];
            }
        }
        _ => return Err(bad(format!("unsupported packed width {bits}"))),
    }
    Ok(())
}

/// Decode a whole tensor quantized per-tensor or along dimension 0.
fn dequant(raw: &[u8], bits: usize, q: Option<&Quantization>, shape: &[usize]) -> io::Result<Vec<f32>> {
    if let Some(q) = q {
        if q.scale.len() > 1 && (q.quantized_dimension != 0 || shape.first() != Some(&q.scale.len())) {
            return Err(bad("only per-tensor or axis-0 quantization is supported"));
        }
    }
    let n: usize = shape.iter().product();
    let rows = shape.first().copied().unwrap_or(1).max(1);
    let mut out = vec![0.0f32; n];
    out.par_chunks_mut((n / rows).max(1))
        .enumerate()
        .try_for_each(|(r, chunk)| dequant_range(raw, bits, r * (n / rows), scale_zp(q, r), chunk))?;
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Broadcasting and elementwise ops
// ---------------------------------------------------------------------------------------

fn broadcast_shapes(a: &[usize], b: &[usize]) -> io::Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let dim = |s: &[usize], i: usize| if i < n - s.len() { 1 } else { s[i - (n - s.len())] };
    (0..n)
        .map(|i| match (dim(a, i), dim(b, i)) {
            (x, y) if x == y => Ok(x),
            (1, y) => Ok(y),
            (x, 1) => Ok(x),
            _ => Err(bad(format!("cannot broadcast {a:?} with {b:?}"))),
        })
        .collect()
}

/// Row-major strides, with 0 for size-1 dimensions so they broadcast.
fn strides(shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0; shape.len()];
    let mut s = 1;
    for d in (0..shape.len()).rev() {
        out[d] = if shape[d] == 1 { 0 } else { s };
        s *= shape[d];
    }
    out
}

/// Maps rows (runs along the last dimension) of an index space to offsets in a buffer.
struct Rows {
    dims: Vec<usize>,
    strides: Vec<usize>,
    /// Row length.
    len: usize,
    /// Step between consecutive elements of a row.
    step: usize,
}

impl Rows {
    /// `strides` are right-aligned against `space`; missing leading dimensions broadcast.
    fn new(space: &[usize], strides: &[usize]) -> Self {
        let mut full = vec![0; space.len() - strides.len()];
        full.extend_from_slice(strides);
        let len = space.last().copied().unwrap_or(1);
        let step = full.pop().unwrap_or(0);
        let dims = space[..space.len().saturating_sub(1)].to_vec();
        Rows { dims, strides: full, len, step }
    }

    fn start(&self, mut row: usize) -> usize {
        let mut off = 0;
        for (&d, &s) in self.dims.iter().zip(&self.strides).rev() {
            off += (row % d) * s;
            row /= d;
        }
        off
    }
}

/// Rows per rayon task, so tiny rows do not drown in scheduling overhead.
fn row_grain(len: usize) -> usize {
    (16384 / len.max(1)).max(1)
}

fn zip_broadcast<A, B, O>(a: &[A], a_shape: &[usize], b: &[B], b_shape: &[usize], f: impl Fn(A, B) -> O + Sync) -> io::Result<(Vec<usize>, Vec<O>)>
where
    A: Copy + Sync,
    B: Copy + Sync,
    O: Copy + Send + Default,
{
    let shape = broadcast_shapes(a_shape, b_shape)?;
    let mut out = vec![O::default(); shape.iter().product()];
    let ra = Rows::new(&shape, &strides(a_shape));
    let rb = Rows::new(&shape, &strides(b_shape));
    out.par_chunks_mut(ra.len.max(1))
        .with_min_len(row_grain(ra.len))
        .enumerate()
        .for_each(|(r, row)| {
            let (oa, ob) = (ra.start(r), rb.start(r));
            let n = row.len();
            match (ra.step, rb.step) {
                (1, 1) => {
                    for ((o, &x), &y) in row.iter_mut().zip(&a[oa..oa + n]).zip(&b[ob..ob + n]) {
                        *o = f(x, y);
                    }
                }
                (1, 0) => {
                    let y = b[ob];
                    for (o, &x) in row.iter_mut().zip(&a[oa..oa + n]) {
                        *o = f(x, y);
                    }
                }
                (0, 1) => {
                    let x = a[oa];
                    for (o, &y) in row.iter_mut().zip(&b[ob..ob + n]) {
                        *o = f(x, y);
                    }
                }
                _ => row.fill(f(a[oa], b[ob])),
            }
        });
    Ok((shape, out))
}

/// `a op b` for f32 or integer tensors; integer inputs stay integer.
fn arith(a: Value, b: Value, f: impl Fn(f32, f32) -> f32 + Sync, g: impl Fn(i64, i64) -> i64 + Sync) -> io::Result<Value> {
    if a.data.is_int() && b.data.is_int() {
        let (shape, out) = zip_broadcast(&a.i64s()?, &a.shape, &b.i64s()?, &b.shape, g)?;
        return Ok(Value::new(shape, int_like(&a.data, out)));
    }
    let shape = broadcast_shapes(&a.shape, &b.shape)?;
    if shape != a.shape {
        let (shape, out) = zip_broadcast(&a.f32_slice()?, &a.shape, &b.f32_slice()?, &b.shape, f)?;
        return Ok(Value::new(shape, Data::f32(out)));
    }
    // `a` already has the output shape: update it in place (attention scores are ~300 MB).
    let mut out = a.into_f32s()?;
    let bv = b.f32_slice()?;
    let rb = Rows::new(&shape, &strides(&b.shape));
    out.par_chunks_mut(rb.len.max(1))
        .with_min_len(row_grain(rb.len))
        .enumerate()
        .for_each(|(r, row)| {
            let ob = rb.start(r);
            if rb.step == 1 {
                let n = row.len();
                for (x, &y) in row.iter_mut().zip(&bv[ob..ob + n]) {
                    *x = f(*x, y);
                }
            } else {
                let y = bv[ob];
                for x in row.iter_mut() {
                    *x = f(*x, y);
                }
            }
        });
    Ok(Value::new(shape, Data::f32(out)))
}

fn int_like(like: &Data, v: Vec<i64>) -> Data {
    match like {
        Data::I64(_) => Data::I64(v),
        _ => Data::I32(v.into_iter().map(|x| x as i32).collect()),
    }
}

fn unary(v: Value, f: impl Fn(f32) -> f32 + Sync, g: Option<fn(i64) -> i64>) -> io::Result<Value> {
    if let (true, Some(g)) = (v.data.is_int(), g) {
        let out = v.i64s()?.into_iter().map(g).collect();
        return Ok(Value::new(v.shape, int_like(&v.data, out)));
    }
    let shape = v.shape.clone();
    let mut x = v.into_f32s()?;
    x.par_chunks_mut(16384).for_each(|c| c.iter_mut().for_each(|x| *x = f(*x)));
    Ok(Value::new(shape, Data::f32(x)))
}

fn compare(a: &Value, b: &Value, f: impl Fn(f32, f32) -> bool + Sync, g: impl Fn(i64, i64) -> bool + Sync) -> io::Result<Value> {
    let (shape, out) = if a.data.is_int() && b.data.is_int() {
        zip_broadcast(&a.i64s()?, &a.shape, &b.i64s()?, &b.shape, g)?
    } else {
        zip_broadcast(&a.f32_slice()?, &a.shape, &b.f32_slice()?, &b.shape, f)?
    };
    Ok(Value::new(shape, Data::Bool(out)))
}

fn logical(a: &Value, b: &Value, f: impl Fn(bool, bool) -> bool + Sync) -> io::Result<Value> {
    let (shape, out) = zip_broadcast(&a.bools()?, &a.shape, &b.bools()?, &b.shape, f)?;
    Ok(Value::new(shape, Data::Bool(out)))
}

fn select(cond: &Value, t: &Value, e: &Value) -> io::Result<Value> {
    let c = cond.bools()?;
    let shape = broadcast_shapes(&broadcast_shapes(&cond.shape, &t.shape)?, &e.shape)?;
    fn go<T: Copy + Send + Sync + Default>(shape: &[usize], c: (&[bool], &[usize]), t: (&[T], &[usize]), e: (&[T], &[usize])) -> Vec<T> {
        let mut out = vec![T::default(); shape.iter().product()];
        let rc = Rows::new(shape, &strides(c.1));
        let rt = Rows::new(shape, &strides(t.1));
        let re = Rows::new(shape, &strides(e.1));
        out.par_chunks_mut(rc.len.max(1))
            .with_min_len(row_grain(rc.len))
            .enumerate()
            .for_each(|(r, row)| {
                let (oc, ot, oe) = (rc.start(r), rt.start(r), re.start(r));
                for (k, o) in row.iter_mut().enumerate() {
                    *o = if c.0[oc + k * rc.step] { t.0[ot + k * rt.step] } else { e.0[oe + k * re.step] };
                }
            });
        out
    }
    let c = (&c[..], &cond.shape[..]);
    let data = match (&t.data, &e.data) {
        (Data::F16(a), Data::F16(b)) => Data::f16(go(&shape, c, (a, &t.shape), (b, &e.shape))),
        (Data::Bool(a), Data::Bool(b)) => Data::Bool(go(&shape, c, (a, &t.shape), (b, &e.shape))),
        (a, b) if a.is_int() && b.is_int() => {
            int_like(a, go(&shape, c, (&t.i64s()?, &t.shape), (&e.i64s()?, &e.shape)))
        }
        _ => Data::f32(go(&shape, c, (&t.f32_slice()?, &t.shape), (&e.f32_slice()?, &e.shape))),
    };
    Ok(Value::new(shape, data))
}

fn cast(v: Value, ty: TensorType) -> io::Result<Value> {
    let shape = v.shape.clone();
    let data = match ty {
        TensorType::Float32 => Data::f32(v.into_f32s()?),
        TensorType::Float16 => match v.data {
            Data::F16(x) => Data::F16(x),
            _ => Data::f16(v.f32_slice()?.par_iter().map(|&x| f32_to_f16(x)).collect()),
        },
        TensorType::Bool => Data::Bool(v.bools()?),
        TensorType::Int32 if v.data.is_int() => Data::I32(v.i32s()?),
        TensorType::Int64 if v.data.is_int() => Data::I64(v.i64s()?),
        TensorType::Int32 => Data::I32(v.f32_slice()?.iter().map(|&x| x as i32).collect()),
        TensorType::Int64 => Data::I64(v.f32_slice()?.iter().map(|&x| x as i64).collect()),
        other => return Err(bad(format!("unsupported cast to {other:?}"))),
    };
    Ok(Value::new(shape, data))
}

fn softmax(v: Value, beta: f32) -> io::Result<Value> {
    let shape = v.shape.clone();
    let mut x = v.into_f32s()?;
    let cols = shape.last().copied().unwrap_or(1).max(1);
    x.par_chunks_mut(cols).with_min_len(row_grain(cols)).for_each(|row| {
        let m = row.iter().fold(f32::NEG_INFINITY, |m, &z| m.max(z * beta));
        let mut sum = 0.0;
        for z in row.iter_mut() {
            *z = (*z * beta - m).exp();
            sum += *z;
        }
        let inv = 1.0 / sum;
        for z in row.iter_mut() {
            *z *= inv;
        }
    });
    Ok(Value::new(shape, Data::f32(x)))
}

fn gelu(x: f32, approx: bool) -> f32 {
    if approx {
        0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
    } else {
        0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2))
    }
}

/// Abramowitz-Stegun approximation.
fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_74) * t + 0.254_829_6) * t;
    sign * (1.0 - poly * (-x * x).exp())
}

// ---------------------------------------------------------------------------------------
// Data movement
// ---------------------------------------------------------------------------------------

/// Apply a generic buffer transform to whichever element type `v` holds.
macro_rules! map_data {
    ($v:expr, |$x:ident| $body:expr) => {
        match &$v.data {
            Data::F16($x) => Data::f16($body),
            Data::I32($x) => Data::I32($body),
            Data::I64($x) => Data::I64($body),
            Data::Bool($x) => Data::Bool($body),
            _ => {
                let owned = $v.f32_slice()?;
                let $x: &[f32] = &owned;
                Data::f32($body)
            }
        }
    };
}

fn reshape(v: Value, new_shape: &[i32]) -> io::Result<Value> {
    let total = v.numel();
    let mut shape = as_usize_shape(new_shape);
    if let Some(i) = new_shape.iter().position(|&d| d < 0) {
        shape[i] = 1;
        let known: usize = shape.iter().product();
        shape[i] = total / known.max(1);
    }
    if shape.iter().product::<usize>() != total {
        return Err(bad(format!("reshape {:?} -> {new_shape:?} size mismatch", v.shape)));
    }
    Ok(Value::new(shape, v.data))
}

/// Copy `out_shape` elements out of `src`, walking it with explicit strides from `base`.
fn gather_strided<T: Copy + Send + Sync + Default>(src: &[T], out_shape: &[usize], src_strides: &[usize], base: usize) -> Vec<T> {
    let mut out = vec![T::default(); out_shape.iter().product()];
    let rows = Rows::new(out_shape, src_strides);
    out.par_chunks_mut(rows.len.max(1))
        .with_min_len(row_grain(rows.len))
        .enumerate()
        .for_each(|(r, row)| {
            let s = base + rows.start(r);
            if rows.step == 1 {
                row.copy_from_slice(&src[s..s + row.len()]);
            } else {
                for (k, o) in row.iter_mut().enumerate() {
                    *o = src[s + k * rows.step];
                }
            }
        });
    out
}

fn transpose(v: &Value, perm: &Value) -> io::Result<Value> {
    let rank = v.shape.len();
    let perm = perm
        .i32s()?
        .into_iter()
        .map(|p| norm_axis(p, rank))
        .collect::<io::Result<Vec<_>>>()?;
    if perm.len() != rank {
        return Err(bad("transpose perm rank mismatch"));
    }
    let st = strides(&v.shape);
    let out_shape: Vec<usize> = perm.iter().map(|&p| v.shape[p]).collect();
    let src_strides: Vec<usize> = perm.iter().map(|&p| st[p]).collect();
    let data = map_data!(v, |x| gather_strided(x, &out_shape, &src_strides, 0));
    Ok(Value::new(out_shape, data))
}

fn slice(v: &Value, begin: &Value, size: &Value) -> io::Result<Value> {
    let (begin, size) = (begin.i64s()?, size.i64s()?);
    let rank = v.shape.len();
    if begin.len() != rank || size.len() != rank {
        return Err(bad("slice begin/size rank mismatch"));
    }
    let mut out_shape = Vec::with_capacity(rank);
    for d in 0..rank {
        let n = if size[d] < 0 { v.shape[d] as i64 - begin[d] } else { size[d] };
        if begin[d] < 0 || n < 0 || begin[d] + n > v.shape[d] as i64 {
            return Err(bad(format!("slice {begin:?}+{size:?} exceeds {:?}", v.shape)));
        }
        out_shape.push(n as usize);
    }
    let st = strides(&v.shape);
    let base = begin.iter().zip(&st).map(|(&b, &s)| b as usize * s).sum();
    let data = map_data!(v, |x| gather_strided(x, &out_shape, &st, base));
    Ok(Value::new(out_shape, data))
}

fn concat(vals: Vec<Value>, axis: i32) -> io::Result<Value> {
    let first = vals.first().ok_or_else(|| bad("concat needs inputs"))?;
    let axis = norm_axis(axis, first.shape.len())?;
    let mut shape = first.shape.clone();
    shape[axis] = vals.iter().map(|v| v.shape[axis]).sum();
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    fn join<T: Copy>(parts: &[(&[T], usize)], outer: usize) -> Vec<T> {
        let mut out = Vec::with_capacity(parts.iter().map(|p| p.0.len()).sum());
        for o in 0..outer {
            for (x, run) in parts {
                out.extend_from_slice(&x[o * run..(o + 1) * run]);
            }
        }
        out
    }
    macro_rules! typed {
        ($pat:path) => {{
            let parts = vals
                .iter()
                .map(|v| match &v.data {
                    $pat(x) => Ok((&x[..], v.shape[axis] * inner)),
                    _ => Err(bad("concat inputs differ in type")),
                })
                .collect::<io::Result<Vec<_>>>()?;
            join(&parts, outer)
        }};
    }
    let data = match &first.data {
        Data::F32(_) => Data::f32(typed!(Data::F32)),
        Data::F16(_) => Data::f16(typed!(Data::F16)),
        Data::I32(_) => Data::I32(typed!(Data::I32)),
        Data::I64(_) => Data::I64(typed!(Data::I64)),
        Data::Bool(_) => Data::Bool(typed!(Data::Bool)),
        Data::Packed { .. } => return Err(bad("concat of packed constants")),
    };
    Ok(Value::new(shape, data))
}

fn pack(mut vals: Vec<Value>, axis: i32) -> io::Result<Value> {
    let rank = vals.first().ok_or_else(|| bad("pack needs values"))?.shape.len();
    let axis = norm_axis(axis, rank + 1)?;
    for v in &mut vals {
        v.shape.insert(axis, 1);
    }
    concat(vals, axis as i32)
}

fn dynamic_update_slice(operand: Value, update: &Value, start: &Value) -> io::Result<Value> {
    let start = start.i64s()?;
    let rank = operand.shape.len();
    if start.len() != rank || update.shape.len() != rank {
        return Err(bad("dynamic_update_slice rank mismatch"));
    }
    let st = strides(&operand.shape);
    let mut base = 0;
    for d in 0..rank {
        let room = operand.shape[d]
            .checked_sub(update.shape[d])
            .ok_or_else(|| bad("dynamic_update_slice update larger than operand"))?;
        base += start[d].clamp(0, room as i64) as usize * st[d];
    }
    fn write<T: Copy>(dst: &mut [T], src: &[T], rows: &Rows, base: usize) {
        for (r, run) in src.chunks(rows.len.max(1)).enumerate() {
            let o = base + rows.start(r);
            // A size-1 last dimension has step 0 and a single element.
            dst[o..o + run.len()].copy_from_slice(run);
        }
    }
    let rows = Rows::new(&update.shape, &st);
    let Value { shape, mut data } = operand;
    match (&mut data, &update.data) {
        (Data::F16(o), Data::F16(u)) => write(&mut Arc::make_mut(o)[..], u, &rows, base),
        (Data::F32(o), Data::F32(u)) => write(&mut Arc::make_mut(o)[..], u, &rows, base),
        (Data::I32(o), Data::I32(u)) => write(o, u, &rows, base),
        (Data::Bool(o), Data::Bool(u)) => write(o, u, &rows, base),
        _ => return Err(bad("dynamic_update_slice type mismatch")),
    }
    Ok(Value::new(shape, data))
}

fn embedding_lookup(ids: &Value, table: &Value) -> io::Result<Value> {
    let rows = table.shape.first().copied().unwrap_or(0);
    let cols: usize = table.shape.iter().skip(1).product();
    let ids_flat = ids.i64s()?;
    let mut out = vec![0.0f32; ids_flat.len() * cols];
    let dense = match &table.data {
        Data::Packed { .. } => None,
        _ => Some(table.f32_slice()?),
    };
    for (dst, &id) in out.chunks_mut(cols.max(1)).zip(&ids_flat) {
        if id < 0 || id as usize >= rows {
            return Err(bad(format!("embedding id {id} out of range 0..{rows}")));
        }
        let row = id as usize;
        match (&table.data, &dense) {
            (Data::Packed { raw, bits, quant }, _) => {
                dequant_range(raw, *bits, row * cols, scale_zp(quant.as_deref(), row), dst)?
            }
            (_, Some(t)) => dst.copy_from_slice(&t[row * cols..(row + 1) * cols]),
            _ => unreachable!(),
        }
    }
    let mut shape = ids.shape.clone();
    shape.extend_from_slice(&table.shape[1..]);
    Ok(Value::new(shape, Data::f32(out)))
}

fn gather(params: &Value, indices: &Value, axis: i32) -> io::Result<Value> {
    if norm_axis(axis, params.shape.len())? != 0 || params.data.is_int() {
        return Err(bad("gather only implements axis 0 of float tensors"));
    }
    embedding_lookup(indices, params)
}

fn one_hot(indices: &Value, depth: &Value, on: &Value, off: &Value, axis: i32) -> io::Result<Value> {
    if axis != -1 && axis as usize != indices.shape.len() {
        return Err(bad("one_hot only implements the last axis"));
    }
    let depth = depth.i32s()?[0].max(0) as usize;
    let (on, off) = (on.f32s()?[0], off.f32s()?[0]);
    let mut shape = indices.shape.clone();
    shape.push(depth);
    let mut out = vec![off; shape.iter().product()];
    for (row, id) in out.chunks_mut(depth.max(1)).zip(indices.i64s()?) {
        if id >= 0 && (id as usize) < depth {
            row[id as usize] = on;
        }
    }
    Ok(Value::new(shape, Data::f32(out)))
}

// ---------------------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Reduce {
    Sum,
    Max,
    All,
}

fn reduce(v: &Value, axes: &Value, keep: bool, kind: Reduce) -> io::Result<Value> {
    let rank = v.shape.len();
    let axes = axes
        .i32s()?
        .into_iter()
        .map(|a| norm_axis(a, rank))
        .collect::<io::Result<Vec<_>>>()?;
    let mut kept = v.shape.clone();
    for &a in &axes {
        kept[a] = 1;
    }
    fn go<T: Copy>(x: &[T], shape: &[usize], kept: &[usize], init: T, f: impl Fn(T, T) -> T) -> Vec<T> {
        let mut acc = vec![init; kept.iter().product()];
        let rows = Rows::new(shape, &strides(kept));
        for (r, run) in x.chunks(rows.len.max(1)).enumerate() {
            let o = rows.start(r);
            if rows.step == 0 {
                acc[o] = run.iter().fold(acc[o], |a, &b| f(a, b));
            } else {
                for (a, &b) in acc[o..o + run.len()].iter_mut().zip(run) {
                    *a = f(*a, b);
                }
            }
        }
        acc
    }
    let data = match kind {
        Reduce::All => Data::Bool(go(&v.bools()?, &v.shape, &kept, true, |a, b| a && b)),
        Reduce::Sum if v.data.is_int() => {
            int_like(&v.data, go(&v.i64s()?, &v.shape, &kept, 0, |a, b| a.wrapping_add(b)))
        }
        Reduce::Max if v.data.is_int() => {
            int_like(&v.data, go(&v.i64s()?, &v.shape, &kept, i32::MIN as i64, |a, b| a.max(b)))
        }
        Reduce::Sum => Data::f32(go(&v.f32_slice()?, &v.shape, &kept, 0.0, |a, b| a + b)),
        Reduce::Max => Data::f32(go(&v.f32_slice()?, &v.shape, &kept, f32::NEG_INFINITY, f32::max)),
    };
    let shape = if keep {
        kept
    } else {
        (0..rank).filter(|d| !axes.contains(d)).map(|d| v.shape[d]).collect()
    };
    Ok(Value::new(shape, data))
}

// ---------------------------------------------------------------------------------------
// Matrix products
// ---------------------------------------------------------------------------------------

/// Row-major `c = op(a) * op(b)` where `op(a)` is `m x k` and `op(b)` is `k x n`.
#[allow(clippy::too_many_arguments)]
fn matmul(m: usize, n: usize, k: usize, a: &[f32], trans_a: bool, b: &[f32], trans_b: bool, c: &mut [f32]) {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    #[cfg(target_os = "macos")]
    {
        #[link(name = "Accelerate", kind = "framework")]
        extern "C" {
            fn cblas_sgemm(
                order: i32, trans_a: i32, trans_b: i32, m: i32, n: i32, k: i32, alpha: f32,
                a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32,
            );
        }
        const ROW_MAJOR: i32 = 101;
        let flag = |t: bool| if t { 112 } else { 111 };
        let lda = if trans_a { m } else { k };
        let ldb = if trans_b { k } else { n };
        // SAFETY: slice lengths were checked above and match the leading dimensions.
        unsafe {
            cblas_sgemm(
                ROW_MAJOR, flag(trans_a), flag(trans_b), m as i32, n as i32, k as i32, 1.0,
                a.as_ptr(), lda as i32, b.as_ptr(), ldb as i32, 0.0, c.as_mut_ptr(), n as i32,
            );
        }
    }
    #[cfg(not(target_os = "macos"))]
    c[..m * n].par_chunks_mut(n).enumerate().for_each(|(i, row)| {
        for (j, o) in row.iter_mut().enumerate() {
            *o = (0..k)
                .map(|p| {
                    let x = if trans_a { a[p * m + i] } else { a[i * k + p] };
                    let y = if trans_b { b[j * k + p] } else { b[p * n + j] };
                    x * y
                })
                .sum();
        }
    });
}

fn fully_connected(input: &Value, weights: &Value, bias: Option<&Value>, keep_num_dims: bool) -> io::Result<Value> {
    let &[out_dim, in_dim] = &weights.shape[..] else {
        return Err(bad("fully_connected weights must be 2-D"));
    };
    let x = input.f32_slice()?;
    if in_dim == 0 || x.len() % in_dim != 0 {
        return Err(bad(format!("fully_connected {:?} x {:?}", input.shape, weights.shape)));
    }
    // Quantized weights are expanded for this op only and freed right after.
    let w = weights.f32_slice()?;
    let batch = x.len() / in_dim;
    let mut y = vec![0.0f32; batch * out_dim];
    matmul(batch, out_dim, in_dim, &x, false, &w, true, &mut y);
    if let Some(bias) = bias {
        let Data::F32(b) = &bias.data else {
            return Err(bad("fully_connected only supports f32 bias"));
        };
        if b.len() != out_dim {
            return Err(bad("fully_connected bias length mismatch"));
        }
        for row in y.chunks_mut(out_dim) {
            row.iter_mut().zip(b.iter()).for_each(|(y, b)| *y += b);
        }
    }
    let shape = if keep_num_dims && !input.shape.is_empty() {
        let mut s = input.shape.clone();
        *s.last_mut().unwrap() = out_dim;
        s
    } else {
        vec![batch, out_dim]
    };
    Ok(Value::new(shape, Data::f32(y)))
}

fn batch_matmul(a: &Value, b: &Value, adj_x: bool, adj_y: bool) -> io::Result<Value> {
    let (ra, rb) = (a.shape.len(), b.shape.len());
    if ra < 2 || rb < 2 {
        return Err(bad("batch_matmul needs rank >= 2"));
    }
    let (a_rows, a_cols) = (a.shape[ra - 2], a.shape[ra - 1]);
    let (b_rows, b_cols) = (b.shape[rb - 2], b.shape[rb - 1]);
    let (m, k) = if adj_x { (a_cols, a_rows) } else { (a_rows, a_cols) };
    let (kb, n) = if adj_y { (b_cols, b_rows) } else { (b_rows, b_cols) };
    let batch_a: usize = a.shape[..ra - 2].iter().product();
    let batch_b: usize = b.shape[..rb - 2].iter().product();
    if k != kb || (batch_a != batch_b && batch_a != 1 && batch_b != 1) {
        return Err(bad(format!("batch_matmul {:?} x {:?}", a.shape, b.shape)));
    }
    let mut shape = broadcast_shapes(&a.shape[..ra - 2], &b.shape[..rb - 2])?;
    let batch: usize = shape.iter().product();
    let (af, bf) = (a.f32_slice()?, b.f32_slice()?);
    let mut out = vec![0.0f32; batch * m * n];
    for (i, c) in out.chunks_mut((m * n).max(1)).enumerate() {
        let ao = if batch_a == 1 { 0 } else { i * m * k };
        let bo = if batch_b == 1 { 0 } else { i * k * n };
        matmul(m, n, k, &af[ao..ao + m * k], adj_x, &bf[bo..bo + k * n], adj_y, c);
    }
    shape.extend([m, n]);
    Ok(Value::new(shape, Data::f32(out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(shape: &[usize], v: &[f32]) -> Value {
        Value::new(shape.to_vec(), Data::f32(v.to_vec()))
    }
    fn i(shape: &[usize], v: &[i32]) -> Value {
        Value::new(shape.to_vec(), Data::I32(v.to_vec()))
    }
    fn quant(scale: &[f32]) -> Quantization {
        Quantization { scale: scale.to_vec(), zero_point: vec![0], quantized_dimension: 0 }
    }

    #[test]
    fn packed_embedding_rows_use_their_own_scale_and_zero_point() {
        // Row 0 (scale 0.5, zp 1) and row 1 (scale 2.0, zp -1), looked up in reverse order.
        // INT4 rows are [1, -2] and [3, -8]; INT2 rows are [0, 1] and [-2, -1].
        let table = |bits, raw: Vec<u8>, cols| {
            let quant = Quantization { scale: vec![0.5, 2.0], zero_point: vec![1, -1], quantized_dimension: 0 };
            Value::new(
                vec![2, cols],
                Data::Packed { raw: Blob::from(raw), bits, quant: Some(Arc::new(quant)) },
            )
        };
        let lookup = |t: &Value| embedding_lookup(&i(&[2], &[1, 0]), t).unwrap().f32s().unwrap();
        assert_eq!(lookup(&table(4, vec![0xE1, 0x83], 2)), vec![8.0, -14.0, 0.0, -1.5]);
        assert_eq!(lookup(&table(2, vec![0xE4], 2)), vec![-2.0, 0.0, -0.5, 0.0]);
    }

    #[test]
    fn packed_ints_are_lsb_first_and_signed() {
        assert_eq!(
            dequant(&[0b1110_0100], 2, Some(&quant(&[0.5])), &[1, 4]).unwrap(),
            vec![0.0, 0.5, -1.0, -0.5]
        );
        assert_eq!(dequant(&[0xF1], 4, Some(&quant(&[2.0])), &[1, 2]).unwrap(), vec![2.0, -2.0]);
        assert_eq!(
            dequant(&[1, 0xFF, 2, 0x80], 8, Some(&quant(&[1.0, 0.5])), &[2, 2]).unwrap(),
            vec![1.0, -1.0, 1.0, -64.0]
        );
        assert!(dequant(&[0], 8, None, &[2]).is_err());
    }

    #[test]
    fn quantized_outputs_round_and_saturate_in_real_units() {
        let t = Tensor {
            shape: vec![4],
            dtype: TensorType::Int8,
            buffer: 0,
            name: "q".into(),
            quant: Some(Arc::new(quant(&[0.5]))),
        };
        let out = snap_to_grid(f(&[4], &[0.6, -0.8, 1000.0, -1000.0]), &t).unwrap();
        assert_eq!(out.f32s().unwrap(), vec![0.5, -1.0, 63.5, -64.0]);
    }

    #[test]
    fn integer_arithmetic_stays_integer() {
        let div = |a, b| {
            arith(a, b, |x, y| x / y, |x: i64, y| x.checked_div(y).unwrap_or(0)).unwrap()
        };
        let out = div(i(&[4], &[5, -5, 2, 6]), i(&[], &[3]));
        assert!(matches!(&out.data, Data::I32(v) if v == &[1, -1, 0, 2]));
    }

    #[test]
    fn broadcasting_covers_scalar_row_and_column() {
        let add = |a, b| arith(a, b, |x, y| x + y, |x, y| x + y).unwrap();
        let m = f(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(add(m.clone(), f(&[], &[1.0])).f32s().unwrap(), vec![2.0, 3.0, 4.0, 5.0]);
        assert_eq!(add(m.clone(), f(&[2], &[10.0, 20.0])).f32s().unwrap(), vec![11.0, 22.0, 13.0, 24.0]);
        assert_eq!(add(f(&[2, 1], &[10.0, 20.0]), m.clone()).f32s().unwrap(), vec![11.0, 12.0, 23.0, 24.0]);
        // The in-place path must not modify a shared buffer.
        assert_eq!(m.f32s().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn slice_and_transpose_move_the_right_elements() {
        let v = f(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let s = slice(&v, &i(&[2], &[0, 1]), &i(&[2], &[-1, 2])).unwrap();
        assert_eq!((s.shape.clone(), s.f32s().unwrap()), (vec![2, 2], vec![2.0, 3.0, 5.0, 6.0]));
        let t = transpose(&v, &i(&[2], &[1, 0])).unwrap();
        assert_eq!((t.shape.clone(), t.f32s().unwrap()), (vec![3, 2], vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]));
        assert!(slice(&v, &i(&[2], &[0, 2]), &i(&[2], &[1, 2])).is_err());
    }

    #[test]
    fn dynamic_update_slice_writes_columns_and_clamps() {
        let base = i(&[2, 3], &[0; 6]);
        let up = i(&[2, 1], &[7, 8]);
        let out = dynamic_update_slice(base, &up, &i(&[2], &[0, 9])).unwrap();
        assert_eq!(out.i32s().unwrap(), vec![0, 0, 7, 0, 0, 8]);
    }

    #[test]
    fn reductions_over_first_and_last_axis() {
        let v = f(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let sum = |ax| reduce(&v, &i(&[1], &[ax]), false, Reduce::Sum).unwrap().f32s().unwrap();
        assert_eq!(sum(-1), vec![3.0, 7.0]);
        assert_eq!(sum(0), vec![4.0, 6.0]);
    }

    #[test]
    fn matrix_products_honour_adjoint_flags() {
        let a = f(&[1, 2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let out = batch_matmul(&a, &a, false, true).unwrap();
        assert_eq!((out.shape.clone(), out.f32s().unwrap()), (vec![1, 2, 2], vec![14.0, 32.0, 32.0, 77.0]));
        let out = batch_matmul(&a, &a, true, false).unwrap();
        assert_eq!(out.shape, vec![1, 3, 3]);
        assert_eq!(out.f32s().unwrap()[..3], [17.0, 22.0, 27.0]);
        let y = fully_connected(&a, &f(&[1, 3], &[1.0, 0.0, -1.0]), Some(&f(&[1], &[10.0])), true).unwrap();
        assert_eq!((y.shape.clone(), y.f32s().unwrap()), (vec![1, 2, 1], vec![8.0, 8.0]));
    }
}
