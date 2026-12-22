//! Minimal TFLite `TFL3` FlatBuffer reader: subgraphs, tensors, quantization, buffers,
//! signatures, and operator options needed by the Gemma 4 front-end graphs.

use std::io;
use std::sync::Arc;

use super::fb;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TensorType {
    Float32 = 0,
    Float16 = 1,
    Int32 = 2,
    UInt8 = 3,
    Int64 = 4,
    String = 5,
    Bool = 6,
    Int16 = 7,
    Int8 = 9,
    Int4 = 17,
    BFloat16 = 18,
    Int2 = 19,
    UInt4 = 20,
    UInt2 = 21,
    Unknown = 255,
}

impl TensorType {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Float32,
            1 => Self::Float16,
            2 => Self::Int32,
            3 => Self::UInt8,
            4 => Self::Int64,
            5 => Self::String,
            6 => Self::Bool,
            7 => Self::Int16,
            9 => Self::Int8,
            17 => Self::Int4,
            18 => Self::BFloat16,
            19 => Self::Int2,
            20 => Self::UInt4,
            21 => Self::UInt2,
            _ => Self::Unknown,
        }
    }

    pub fn element_size(self) -> usize {
        match self {
            Self::Float32 | Self::Int32 => 4,
            Self::Float16 | Self::Int16 | Self::BFloat16 => 2,
            Self::Int64 => 8,
            Self::UInt8 | Self::Int8 | Self::Bool => 1,
            Self::Int4 | Self::UInt4 => 0, // packed
            Self::Int2 | Self::UInt2 => 0,
            _ => 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Quantization {
    pub scale: Vec<f32>,
    pub zero_point: Vec<i64>,
    pub quantized_dimension: i32,
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<i32>,
    pub dtype: TensorType,
    pub buffer: u32,
    pub name: String,
    pub quant: Option<Arc<Quantization>>,
}

#[derive(Debug, Clone)]
pub struct OperatorCode {
    pub builtin: i32,
    pub custom: String,
}

#[derive(Debug, Clone)]
pub struct Operator {
    pub opcode_index: u32,
    pub inputs: Vec<i32>,
    pub outputs: Vec<i32>,
    pub builtin_options_type: u8,
    pub builtin_options: usize,
    pub builtin_options_2_type: u8,
    pub builtin_options_2: usize,
}

#[derive(Debug, Clone)]
pub struct SubGraph {
    pub name: String,
    pub tensors: Vec<Tensor>,
    pub inputs: Vec<i32>,
    pub outputs: Vec<i32>,
    pub operators: Vec<Operator>,
}

/// Byte range relative to the start of the model section.
#[derive(Debug, Clone)]
pub struct Buffer {
    pub offset: u64,
    pub size: u64,
}

#[derive(Debug, Clone)]
pub struct SignatureDef {
    pub key: String,
    pub subgraph_index: u32,
    pub inputs: Vec<(String, u32)>,
    pub outputs: Vec<(String, u32)>,
}

#[derive(Debug, Clone)]
pub struct TfLiteModel {
    pub operator_codes: Vec<OperatorCode>,
    pub subgraphs: Vec<SubGraph>,
    pub buffers: Vec<Buffer>,
    pub signatures: Vec<SignatureDef>,
}

impl TfLiteModel {
    pub fn parse(buf: &[u8]) -> io::Result<Self> {
        if buf.len() < 8 || &buf[4..8] != b"TFL3" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a TFLite TFL3 FlatBuffer",
            ));
        }
        let root = fb::root_table(buf).map_err(|e| {
            io::Error::new(e.kind(), format!("TFLite root: {e}"))
        })?;
        let oc_off = fb::field_off(buf, root, 1)?;
        let sg_off = fb::field_off(buf, root, 2)?;
        let bufs_off = fb::field_off(buf, root, 4)?;
        let sig_off = fb::field_off(buf, root, 7)?;

        let mut operator_codes = Vec::new();
        for i in 0..fb::vec_len(buf, oc_off)? {
            let t = fb::vec_table(buf, oc_off, i)?;
            let dep = fb::field_off(buf, t, 0)?;
            let custom_off = fb::field_off(buf, t, 1)?;
            let builtin_off = fb::field_off(buf, t, 3)?;
            let builtin = if builtin_off != 0 {
                fb::i32_le(buf, builtin_off)?
            } else if dep != 0 {
                fb::u8_at(buf, dep)? as i8 as i32
            } else {
                0
            };
            let custom = if custom_off != 0 {
                fb::read_string(buf, custom_off)?
            } else {
                String::new()
            };
            operator_codes.push(OperatorCode { builtin, custom });
        }

        let mut buffers = Vec::new();
        for i in 0..fb::vec_len(buf, bufs_off)? {
            let t = fb::vec_table(buf, bufs_off, i)?;
            let data_off = fb::field_off(buf, t, 0)?;
            let offset_off = fb::field_off(buf, t, 1)?;
            let size_off = fb::field_off(buf, t, 2)?;
            let mut inline = None;
            if data_off != 0 {
                let n = fb::vec_len(buf, data_off)?;
                if n > 0 {
                    let ptr = fb::indirect(buf, data_off)?;
                    if ptr + 4 + n > buf.len() {
                        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "buffer data"));
                    }
                    inline = Some((ptr as u64 + 4, n as u64));
                }
            }
            if let Some((offset, size)) = inline {
                buffers.push(Buffer { offset, size });
                continue;
            }
            buffers.push(Buffer {
                offset: if offset_off != 0 {
                    fb::u64_le(buf, offset_off)?
                } else {
                    0
                },
                size: if size_off != 0 {
                    fb::u64_le(buf, size_off)?
                } else {
                    0
                },
            });
        }

        let mut subgraphs = Vec::new();
        for s in 0..fb::vec_len(buf, sg_off)? {
            subgraphs.push(parse_subgraph(buf, fb::vec_table(buf, sg_off, s)?)?);
        }

        let mut signatures = Vec::new();
        for i in 0..fb::vec_len(buf, sig_off)? {
            let sd = fb::vec_table(buf, sig_off, i)?;
            let key = fb::read_string(buf, fb::field_off(buf, sd, 2)?)?;
            let sg_idx_off = fb::field_off(buf, sd, 4)?;
            let subgraph_index = if sg_idx_off != 0 {
                fb::u32_le(buf, sg_idx_off)?
            } else {
                0
            };
            signatures.push(SignatureDef {
                key,
                subgraph_index,
                inputs: parse_tensor_maps(buf, fb::field_off(buf, sd, 0)?)?,
                outputs: parse_tensor_maps(buf, fb::field_off(buf, sd, 1)?)?,
            });
        }

        Ok(Self {
            operator_codes,
            subgraphs,
            buffers,
            signatures,
        })
    }

    /// `(offset, len)` of a constant buffer inside the section; `None` for activations.
    pub fn buffer_range(&self, index: u32) -> io::Result<Option<(usize, usize)>> {
        let b = self.buffers.get(index as usize).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "buffer index out of range")
        })?;
        Ok((index != 0 && b.size != 0).then_some((b.offset as usize, b.size as usize)))
    }

    pub fn signature(&self, key: &str) -> Option<&SignatureDef> {
        self.signatures.iter().find(|s| s.key == key)
    }
}

fn parse_tensor_maps(buf: &[u8], off: usize) -> io::Result<Vec<(String, u32)>> {
    let mut out = Vec::new();
    for i in 0..fb::vec_len(buf, off)? {
        let tm = fb::vec_table(buf, off, i)?;
        let name = fb::read_string(buf, fb::field_off(buf, tm, 0)?)?;
        let ti_off = fb::field_off(buf, tm, 1)?;
        let ti = if ti_off != 0 {
            fb::u32_le(buf, ti_off)?
        } else {
            0
        };
        out.push((name, ti));
    }
    Ok(out)
}

fn parse_subgraph(buf: &[u8], sg: usize) -> io::Result<SubGraph> {
    let tensors_off = fb::field_off(buf, sg, 0)?;
    let mut tensors = Vec::new();
    for i in 0..fb::vec_len(buf, tensors_off)? {
        tensors.push(parse_tensor(buf, fb::vec_table(buf, tensors_off, i)?)?);
    }
    let inputs = fb::vec_i32(buf, fb::field_off(buf, sg, 1)?)?;
    let outputs = fb::vec_i32(buf, fb::field_off(buf, sg, 2)?)?;
    let ops_off = fb::field_off(buf, sg, 3)?;
    let mut operators = Vec::new();
    for i in 0..fb::vec_len(buf, ops_off)? {
        let op = fb::vec_table(buf, ops_off, i)?;
        let oc_off = fb::field_off(buf, op, 0)?;
        let bo_type_off = fb::field_off(buf, op, 3)?;
        let bo_off = fb::field_off(buf, op, 4)?;
        let bo2_type_off = fb::field_off(buf, op, 11)?;
        let bo2_off = fb::field_off(buf, op, 12)?;
        operators.push(Operator {
            opcode_index: if oc_off != 0 {
                fb::u32_le(buf, oc_off)?
            } else {
                0
            },
            inputs: fb::vec_i32(buf, fb::field_off(buf, op, 1)?)?,
            outputs: fb::vec_i32(buf, fb::field_off(buf, op, 2)?)?,
            builtin_options_type: if bo_type_off != 0 {
                fb::u8_at(buf, bo_type_off)?
            } else {
                0
            },
            builtin_options: if bo_off != 0 {
                fb::indirect(buf, bo_off)?
            } else {
                0
            },
            builtin_options_2_type: if bo2_type_off != 0 {
                fb::u8_at(buf, bo2_type_off)?
            } else {
                0
            },
            builtin_options_2: if bo2_off != 0 {
                fb::indirect(buf, bo2_off)?
            } else {
                0
            },
        });
    }
    let name = fb::read_string(buf, fb::field_off(buf, sg, 4)?)?;
    Ok(SubGraph {
        name,
        tensors,
        inputs,
        outputs,
        operators,
    })
}

fn parse_tensor(buf: &[u8], t: usize) -> io::Result<Tensor> {
    let shape = fb::vec_i32(buf, fb::field_off(buf, t, 0)?)?;
    let typ_off = fb::field_off(buf, t, 1)?;
    let dtype = TensorType::from_u8(if typ_off != 0 {
        fb::u8_at(buf, typ_off)?
    } else {
        0
    });
    let buf_off = fb::field_off(buf, t, 2)?;
    let buffer = if buf_off != 0 {
        fb::u32_le(buf, buf_off)?
    } else {
        0
    };
    let name = fb::read_string(buf, fb::field_off(buf, t, 3)?)?;
    let qoff = fb::field_off(buf, t, 4)?;
    let quant = if qoff != 0 {
        let qt = fb::indirect(buf, qoff)?;
        let scale = fb::vec_f32(buf, fb::field_off(buf, qt, 2)?)?;
        let zero_point = fb::vec_i64(buf, fb::field_off(buf, qt, 3)?)?;
        let qd_off = fb::field_off(buf, qt, 5)?;
        let quantized_dimension = if qd_off != 0 {
            fb::i32_le(buf, qd_off)?
        } else {
            0
        };
        if scale.is_empty() && zero_point.is_empty() {
            None
        } else {
            Some(Arc::new(Quantization {
                scale,
                zero_point,
                quantized_dimension,
            }))
        }
    } else {
        None
    };
    Ok(Tensor {
        shape,
        dtype,
        buffer,
        name,
        quant,
    })
}

pub fn option_i32(buf: &[u8], table: usize, field: usize) -> io::Result<i32> {
    if table == 0 {
        return Ok(0);
    }
    let off = fb::field_off(buf, table, field)?;
    if off == 0 {
        Ok(0)
    } else {
        fb::i32_le(buf, off)
    }
}

pub fn option_bool(buf: &[u8], table: usize, field: usize) -> io::Result<bool> {
    if table == 0 {
        return Ok(false);
    }
    let off = fb::field_off(buf, table, field)?;
    if off == 0 {
        Ok(false)
    } else {
        Ok(fb::u8_at(buf, off)? != 0)
    }
}

pub fn option_f32(buf: &[u8], table: usize, field: usize) -> io::Result<f32> {
    if table == 0 {
        return Ok(0.0);
    }
    let off = fb::field_off(buf, table, field)?;
    if off == 0 {
        Ok(0.0)
    } else {
        fb::f32_le(buf, off)
    }
}

pub fn option_i32_vec(buf: &[u8], table: usize, field: usize) -> io::Result<Vec<i32>> {
    if table == 0 {
        return Ok(Vec::new());
    }
    fb::vec_i32(buf, fb::field_off(buf, table, field)?)
}

pub fn option_string(buf: &[u8], table: usize, field: usize) -> io::Result<String> {
    if table == 0 {
        return Ok(String::new());
    }
    fb::read_string(buf, fb::field_off(buf, table, field)?)
}
