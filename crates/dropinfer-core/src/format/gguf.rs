use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::{DropInferError, Result};
use crate::format::{ModelFormat, ModelMetadata};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_KV_ENTRIES: u64 = 1_000_000;
const MAX_TENSORS: u64 = 1_000_000;
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_LEN: u64 = 10_000_000;

/// GGUF metadata value type discriminants per specification v2/v3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            other => Err(DropInferError::MalformedGguf(format!(
                "unknown metadata value type {other}"
            ))),
        }
    }

    fn fixed_byte_size(self) -> Option<u64> {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => Some(1),
            Self::Uint16 | Self::Int16 => Some(2),
            Self::Uint32 | Self::Int32 | Self::Float32 => Some(4),
            Self::Uint64 | Self::Int64 | Self::Float64 => Some(8),
            Self::String | Self::Array => None,
        }
    }
}

/// Scalar subset retained during metadata scanning.
#[derive(Debug, Clone)]
enum ScalarMeta {
    Uint(u64),
    Int(i64),
    #[allow(dead_code)]
    Float(f64),
    Bool(bool),
    Str(String),
}

impl ScalarMeta {
    fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Uint(v) => u32::try_from(*v).ok(),
            Self::Int(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::Uint(v) => Some(*v != 0),
            _ => None,
        }
    }
}

/// GGML tensor quantization descriptor: `(label, block_elements, block_bytes)`.
pub fn ggml_type_spec(ty: u32) -> (&'static str, u64, u64) {
    match ty {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        _ => ("UNKNOWN", 1, 2),
    }
}

fn gguf_file_type_label(ft: u32) -> &'static str {
    match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => "MIXED",
    }
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i8<R: Read>(r: &mut R) -> Result<i8> {
    Ok(read_u8(r)? as i8)
}

fn read_i16<R: Read>(r: &mut R) -> Result<i16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(i16::from_le_bytes(b))
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)?;
    if len > MAX_STRING_LEN {
        return Err(DropInferError::MalformedGguf(format!(
            "string length {len} exceeds safety cap {MAX_STRING_LEN}"
        )));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|e| DropInferError::MalformedGguf(format!("invalid UTF-8 string: {e}")))
}

fn skip_value<R: Read + Seek>(r: &mut R, vtype: GgufValueType) -> Result<()> {
    if let Some(sz) = vtype.fixed_byte_size() {
        r.seek(SeekFrom::Current(sz as i64))?;
        return Ok(());
    }
    match vtype {
        GgufValueType::String => {
            let len = read_u64(r)?;
            if len > MAX_STRING_LEN {
                return Err(DropInferError::MalformedGguf(format!(
                    "string length {len} exceeds safety cap"
                )));
            }
            r.seek(SeekFrom::Current(len as i64))?;
        }
        GgufValueType::Array => {
            let elem_ty = GgufValueType::from_u32(read_u32(r)?)?;
            let count = read_u64(r)?;
            if count > MAX_ARRAY_LEN {
                return Err(DropInferError::MalformedGguf(format!(
                    "array length {count} exceeds safety cap"
                )));
            }
            if let Some(sz) = elem_ty.fixed_byte_size() {
                let total = count.checked_mul(sz).ok_or_else(|| {
                    DropInferError::MalformedGguf("array byte size overflow".into())
                })?;
                r.seek(SeekFrom::Current(total as i64))?;
            } else {
                for _ in 0..count {
                    skip_value(r, elem_ty)?;
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn read_scalar<R: Read>(r: &mut R, vtype: GgufValueType) -> Result<ScalarMeta> {
    Ok(match vtype {
        GgufValueType::Uint8 => ScalarMeta::Uint(read_u8(r)? as u64),
        GgufValueType::Int8 => ScalarMeta::Int(read_i8(r)? as i64),
        GgufValueType::Uint16 => ScalarMeta::Uint(read_u16(r)? as u64),
        GgufValueType::Int16 => ScalarMeta::Int(read_i16(r)? as i64),
        GgufValueType::Uint32 => ScalarMeta::Uint(read_u32(r)? as u64),
        GgufValueType::Int32 => ScalarMeta::Int(read_i32(r)? as i64),
        GgufValueType::Uint64 => ScalarMeta::Uint(read_u64(r)?),
        GgufValueType::Int64 => ScalarMeta::Int(read_i64(r)?),
        GgufValueType::Float32 => ScalarMeta::Float(read_f32(r)? as f64),
        GgufValueType::Float64 => ScalarMeta::Float(read_f64(r)?),
        GgufValueType::Bool => ScalarMeta::Bool(read_u8(r)? != 0),
        GgufValueType::String => ScalarMeta::Str(read_string(r)?),
        GgufValueType::Array => {
            return Err(DropInferError::MalformedGguf(
                "unexpected array in scalar reader".into(),
            ))
        }
    })
}

/// Inspect a `.gguf` file using bounded header/metadata reading without loading tensor blobs.
pub fn inspect_gguf(path: &Path) -> Result<ModelMetadata> {
    let file = File::open(path)?;
    let file_bytes = file.metadata()?.len();
    let mut reader = BufReader::new(file);

    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).map_err(|e| {
        DropInferError::MalformedGguf(format!("failed to read 4-byte magic: {e}"))
    })?;
    if &magic != GGUF_MAGIC {
        return Err(DropInferError::MalformedGguf(format!(
            "invalid magic bytes {:02x?}, expected 'GGUF'",
            magic
        )));
    }

    let version = read_u32(&mut reader)?;
    if !(2..=3).contains(&version) {
        return Err(DropInferError::MalformedGguf(format!(
            "unsupported GGUF version {version} (expected 2 or 3)"
        )));
    }

    let n_tensors = read_u64(&mut reader)?;
    let n_kv = read_u64(&mut reader)?;
    if n_tensors > MAX_TENSORS || n_kv > MAX_KV_ENTRIES {
        return Err(DropInferError::MalformedGguf(format!(
            "header counts exceed bounds (n_tensors={n_tensors}, n_kv={n_kv})"
        )));
    }

    let mut scalars: HashMap<String, ScalarMeta> = HashMap::new();
    let mut vocab_size_from_array: u32 = 0;
    let mut sample_vocab: Vec<String> = Vec::new();
    let mut merges_count: u32 = 0;

    for _ in 0..n_kv {
        let key = read_string(&mut reader)?;
        let vtype = GgufValueType::from_u32(read_u32(&mut reader)?)?;
        if vtype == GgufValueType::Array {
            let elem_ty = GgufValueType::from_u32(read_u32(&mut reader)?)?;
            let count = read_u64(&mut reader)?;
            if count > MAX_ARRAY_LEN {
                return Err(DropInferError::MalformedGguf(format!(
                    "array length {count} for '{key}' exceeds safety cap"
                )));
            }
            if key == "tokenizer.ggml.tokens" && elem_ty == GgufValueType::String {
                vocab_size_from_array = u32::try_from(count).unwrap_or(u32::MAX);
                for idx in 0..count {
                    if idx < 2048 {
                        sample_vocab.push(read_string(&mut reader)?);
                    } else {
                        let slen = read_u64(&mut reader)?;
                        if slen > MAX_STRING_LEN {
                            return Err(DropInferError::MalformedGguf(
                                "vocab token string exceeds safety cap".into(),
                            ));
                        }
                        reader.seek(SeekFrom::Current(slen as i64))?;
                    }
                }
            } else if key == "tokenizer.ggml.merges" && elem_ty == GgufValueType::String {
                merges_count = u32::try_from(count).unwrap_or(u32::MAX);
                for _ in 0..count {
                    skip_value(&mut reader, elem_ty)?;
                }
            } else if let Some(sz) = elem_ty.fixed_byte_size() {
                let total = count.checked_mul(sz).ok_or_else(|| {
                    DropInferError::MalformedGguf("array byte size overflow".into())
                })?;
                reader.seek(SeekFrom::Current(total as i64))?;
            } else {
                for _ in 0..count {
                    skip_value(&mut reader, elem_ty)?;
                }
            }
        } else {
            let val = read_scalar(&mut reader, vtype)?;
            scalars.insert(key, val);
        }
    }

    let mut parameter_count: u64 = 0;
    let mut weight_bytes: u64 = 0;
    let mut dtype_breakdown: BTreeMap<String, u64> = BTreeMap::new();

    for _ in 0..n_tensors {
        let _tname = read_string(&mut reader)?;
        let n_dims = read_u32(&mut reader)?;
        if n_dims > 8 {
            return Err(DropInferError::MalformedGguf(format!(
                "unreasonable tensor rank {n_dims}"
            )));
        }
        let mut elems: u64 = 1;
        for _ in 0..n_dims {
            let dim = read_u64(&mut reader)?;
            elems = elems.saturating_mul(dim);
        }
        let ggml_ty = read_u32(&mut reader)?;
        let _offset = read_u64(&mut reader)?;

        let (ty_label, blk_elems, blk_bytes) = ggml_type_spec(ggml_ty);
        let blocks = elems.div_ceil(blk_elems);
        let t_bytes = blocks.saturating_mul(blk_bytes);
        parameter_count = parameter_count.saturating_add(elems);
        weight_bytes = weight_bytes.saturating_add(t_bytes);
        *dtype_breakdown.entry(ty_label.to_string()).or_insert(0) += elems;
    }

    let pos_after_tensors = reader.stream_position()?;
    let alignment = scalars
        .get("general.alignment")
        .and_then(|v| v.as_u32())
        .filter(|a| *a > 0 && a.is_power_of_two())
        .unwrap_or(32);
    let align64 = alignment as u64;
    let data_offset = pos_after_tensors.div_ceil(align64) * align64;

    let arch = scalars
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama")
        .to_string();

    let name = scalars
        .get("general.name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("gguf-model")
                .to_string()
        });

    let n_layers = scalars
        .get(&format!("{arch}.block_count"))
        .and_then(|v| v.as_u32())
        .unwrap_or(32);
    let hidden_size = scalars
        .get(&format!("{arch}.embedding_length"))
        .and_then(|v| v.as_u32())
        .unwrap_or(4096);
    let n_heads = scalars
        .get(&format!("{arch}.head_count"))
        .and_then(|v| v.as_u32())
        .unwrap_or(32);
    let n_kv_heads = scalars
        .get(&format!("{arch}.head_count_kv"))
        .and_then(|v| v.as_u32())
        .unwrap_or(n_heads);
    let context_length = scalars
        .get(&format!("{arch}.context_length"))
        .and_then(|v| v.as_u32())
        .unwrap_or(4096);
    let vocab_size = scalars
        .get(&format!("{arch}.vocab_size"))
        .and_then(|v| v.as_u32())
        .unwrap_or(vocab_size_from_array);

    let file_type = scalars
        .get("general.file_type")
        .and_then(|v| v.as_u32());
    let quantization = if let Some(ft) = file_type {
        gguf_file_type_label(ft).to_string()
    } else {
        dtype_breakdown
            .iter()
            .max_by_key(|(_, c)| *c)
            .map(|(k, _)| k.clone())
            .unwrap_or_else(|| "UNKNOWN".to_string())
    };
    let is_quantized = !matches!(quantization.as_str(), "F32" | "F16" | "BF16");

    let general_type = scalars
        .get("general.type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let has_vision_flag = scalars
        .get("clip.has_vision_encoder")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let is_vision_projector =
        general_type == "mmproj" || arch == "clip" || name.to_ascii_lowercase().contains("mmproj");

    let mut companion_files = Vec::new();
    let mut has_sibling_mmproj = false;
    if let Some(parent) = path.parent() {
        if let Ok(entries) = std::fs::read_dir(parent) {
            for entry in entries.flatten() {
                let fname = entry.file_name().to_string_lossy().to_string();
                let lower = fname.to_ascii_lowercase();
                if lower.contains("mmproj") && lower.ends_with(".gguf") && entry.path() != path {
                    has_sibling_mmproj = true;
                    companion_files.push(fname);
                }
            }
        }
    }

    let is_multimodal = has_vision_flag || is_vision_projector || has_sibling_mmproj;

    let bos_token_id = scalars
        .get("tokenizer.ggml.bos_token_id")
        .and_then(|v| v.as_u32());
    let eos_token_id = scalars
        .get("tokenizer.ggml.eos_token_id")
        .and_then(|v| v.as_u32());
    let chat_template = scalars
        .get("tokenizer.chat_template")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    Ok(ModelMetadata {
        format: ModelFormat::Gguf,
        name,
        architecture: arch,
        quantization,
        is_quantized,
        is_multimodal,
        is_vision_projector,
        parameter_count,
        weight_bytes,
        file_bytes,
        tensor_count: n_tensors,
        n_layers,
        hidden_size,
        n_heads,
        n_kv_heads,
        context_length,
        vocab_size,
        alignment,
        data_offset,
        dtype_breakdown,
        sample_vocab,
        chat_template,
        bos_token_id,
        eos_token_id,
        merges_count,
        companion_files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    pub fn write_test_gguf(path: &Path) {
        let mut buf: Vec<u8> = Vec::new();
        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&2u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&8u64.to_le_bytes()); // n_kv

        // KV 1: general.architecture
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "llama");

        // KV 2: general.name
        write_str(&mut buf, "general.name");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "TinyTest-Llama-1M");

        // KV 3: general.file_type = 7 (Q8_0)
        write_str(&mut buf, "general.file_type");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());

        // KV 4: llama.block_count = 4
        write_str(&mut buf, "llama.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());

        // KV 5: llama.embedding_length = 256
        write_str(&mut buf, "llama.embedding_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&256u32.to_le_bytes());

        // KV 6: llama.head_count = 8
        write_str(&mut buf, "llama.head_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());

        // KV 7: llama.head_count_kv = 4 (GQA)
        write_str(&mut buf, "llama.head_count_kv");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());

        // KV 8: tokenizer.ggml.tokens array of 4 strings
        write_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        buf.extend_from_slice(&4u64.to_le_bytes());
        for tok in ["<bos>", "hello", "world", "<eos>"] {
            write_str(&mut buf, tok);
        }

        // Tensor 1: tok_embd.weight [64, 32] Q8_0 (64 blocks * 34 bytes = 2176 bytes)
        write_str(&mut buf, "tok_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // Q8_0
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 2: output.weight [64, 32] F32 (2048 * 4 = 8192 bytes)
        write_str(&mut buf, "output.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&2176u64.to_le_bytes());

        // Pad to 32-byte alignment
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.resize(buf.len() + 2176 + 8192, 0x01);

        let mut f = File::create(path).unwrap();
        f.write_all(&buf).unwrap();
    }

    #[test]
    fn parses_valid_gguf_header_and_gqa_metadata() {
        let dir = std::env::temp_dir().join("dropinfer_gguf_test");
        let _ = std::fs::create_dir_all(&dir);
        let file_path = dir.join("tiny.gguf");
        write_test_gguf(&file_path);

        let meta = inspect_gguf(&file_path).expect("should inspect gguf");
        assert_eq!(meta.format, ModelFormat::Gguf);
        assert_eq!(meta.name, "TinyTest-Llama-1M");
        assert_eq!(meta.architecture, "llama");
        assert_eq!(meta.quantization, "Q8_0");
        assert_eq!(meta.n_layers, 4);
        assert_eq!(meta.hidden_size, 256);
        assert_eq!(meta.n_heads, 8);
        assert_eq!(meta.n_kv_heads, 4);
        assert_eq!(meta.vocab_size, 4);
        assert_eq!(meta.parameter_count, 4096);
        assert_eq!(meta.weight_bytes, 2176 + 8192);
        assert_eq!(meta.sample_vocab, vec!["<bos>", "hello", "world", "<eos>"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_malformed_magic_and_oom_kv_counts() {
        let dir = std::env::temp_dir().join("dropinfer_gguf_bad");
        let _ = std::fs::create_dir_all(&dir);

        let bad_magic = dir.join("bad_magic.gguf");
        std::fs::write(&bad_magic, b"NOPE\x03\x00\x00\x00").unwrap();
        assert!(matches!(
            inspect_gguf(&bad_magic),
            Err(DropInferError::MalformedGguf(_))
        ));

        let oom_bomb = dir.join("oom.gguf");
        let mut bomb = Vec::new();
        bomb.extend_from_slice(b"GGUF");
        bomb.extend_from_slice(&3u32.to_le_bytes());
        bomb.extend_from_slice(&u64::MAX.to_le_bytes());
        bomb.extend_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&oom_bomb, &bomb).unwrap();
        assert!(matches!(
            inspect_gguf(&oom_bomb),
            Err(DropInferError::MalformedGguf(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
