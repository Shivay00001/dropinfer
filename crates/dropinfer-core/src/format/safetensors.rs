use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::error::{DropInferError, Result};
use crate::format::{ModelFormat, ModelMetadata};

/// Maximum JSON header size allowed before allocation (64 MiB OOM guardrail).
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

fn dtype_byte_width(dtype: &str) -> u64 {
    match dtype {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => 1,
        _ => 2,
    }
}

/// Inspect a `.safetensors` file using bounded header parsing + sibling Hugging Face config discovery.
pub fn inspect_safetensors(path: &Path) -> Result<ModelMetadata> {
    let file = File::open(path)?;
    let file_bytes = file.metadata()?.len();
    if file_bytes < 8 {
        return Err(DropInferError::MalformedSafetensors(
            "file smaller than 8-byte header prefix".into(),
        ));
    }

    let mut reader = BufReader::new(file);
    let mut len_buf = [0u8; 8];
    reader.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);

    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(DropInferError::MalformedSafetensors(format!(
            "header length {header_len} violates safety bounds (1..={MAX_SAFETENSORS_HEADER_BYTES})"
        )));
    }
    if 8u64.saturating_add(header_len) > file_bytes {
        return Err(DropInferError::MalformedSafetensors(format!(
            "header length {header_len} exceeds file size {file_bytes}"
        )));
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    reader.read_exact(&mut header_bytes)?;
    let root: serde_json::Map<String, Value> = serde_json::from_slice(&header_bytes).map_err(|e| {
        DropInferError::MalformedSafetensors(format!("invalid safetensors JSON header: {e}"))
    })?;

    let mut parameter_count: u64 = 0;
    let mut weight_bytes: u64 = 0;
    let mut tensor_count: u64 = 0;
    let mut dtype_breakdown: BTreeMap<String, u64> = BTreeMap::new();

    for (key, val) in &root {
        if key == "__metadata__" {
            continue;
        }
        let entry: RawTensorEntry = serde_json::from_value(val.clone()).map_err(|e| {
            DropInferError::MalformedSafetensors(format!("invalid tensor entry '{key}': {e}"))
        })?;
        let elems: u64 = entry.shape.iter().copied().fold(1u64, |a, b| a.saturating_mul(b));
        let span = entry.data_offsets[1].saturating_sub(entry.data_offsets[0]);
        let byte_len = if span > 0 {
            span
        } else {
            elems.saturating_mul(dtype_byte_width(&entry.dtype))
        };
        parameter_count = parameter_count.saturating_add(elems);
        weight_bytes = weight_bytes.saturating_add(byte_len);
        tensor_count += 1;
        *dtype_breakdown.entry(entry.dtype).or_insert(0) += elems;
    }

    let quantization = dtype_breakdown
        .iter()
        .max_by_key(|(_, c)| *c)
        .map(|(k, _)| k.clone())
        .unwrap_or_else(|| "F16".to_string());
    let is_quantized = matches!(quantization.as_str(), "I8" | "U8" | "F8_E4M3" | "F8_E5M2");

    let mut name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("safetensors-model")
        .to_string();
    let mut architecture = "transformer".to_string();
    let mut n_layers: u32 = 32;
    let mut hidden_size: u32 = 4096;
    let mut n_heads: u32 = 32;
    let mut n_kv_heads: u32 = 32;
    let mut context_length: u32 = 4096;
    let mut vocab_size: u32 = 32000;
    let mut is_multimodal = false;
    let mut companion_files = Vec::new();

    if let Some(parent) = path.parent() {
        let cfg_path = parent.join("config.json");
        if cfg_path.is_file() {
            companion_files.push("config.json".to_string());
            if let Ok(cfg_bytes) = std::fs::read(&cfg_path) {
                if let Ok(cfg) = serde_json::from_slice::<Value>(&cfg_bytes) {
                    if let Some(arch) = cfg
                        .get("architectures")
                        .and_then(|a| a.as_array())
                        .and_then(|a| a.first())
                        .and_then(|v| v.as_str())
                    {
                        architecture = arch.to_string();
                    } else if let Some(mtype) = cfg.get("model_type").and_then(|v| v.as_str()) {
                        architecture = mtype.to_string();
                    }
                    if let Some(v) = cfg.get("_name_or_path").and_then(|v| v.as_str()) {
                        name = v.to_string();
                    }
                    if let Some(v) = cfg.get("num_hidden_layers").and_then(|v| v.as_u64()) {
                        n_layers = v as u32;
                    }
                    if let Some(v) = cfg.get("hidden_size").and_then(|v| v.as_u64()) {
                        hidden_size = v as u32;
                    }
                    if let Some(v) = cfg.get("num_attention_heads").and_then(|v| v.as_u64()) {
                        n_heads = v as u32;
                    }
                    n_kv_heads = cfg
                        .get("num_key_value_heads")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as u32)
                        .unwrap_or(n_heads);
                    if let Some(v) = cfg.get("max_position_embeddings").and_then(|v| v.as_u64()) {
                        context_length = v as u32;
                    }
                    if let Some(v) = cfg.get("vocab_size").and_then(|v| v.as_u64()) {
                        vocab_size = v as u32;
                    }
                    if cfg.get("vision_config").is_some() {
                        is_multimodal = true;
                    }
                }
            }
        }

        for sibling in [
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
            "model.safetensors.index.json",
        ] {
            if parent.join(sibling).is_file() {
                companion_files.push(sibling.to_string());
                if sibling == "preprocessor_config.json" {
                    is_multimodal = true;
                }
            }
        }
    }

    Ok(ModelMetadata {
        format: ModelFormat::Safetensors,
        name,
        architecture,
        quantization,
        is_quantized,
        is_multimodal,
        is_vision_projector: false,
        parameter_count,
        weight_bytes,
        file_bytes,
        tensor_count,
        n_layers,
        hidden_size,
        n_heads,
        n_kv_heads,
        context_length,
        vocab_size,
        alignment: 8,
        data_offset: 8 + header_len,
        dtype_breakdown,
        sample_vocab: Vec::new(),
        chat_template: None,
        bos_token_id: None,
        eos_token_id: None,
        merges_count: 0,
        companion_files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parses_safetensors_and_sibling_vlm_config() {
        let dir = std::env::temp_dir().join("dropinfer_st_test");
        let _ = std::fs::create_dir_all(&dir);
        let st_path = dir.join("model.safetensors");
        let cfg_path = dir.join("config.json");

        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "model.embed_tokens.weight": {
                "dtype": "BF16",
                "shape": [1024, 512],
                "data_offsets": [0, 1048576]
            }
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut f = File::create(&st_path).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header_bytes).unwrap();
        f.write_all(&vec![0u8; 64]).unwrap();

        let cfg = serde_json::json!({
            "architectures": ["Qwen2VLForConditionalGeneration"],
            "num_hidden_layers": 28,
            "hidden_size": 3584,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "max_position_embeddings": 32768,
            "vocab_size": 152064,
            "vision_config": {"depth": 32}
        });
        std::fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();

        let meta = inspect_safetensors(&st_path).unwrap();
        assert_eq!(meta.format, ModelFormat::Safetensors);
        assert_eq!(meta.architecture, "Qwen2VLForConditionalGeneration");
        assert_eq!(meta.quantization, "BF16");
        assert!(!meta.is_quantized);
        assert!(meta.is_multimodal);
        assert_eq!(meta.n_layers, 28);
        assert_eq!(meta.n_kv_heads, 4);
        assert_eq!(meta.context_length, 32768);
        assert_eq!(meta.parameter_count, 1024 * 512);
        assert_eq!(meta.weight_bytes, 1048576);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_header_oom_bomb() {
        let dir = std::env::temp_dir().join("dropinfer_st_bad");
        let _ = std::fs::create_dir_all(&dir);
        let st_path = dir.join("bomb.safetensors");
        let mut buf = Vec::new();
        buf.extend_from_slice(&u64::MAX.to_le_bytes());
        buf.extend_from_slice(b"{}");
        std::fs::write(&st_path, &buf).unwrap();

        assert!(matches!(
            inspect_safetensors(&st_path),
            Err(DropInferError::MalformedSafetensors(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
