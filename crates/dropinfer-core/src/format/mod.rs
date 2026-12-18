pub mod gguf;
pub mod safetensors;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{DropInferError, Result};

/// Supported weight file formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    Gguf,
    Safetensors,
}

/// Summary descriptor for an individual tensor inside a weight file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorSummary {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub byte_len: u64,
    pub offset: u64,
}

/// Unified model metadata extracted by zero-copy header inspection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadata {
    pub format: ModelFormat,
    pub name: String,
    pub architecture: String,
    pub quantization: String,
    pub is_quantized: bool,
    pub is_multimodal: bool,
    pub is_vision_projector: bool,
    pub parameter_count: u64,
    pub weight_bytes: u64,
    pub file_bytes: u64,
    pub tensor_count: u64,
    pub n_layers: u32,
    pub hidden_size: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub context_length: u32,
    pub vocab_size: u32,
    pub alignment: u32,
    pub data_offset: u64,
    pub dtype_breakdown: BTreeMap<String, u64>,
    pub sample_vocab: Vec<String>,
    #[serde(default)]
    pub chat_template: Option<String>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub merges_count: u32,
    pub companion_files: Vec<String>,
}

/// Inspect any supported model file (`.gguf` or `.safetensors`) using fast header parsing.
pub fn inspect_model_file(path: &Path) -> Result<ModelMetadata> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "gguf" => gguf::inspect_gguf(path),
        "safetensors" => safetensors::inspect_safetensors(path),
        other => Err(DropInferError::UnsupportedFormat(format!(
            "unsupported extension '.{other}' (expected .gguf or .safetensors)"
        ))),
    }
}
