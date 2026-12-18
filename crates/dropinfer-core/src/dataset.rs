use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::error::{DropInferError, Result};
use crate::tokenizer::TokenizerEngine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSchema {
    OpenAiMessages,
    Alpaca,
    ShareGpt,
    RawText,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingSample {
    pub prompt: String,
    pub completion: String,
    pub full_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetSummary {
    pub id: String,
    pub filename: String,
    pub path: PathBuf,
    pub file_bytes: u64,
    pub schema: DatasetSchema,
    pub total_rows: usize,
    pub valid_rows: usize,
    pub malformed_rows: usize,
    pub min_tokens: usize,
    pub p50_tokens: usize,
    pub p95_tokens: usize,
    pub max_tokens: usize,
    pub total_tokens: usize,
    pub preview: Vec<TrainingSample>,
}

/// Parse a `.jsonl`, `.json`, `.csv`, or `.txt` dataset file, auto-detecting schema and profiling token lengths.
pub fn inspect_and_load_dataset(
    id: String,
    path: &Path,
    tokenizer: &TokenizerEngine,
) -> Result<(DatasetSummary, Vec<TrainingSample>)> {
    let file = File::open(path)?;
    let file_bytes = file.metadata()?.len();
    let filename = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("dataset")
        .to_string();

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let mut samples: Vec<TrainingSample> = Vec::new();
    let mut malformed_rows = 0usize;
    let mut schema_votes = [0usize; 4]; // [OpenAi, Alpaca, ShareGpt, RawText]

    match ext.as_str() {
        "jsonl" | "ndjson" => {
            let reader = BufReader::new(file);
            for line in reader.lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<Value>(trimmed) {
                    Ok(val) => {
                        if let Some((sample, schema)) = parse_json_record(&val, tokenizer) {
                            record_vote(&mut schema_votes, schema);
                            samples.push(sample);
                        } else {
                            malformed_rows += 1;
                        }
                    }
                    Err(_) => malformed_rows += 1,
                }
            }
        }
        "json" => {
            let raw = std::fs::read(path)?;
            let val: Value = serde_json::from_slice(&raw)?;
            let rows = val
                .as_array()
                .ok_or_else(|| DropInferError::UnsupportedFormat("JSON dataset must be an array of objects".into()))?;
            for item in rows {
                if let Some((sample, schema)) = parse_json_record(item, tokenizer) {
                    record_vote(&mut schema_votes, schema);
                    samples.push(sample);
                } else {
                    malformed_rows += 1;
                }
            }
        }
        "csv" => {
            let reader = BufReader::new(file);
            let mut lines = reader.lines();
            let header_line = lines
                .next()
                .ok_or_else(|| DropInferError::UnsupportedFormat("empty CSV dataset".into()))??;
            let headers = parse_csv_row(&header_line);
            for line in lines {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let cols = parse_csv_row(&line);
                let mut map = serde_json::Map::new();
                for (i, h) in headers.iter().enumerate() {
                    let v = cols.get(i).cloned().unwrap_or_default();
                    map.insert(h.clone(), Value::String(v));
                }
                if let Some((sample, schema)) = parse_json_record(&Value::Object(map), tokenizer) {
                    record_vote(&mut schema_votes, schema);
                    samples.push(sample);
                } else {
                    malformed_rows += 1;
                }
            }
        }
        "txt" => {
            let reader = BufReader::new(file);
            for line in reader.lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                record_vote(&mut schema_votes, DatasetSchema::RawText);
                samples.push(TrainingSample {
                    prompt: String::new(),
                    completion: trimmed.to_string(),
                    full_text: trimmed.to_string(),
                });
            }
        }
        other => {
            return Err(DropInferError::UnsupportedFormat(format!(
                "unsupported dataset extension '.{other}' (expected .jsonl, .json, .csv, or .txt)"
            )));
        }
    }

    if samples.is_empty() {
        return Err(DropInferError::UnsupportedFormat(
            "dataset contains zero valid training samples".into(),
        ));
    }

    let dominant_schema = match schema_votes
        .iter()
        .enumerate()
        .max_by_key(|(_, count)| *count)
        .map(|(idx, _)| idx)
        .unwrap_or(3)
    {
        0 => DatasetSchema::OpenAiMessages,
        1 => DatasetSchema::Alpaca,
        2 => DatasetSchema::ShareGpt,
        _ => DatasetSchema::RawText,
    };

    let mut lengths: Vec<usize> = samples
        .iter()
        .map(|s| tokenizer.encode(&s.full_text).len().max(1))
        .collect();
    lengths.sort_unstable();

    let total_tokens: usize = lengths.iter().sum();
    let min_tokens = lengths[0];
    let max_tokens = *lengths.last().unwrap_or(&0);
    let p50_tokens = lengths[lengths.len() / 2];
    let p95_idx = ((lengths.len() as f64) * 0.95).floor() as usize;
    let p95_tokens = lengths[p95_idx.min(lengths.len() - 1)];

    let summary = DatasetSummary {
        id,
        filename,
        path: path.to_path_buf(),
        file_bytes,
        schema: dominant_schema,
        total_rows: samples.len() + malformed_rows,
        valid_rows: samples.len(),
        malformed_rows,
        min_tokens,
        p50_tokens,
        p95_tokens,
        max_tokens,
        total_tokens,
        preview: samples.iter().take(3).cloned().collect(),
    };

    Ok((summary, samples))
}

fn record_vote(votes: &mut [usize; 4], schema: DatasetSchema) {
    match schema {
        DatasetSchema::OpenAiMessages => votes[0] += 1,
        DatasetSchema::Alpaca => votes[1] += 1,
        DatasetSchema::ShareGpt => votes[2] += 1,
        DatasetSchema::RawText => votes[3] += 1,
    }
}

fn parse_json_record(val: &Value, tokenizer: &TokenizerEngine) -> Option<(TrainingSample, DatasetSchema)> {
    let obj = val.as_object()?;

    // 1. OpenAI chat messages: {"messages": [{"role": ..., "content": ...}]}
    if let Some(msgs) = obj.get("messages").and_then(|v| v.as_array()) {
        let mut pairs: Vec<(String, String)> = Vec::new();
        let mut last_assistant = String::new();
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
            if role == "assistant" {
                last_assistant = content.to_string();
            }
            pairs.push((role.to_string(), content.to_string()));
        }
        if !pairs.is_empty() {
            let full_text = tokenizer.render_chat(&pairs);
            let prompt = pairs
                .iter()
                .filter(|(r, _)| r != "assistant")
                .map(|(_, c)| c.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            return Some((
                TrainingSample {
                    prompt,
                    completion: last_assistant,
                    full_text,
                },
                DatasetSchema::OpenAiMessages,
            ));
        }
    }

    // 2. ShareGPT: {"conversations": [{"from": "human", "value": ...}]}
    if let Some(convs) = obj.get("conversations").and_then(|v| v.as_array()) {
        let mut pairs = Vec::new();
        let mut last_gpt = String::new();
        for c in convs {
            let from = c.get("from").and_then(|v| v.as_str()).unwrap_or("human");
            let val = c.get("value").and_then(|v| v.as_str()).unwrap_or("");
            let role = match from {
                "gpt" | "assistant" => {
                    last_gpt = val.to_string();
                    "assistant"
                }
                "system" => "system",
                _ => "user",
            };
            pairs.push((role.to_string(), val.to_string()));
        }
        if !pairs.is_empty() {
            let full_text = tokenizer.render_chat(&pairs);
            return Some((
                TrainingSample {
                    prompt: pairs.first().map(|p| p.1.clone()).unwrap_or_default(),
                    completion: last_gpt,
                    full_text,
                },
                DatasetSchema::ShareGpt,
            ));
        }
    }

    // 3. Alpaca: {"instruction": "...", "input": "...", "output": "..."}
    if let Some(instr) = obj.get("instruction").and_then(|v| v.as_str()) {
        let input = obj.get("input").and_then(|v| v.as_str()).unwrap_or("");
        let output = obj.get("output").and_then(|v| v.as_str()).unwrap_or("");
        let prompt = if input.trim().is_empty() {
            instr.to_string()
        } else {
            format!("{instr}\n\n{input}")
        };
        let full_text = tokenizer.render_chat(&[
            ("user".to_string(), prompt.clone()),
            ("assistant".to_string(), output.to_string()),
        ]);
        return Some((
            TrainingSample {
                prompt,
                completion: output.to_string(),
                full_text,
            },
            DatasetSchema::Alpaca,
        ));
    }

    // 4. Raw text: {"text": "..."} or {"prompt": "...", "completion": "..."}
    if let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
        if !text.trim().is_empty() {
            return Some((
                TrainingSample {
                    prompt: String::new(),
                    completion: text.to_string(),
                    full_text: text.to_string(),
                },
                DatasetSchema::RawText,
            ));
        }
    }
    if let (Some(p), Some(c)) = (
        obj.get("prompt").and_then(|v| v.as_str()),
        obj.get("completion").and_then(|v| v.as_str()),
    ) {
        return Some((
            TrainingSample {
                prompt: p.to_string(),
                completion: c.to_string(),
                full_text: format!("{p}\n{c}"),
            },
            DatasetSchema::RawText,
        ));
    }

    None
}

fn parse_csv_row(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ',' if !in_quotes => {
                fields.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{ModelFormat, ModelMetadata};
    use std::collections::BTreeMap;

    fn test_tokenizer() -> TokenizerEngine {
        let meta = ModelMetadata {
            format: ModelFormat::Gguf,
            name: "t".into(),
            architecture: "llama".into(),
            quantization: "Q8_0".into(),
            is_quantized: true,
            is_multimodal: false,
            is_vision_projector: false,
            parameter_count: 100,
            weight_bytes: 100,
            file_bytes: 100,
            tensor_count: 1,
            n_layers: 2,
            hidden_size: 64,
            n_heads: 4,
            n_kv_heads: 4,
            context_length: 2048,
            vocab_size: 256,
            alignment: 32,
            data_offset: 64,
            dtype_breakdown: BTreeMap::new(),
            sample_vocab: Vec::new(),
            chat_template: None,
            bos_token_id: None,
            eos_token_id: None,
            merges_count: 0,
            companion_files: Vec::new(),
        };
        TokenizerEngine::byte_fallback(&meta)
    }

    #[test]
    fn auto_detects_alpaca_jsonl_and_computes_token_percentiles() {
        let dir = std::env::temp_dir().join("dropinfer_ds_alpaca");
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("train.jsonl");
        std::fs::write(
            &p,
            r#"{"instruction":"Translate to Rust","input":"hello","output":"fn main() {}"}
{"instruction":"Explain LoRA","input":"","output":"Low-rank adaptation freezes base weights."}
not_valid_json
"#,
        )
        .unwrap();

        let tok = test_tokenizer();
        let (summary, samples) = inspect_and_load_dataset("ds1".into(), &p, &tok).unwrap();
        assert_eq!(summary.schema, DatasetSchema::Alpaca);
        assert_eq!(summary.valid_rows, 2);
        assert_eq!(summary.malformed_rows, 1);
        assert!(summary.p95_tokens >= summary.p50_tokens);
        assert_eq!(samples.len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_detects_csv_openai_style() {
        let dir = std::env::temp_dir().join("dropinfer_ds_csv");
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("sft.csv");
        std::fs::write(
            &p,
            "instruction,input,output\n\"Write a poem\",\"about rust\",\"Safe and fast.\"\n",
        )
        .unwrap();

        let tok = test_tokenizer();
        let (summary, _) = inspect_and_load_dataset("ds2".into(), &p, &tok).unwrap();
        assert_eq!(summary.schema, DatasetSchema::Alpaca);
        assert_eq!(summary.valid_rows, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
