use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use tracing::{info, warn};

use dropinfer_core::{inspect_and_load_dataset, model_id_from_path, ModelFormat, ModelMetadata, TokenizerEngine};
use std::collections::BTreeMap;

use crate::pipeline::{ingest_model_file, AppState, StoredDataset};

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileFingerprint {
    len: u64,
    modified: Option<SystemTime>,
    stable_ticks: u8,
}

fn is_supported_model_file(path: &Path) -> bool {
    let fname = match path.file_name().and_then(|s| s.to_str()) {
        Some(f) => f,
        None => return false,
    };
    if fname.starts_with('.') || fname.ends_with(".part") || fname.ends_with(".tmp") {
        return false;
    }
    matches!(
        path.extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("gguf" | "safetensors")
    )
}

/// Continuously watch `state.models_dir` for newly dropped `.gguf` / `.safetensors` files.
///
/// Enforces 2x consecutive identical `(size, mtime)` polls before ingesting so incomplete
/// downloads or file copies are never inspected prematurely.
pub async fn run_models_watcher(state: Arc<AppState>) {
    let mut seen: HashMap<PathBuf, FileFingerprint> = HashMap::new();
    let mut ticker = tokio::time::interval(Duration::from_millis(1000));

    loop {
        ticker.tick().await;
        if state.shutting_down.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }

        let Ok(mut dir) = tokio::fs::read_dir(&state.models_dir).await else {
            continue;
        };

        let mut present_paths = Vec::new();
        while let Ok(Some(entry)) = dir.next_entry().await {
            let path = entry.path();
            if !path.is_file() || !is_supported_model_file(&path) {
                continue;
            }
            present_paths.push(path.clone());

            let Ok(meta) = entry.metadata().await else {
                continue;
            };
            let len = meta.len();
            if len == 0 {
                continue;
            }
            let modified = meta.modified().ok();

            let already_registered = state.registry.find_by_path(&path).await.is_some();
            if already_registered {
                seen.insert(
                    path,
                    FileFingerprint {
                        len,
                        modified,
                        stable_ticks: 2,
                    },
                );
                continue;
            }

            let entry_fp = seen.entry(path.clone()).or_insert(FileFingerprint {
                len,
                modified,
                stable_ticks: 0,
            });

            if entry_fp.len == len && entry_fp.modified == modified {
                entry_fp.stable_ticks = entry_fp.stable_ticks.saturating_add(1);
            } else {
                entry_fp.len = len;
                entry_fp.modified = modified;
                entry_fp.stable_ticks = 0;
            }

            if entry_fp.stable_ticks == 2 {
                info!(path = %path.display(), bytes = len, "Detected stable model drop; starting auto-configuration");
                if let Err(err) = ingest_model_file(state.clone(), path.clone()).await {
                    warn!(path = %path.display(), error = %err, "Failed to ingest dropped model");
                }
            }
        }

        // Clean up fingerprints for deleted files.
        seen.retain(|p, _| present_paths.contains(p));
    }
}

fn is_supported_dataset_file(path: &Path) -> bool {
    let fname = match path.file_name().and_then(|s| s.to_str()) {
        Some(f) => f,
        None => return false,
    };
    if fname.starts_with('.') || fname.ends_with(".part") || fname.ends_with(".tmp") {
        return false;
    }
    matches!(
        path.extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("jsonl" | "ndjson" | "json" | "csv" | "txt")
    )
}

/// Continuously watch `state.datasets_dir` for dropped fine-tuning datasets.
pub async fn run_datasets_watcher(state: Arc<AppState>) {
    let mut seen: HashMap<PathBuf, FileFingerprint> = HashMap::new();
    let mut ticker = tokio::time::interval(Duration::from_millis(1200));

    loop {
        ticker.tick().await;
        if state.shutting_down.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }

        let Ok(mut dir) = tokio::fs::read_dir(&state.datasets_dir).await else {
            continue;
        };

        let mut present_paths = Vec::new();
        while let Ok(Some(entry)) = dir.next_entry().await {
            let path = entry.path();
            if !path.is_file() || !is_supported_dataset_file(&path) {
                continue;
            }
            present_paths.push(path.clone());

            let Ok(meta) = entry.metadata().await else { continue };
            let len = meta.len();
            if len == 0 {
                continue;
            }
            let modified = meta.modified().ok();
            let ds_id = model_id_from_path(&path);

            if state.datasets.read().await.contains_key(&ds_id) {
                continue;
            }

            let fp = seen.entry(path.clone()).or_insert(FileFingerprint {
                len,
                modified,
                stable_ticks: 0,
            });
            if fp.len == len && fp.modified == modified {
                fp.stable_ticks = fp.stable_ticks.saturating_add(1);
            } else {
                fp.len = len;
                fp.modified = modified;
                fp.stable_ticks = 0;
            }

            if fp.stable_ticks == 2 {
                let fallback_tok = default_fallback_tokenizer(&state).await;
                let p_clone = path.clone();
                let id_clone = ds_id.clone();
                if let Ok(Ok((summary, samples))) = tokio::task::spawn_blocking(move || {
                    inspect_and_load_dataset(id_clone, &p_clone, &fallback_tok)
                })
                .await
                {
                    info!(dataset_id = %ds_id, rows = summary.valid_rows, schema = ?summary.schema, "Auto-ingested dropped dataset");
                    state
                        .datasets
                        .write()
                        .await
                        .insert(ds_id, StoredDataset { summary, samples });
                }
            }
        }
        seen.retain(|p, _| present_paths.contains(p));
    }
}

async fn default_fallback_tokenizer(state: &AppState) -> Arc<TokenizerEngine> {
    if let Some(tok) = state.tokenizers.read().await.values().next() {
        return tok.clone();
    }
    let meta = ModelMetadata {
        format: ModelFormat::Gguf,
        name: "fallback".into(),
        architecture: "llama".into(),
        quantization: "Q8_0".into(),
        is_quantized: true,
        is_multimodal: false,
        is_vision_projector: false,
        parameter_count: 1,
        weight_bytes: 1,
        file_bytes: 1,
        tensor_count: 0,
        n_layers: 1,
        hidden_size: 64,
        n_heads: 1,
        n_kv_heads: 1,
        context_length: 4096,
        vocab_size: 256,
        alignment: 32,
        data_offset: 0,
        dtype_breakdown: BTreeMap::new(),
        sample_vocab: Vec::new(),
        chat_template: None,
        bos_token_id: None,
        eos_token_id: None,
        merges_count: 0,
        companion_files: Vec::new(),
    };
    Arc::new(TokenizerEngine::byte_fallback(&meta))
}
