use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{error, info};

use dropinfer_core::{
    compute_sha256_file, inspect_model_file, model_id_from_path, solve_auto_config,
    DatasetSummary, FineTunePlan, HardwareProfile, ModelEntry, ModelRecord, ModelRegistry,
    ModelState, TokenizerEngine, TrainingSample,
};
use dropinfer_engine::{InferenceBackend, TrainingProgressEvent};

/// Prometheus-compatible atomic telemetry counters.
#[derive(Default)]
pub struct TelemetryMetrics {
    pub requests_total: AtomicU64,
    pub requests_failed_total: AtomicU64,
    pub requests_rejected_429_total: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub upload_bytes_total: AtomicU64,
    pub finetune_jobs_total: AtomicU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FineTuneJobStatus {
    Queued,
    Running,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FineTuneJobRecord {
    pub job_id: String,
    pub base_model_id: String,
    pub dataset_id: String,
    pub output_model_id: String,
    pub status: FineTuneJobStatus,
    pub plan: FineTunePlan,
    pub current_step: usize,
    pub total_steps: usize,
    pub current_epoch: u32,
    pub latest_loss: Option<f32>,
    pub loss_history: Vec<TrainingProgressEvent>,
    pub adapter_path: Option<PathBuf>,
    pub deployed: bool,
    pub error_message: Option<String>,
}

pub struct StoredDataset {
    pub summary: DatasetSummary,
    pub samples: Vec<TrainingSample>,
}

/// Shared application state injected into Axum routes and background watchers.
pub struct AppState {
    pub models_dir: PathBuf,
    pub datasets_dir: PathBuf,
    pub adapters_dir: PathBuf,
    pub hardware: HardwareProfile,
    pub registry: Arc<ModelRegistry>,
    pub backend: Arc<dyn InferenceBackend>,
    pub tokenizers: RwLock<HashMap<String, Arc<TokenizerEngine>>>,
    pub datasets: RwLock<HashMap<String, StoredDataset>>,
    pub finetune_jobs: RwLock<HashMap<String, Arc<RwLock<FineTuneJobRecord>>>>,
    pub metrics: Arc<TelemetryMetrics>,
    pub shutting_down: AtomicBool,
}

/// Inspect, auto-configure, load tokenizer, load weights, and register a model file atomically.
pub async fn ingest_model_file(
    state: Arc<AppState>,
    path: PathBuf,
) -> Result<ModelRecord, String> {
    let model_id = model_id_from_path(&path);

    let inspect_path = path.clone();
    let metadata = tokio::task::spawn_blocking(move || inspect_model_file(&inspect_path))
        .await
        .map_err(|e| format!("inspector task panic: {e}"))?
        .map_err(|e| format!("format inspection failed: {e}"))?;

    let sha_path = path.clone();
    let sha256 = tokio::task::spawn_blocking(move || compute_sha256_file(&sha_path))
        .await
        .map_err(|e| format!("sha256 task panic: {e}"))?
        .map_err(|e| format!("checksum failed: {e}"))?;

    let tok_path = path.clone();
    let tok_meta = metadata.clone();
    let tokenizer = Arc::new(
        tokio::task::spawn_blocking(move || TokenizerEngine::from_model(&tok_path, &tok_meta))
            .await
            .map_err(|e| format!("tokenizer init panic: {e}"))?,
    );

    let plan = solve_auto_config(&metadata, &state.hardware);
    let entry = Arc::new(ModelEntry::new(
        model_id.clone(),
        path.clone(),
        sha256,
        metadata,
        plan,
    ));
    state.registry.upsert(entry.clone()).await;
    state
        .tokenizers
        .write()
        .await
        .insert(model_id.clone(), tokenizer);

    match state
        .backend
        .load_model(&entry.id, &entry.path, &entry.metadata, &entry.plan)
        .await
    {
        Ok(()) => {
            *entry.state.write().await = ModelState::Ready;
            info!(
                model_id = %entry.id,
                format = ?entry.metadata.format,
                quant = %entry.metadata.quantization,
                verdict = ?entry.plan.fit_verdict,
                backend = %state.backend.backend_name(),
                "Model auto-configured and ready"
            );
        }
        Err(err) => {
            let msg = err.to_string();
            *entry.state.write().await = ModelState::Failed;
            *entry.error_message.write().await = Some(msg.clone());
            error!(model_id = %entry.id, error = %msg, "Model backend load failed");
        }
    }

    Ok(entry.snapshot().await)
}
