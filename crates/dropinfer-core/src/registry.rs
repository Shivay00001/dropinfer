use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{OwnedSemaphorePermit, RwLock, Semaphore};

use crate::error::{DropInferError, Result};
use crate::format::ModelMetadata;
use crate::planner::AutoConfigPlan;

/// Lifecycle state for a registered model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    Ingesting,
    Inspecting,
    Configuring,
    Loading,
    Ready,
    Draining,
    Failed,
}

impl std::fmt::Display for ModelState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::Ingesting => "ingesting",
            Self::Inspecting => "inspecting",
            Self::Configuring => "configuring",
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Draining => "draining",
            Self::Failed => "failed",
        };
        f.write_str(s)
    }
}

/// Serializable public view of a registered model entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecord {
    pub id: String,
    pub path: PathBuf,
    pub sha256: String,
    pub state: ModelState,
    pub created_at: u64,
    pub active_requests: usize,
    pub metadata: ModelMetadata,
    pub plan: AutoConfigPlan,
    pub error_message: Option<String>,
}

/// Live entry inside the hot-swap model registry.
pub struct ModelEntry {
    pub id: String,
    pub path: PathBuf,
    pub sha256: String,
    pub state: RwLock<ModelState>,
    pub created_at: u64,
    pub active_requests: AtomicUsize,
    pub metadata: ModelMetadata,
    pub plan: AutoConfigPlan,
    pub error_message: RwLock<Option<String>>,
    pub concurrency_gate: Arc<Semaphore>,
}

impl ModelEntry {
    pub fn new(
        id: String,
        path: PathBuf,
        sha256: String,
        metadata: ModelMetadata,
        plan: AutoConfigPlan,
    ) -> Self {
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let max_conc = plan.max_concurrent_requests.max(1) as usize;
        Self {
            id,
            path,
            sha256,
            state: RwLock::new(ModelState::Loading),
            created_at,
            active_requests: AtomicUsize::new(0),
            metadata,
            plan,
            error_message: RwLock::new(None),
            concurrency_gate: Arc::new(Semaphore::new(max_conc)),
        }
    }

    pub async fn snapshot(&self) -> ModelRecord {
        ModelRecord {
            id: self.id.clone(),
            path: self.path.clone(),
            sha256: self.sha256.clone(),
            state: *self.state.read().await,
            created_at: self.created_at,
            active_requests: self.active_requests.load(Ordering::Relaxed),
            metadata: self.metadata.clone(),
            plan: self.plan.clone(),
            error_message: self.error_message.read().await.clone(),
        }
    }
}

/// RAII lease guarding active inference requests against model draining and concurrency caps.
pub struct RequestLease {
    entry: Arc<ModelEntry>,
    _permit: OwnedSemaphorePermit,
}

impl Drop for RequestLease {
    fn drop(&mut self) {
        self.entry.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Thread-safe, atomic hot-swap model registry.
#[derive(Default)]
pub struct ModelRegistry {
    entries: RwLock<HashMap<String, Arc<ModelEntry>>>,
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn upsert(&self, entry: Arc<ModelEntry>) {
        let mut map = self.entries.write().await;
        map.insert(entry.id.clone(), entry);
    }

    pub async fn get(&self, id: &str) -> Option<Arc<ModelEntry>> {
        let map = self.entries.read().await;
        map.get(id).cloned()
    }

    pub async fn find_by_path(&self, path: &Path) -> Option<Arc<ModelEntry>> {
        let map = self.entries.read().await;
        map.values().find(|e| e.path == path).cloned()
    }

    pub async fn list(&self) -> Vec<ModelRecord> {
        let entries: Vec<Arc<ModelEntry>> = {
            let map = self.entries.read().await;
            map.values().cloned().collect()
        };
        let mut out = Vec::with_capacity(entries.len());
        for entry in entries {
            out.push(entry.snapshot().await);
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    pub async fn ready_count(&self) -> usize {
        let entries: Vec<Arc<ModelEntry>> = {
            let map = self.entries.read().await;
            map.values().cloned().collect()
        };
        let mut count = 0;
        for entry in entries {
            if *entry.state.read().await == ModelState::Ready {
                count += 1;
            }
        }
        count
    }

    /// Acquire a bounded concurrency lease for a ready model.
    pub async fn acquire_lease(&self, id: &str) -> Result<(Arc<ModelEntry>, RequestLease)> {
        let entry = self
            .get(id)
            .await
            .ok_or_else(|| DropInferError::ModelNotFound(id.to_string()))?;

        let state = *entry.state.read().await;
        if state != ModelState::Ready {
            return Err(DropInferError::ModelNotReady(state.to_string()));
        }

        let permit = entry
            .concurrency_gate
            .clone()
            .try_acquire_owned()
            .map_err(|_| DropInferError::Overloaded)?;

        entry.active_requests.fetch_add(1, Ordering::AcqRel);
        Ok((
            entry.clone(),
            RequestLease {
                entry,
                _permit: permit,
            },
        ))
    }

    /// Mark a model as draining and remove it from active routing.
    pub async fn remove(&self, id: &str) -> Option<Arc<ModelEntry>> {
        let removed = {
            let mut map = self.entries.write().await;
            map.remove(id)
        };
        if let Some(ref entry) = removed {
            *entry.state.write().await = ModelState::Draining;
        }
        removed
    }
}

/// Sanitize uploaded filenames against path traversal and unsafe characters.
pub fn sanitize_model_filename(raw_name: &str) -> Result<String> {
    let trimmed = raw_name.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains('\0')
        || trimmed.starts_with('.')
    {
        return Err(DropInferError::SecurityViolation(format!(
            "unsafe filename rejected: '{raw_name}'"
        )));
    }
    let clean: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    Ok(clean)
}

/// Derive a stable, OpenAI-friendly model ID from a filename.
pub fn model_id_from_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string()
}

/// Compute SHA-256 hex digest using a streaming 1 MiB buffer (safe for multi-GB models).
pub fn compute_sha256_file(path: &Path) -> Result<String> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_path_traversal_filenames() {
        assert!(sanitize_model_filename("../../etc/passwd").is_err());
        assert!(sanitize_model_filename("foo/bar.gguf").is_err());
        assert!(sanitize_model_filename("..\\evil.gguf").is_err());
        assert!(sanitize_model_filename(".hidden.gguf").is_err());
        assert_eq!(
            sanitize_model_filename("Llama-3-8B.Q4_K_M.gguf").unwrap(),
            "Llama-3-8B.Q4_K_M.gguf"
        );
    }
}
