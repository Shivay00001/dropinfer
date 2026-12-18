use thiserror::Error;

/// Canonical error types across the DropInfer control plane and inspectors.
#[derive(Debug, Error)]
pub enum DropInferError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid or unsupported model format: {0}")]
    UnsupportedFormat(String),

    #[error("Malformed GGUF file: {0}")]
    MalformedGguf(String),

    #[error("Malformed Safetensors file: {0}")]
    MalformedSafetensors(String),

    #[error("Security violation: {0}")]
    SecurityViolation(String),

    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Model not ready (state: {0})")]
    ModelNotReady(String),

    #[error("Server overloaded or concurrency limit reached")]
    Overloaded,
}

pub type Result<T> = std::result::Result<T, DropInferError>;
