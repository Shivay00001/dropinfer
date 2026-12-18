use serde::{Deserialize, Serialize};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use thiserror::Error;
use tokio::sync::mpsc;

use dropinfer_core::{AutoConfigPlan, ModelMetadata};

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("Engine I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Model load failed: {0}")]
    LoadFailed(String),

    #[error("Inference execution failed: {0}")]
    ExecutionFailed(String),

    #[error("Model not loaded in engine: {0}")]
    NotLoaded(String),
}

pub type EngineResult<T> = std::result::Result<T, EngineError>;
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// OpenAI-compatible message content (plain text or multimodal array).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    pub fn as_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text { text } => Some(text.clone()),
                    ContentPart::ImageUrl { image_url } => {
                        Some(format!("[image:{}]", image_url.url))
                    }
                })
                .collect::<Vec<_>>()
                .join(" "),
        }
    }

    pub fn has_images(&self) -> bool {
        match self {
            Self::Text(_) => false,
            Self::Parts(parts) => parts
                .iter()
                .any(|p| matches!(p, ContentPart::ImageUrl { .. })),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrlRef },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUrlRef {
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: MessageContent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
}

fn default_temperature() -> f32 {
    0.7
}

fn default_max_tokens() -> u32 {
    256
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenChunk {
    pub content: String,
    pub finish_reason: Option<String>,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageStats {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChoice {
    pub index: u32,
    pub message: ChatResponseMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponseMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: UsageStats,
}

/// Pluggable backend abstraction implemented by native Rust engines and GPU sidecars.
pub trait InferenceBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;

    fn load_model<'a>(
        &'a self,
        model_id: &'a str,
        path: &'a Path,
        metadata: &'a ModelMetadata,
        plan: &'a AutoConfigPlan,
    ) -> BoxFuture<'a, EngineResult<()>>;

    fn generate_stream<'a>(
        &'a self,
        model_id: &'a str,
        request: ChatCompletionRequest,
        tx: mpsc::Sender<EngineResult<TokenChunk>>,
    ) -> BoxFuture<'a, EngineResult<()>>;

    fn compute_embedding<'a>(
        &'a self,
        model_id: &'a str,
        input: &'a str,
    ) -> BoxFuture<'a, EngineResult<Vec<f32>>>;

    fn register_lora_adapter<'a>(
        &'a self,
        adapter_model_id: &'a str,
        base_model_id: &'a str,
        adapter_json_path: &'a Path,
    ) -> BoxFuture<'a, EngineResult<()>>;

    fn unload_model<'a>(&'a self, model_id: &'a str) -> BoxFuture<'a, EngineResult<()>>;
}
