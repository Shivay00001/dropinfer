pub mod backend;
pub mod lora_trainer;
pub mod native_tiny;
pub mod sidecar;

pub use backend::{
    BoxFuture, ChatCompletionChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage,
    ChatResponseMessage, ContentPart, EngineError, EngineResult, ImageUrlRef, InferenceBackend,
    MessageContent, TokenChunk, UsageStats,
};
pub use lora_trainer::{
    build_finetune_sidecar_args, train_lora_adapter, LoraAdapterWeights, TrainingProgressEvent,
};
pub use native_tiny::{dequantize_q8_0_block, f16_to_f32, NativeRustEngine};
pub use sidecar::{build_sidecar_launch_args, HybridBackend};
