pub mod dataset;
pub mod error;
pub mod finetune;
pub mod format;
pub mod hardware;
pub mod planner;
pub mod registry;
pub mod tokenizer;

pub use dataset::{inspect_and_load_dataset, DatasetSchema, DatasetSummary, TrainingSample};
pub use error::{DropInferError, Result};
pub use finetune::{
    solve_finetune_plan, FineTuneFitVerdict, FineTuneMemoryBreakdown, FineTuneMethod,
    FineTunePlan,
};
pub use format::{inspect_model_file, ModelFormat, ModelMetadata};
pub use hardware::{GpuBackend, GpuDevice, HardwareProfile};
pub use planner::{
    estimate_kv_cache_bytes, solve_auto_config, AutoConfigPlan, BackendKind, FitVerdict,
    KvCacheDtype, MemoryBreakdown,
};
pub use registry::{
    compute_sha256_file, model_id_from_path, sanitize_model_filename, ModelEntry, ModelRecord,
    ModelRegistry, ModelState, RequestLease,
};
pub use tokenizer::{ChatTemplateStyle, TokenInfo, TokenizerEngine, TokenizerSource};
