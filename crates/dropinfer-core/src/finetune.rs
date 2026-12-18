use serde::{Deserialize, Serialize};

use crate::dataset::DatasetSummary;
use crate::format::ModelMetadata;
use crate::hardware::HardwareProfile;

const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FineTuneMethod {
    LoraBf16,
    QLoraNf4,
    CpuLoraF32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FineTuneFitVerdict {
    FitsGpuLoraOptimal,
    FitsGpuQLora,
    CpuLoraFallback,
    InsufficientMemory,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FineTuneMemoryBreakdown {
    pub base_weight_bytes: u64,
    pub lora_params_and_grads_bytes: u64,
    pub optimizer_state_bytes: u64,
    pub activation_bytes: u64,
    pub total_estimated_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FineTunePlan {
    pub method: FineTuneMethod,
    pub fit_verdict: FineTuneFitVerdict,
    pub lora_rank: u32,
    pub lora_alpha: u32,
    pub lora_dropout: f32,
    pub target_modules: Vec<String>,
    pub micro_batch_size: u32,
    pub gradient_accumulation_steps: u32,
    pub learning_rate: f64,
    pub epochs: u32,
    pub max_seq_len: u32,
    pub cpu_threads: usize,
    pub memory_breakdown: FineTuneMemoryBreakdown,
    pub explanations: Vec<String>,
    pub warnings: Vec<String>,
}

fn estimate_training_memory(
    meta: &ModelMetadata,
    base_bytes: u64,
    lora_rank: u32,
    micro_batch: u32,
    seq_len: u32,
) -> FineTuneMemoryBreakdown {
    // Approximate LoRA adapter parameters across q/k/v/o projections:
    // 4 projections * 2 matrices * d_model * r * n_layers
    let lora_params = 4u64
        .saturating_mul(2)
        .saturating_mul(meta.hidden_size.max(64) as u64)
        .saturating_mul(lora_rank as u64)
        .saturating_mul(meta.n_layers.max(1) as u64);

    // FP32 weights + FP32 gradients = 8 bytes/param
    let lora_params_and_grads_bytes = lora_params.saturating_mul(8);
    // AdamW (m, v in FP32) = 8 bytes/param
    let optimizer_state_bytes = lora_params.saturating_mul(8);
    // Gradient-checkpointed activations: B * S * L * d * 2 bytes (or scaled cleanly)
    let activation_bytes = (micro_batch as u64)
        .saturating_mul(seq_len as u64)
        .saturating_mul(meta.n_layers.max(1) as u64)
        .saturating_mul(meta.hidden_size.max(64) as u64)
        .saturating_mul(2)
        .min(8 * 1024 * MIB);

    FineTuneMemoryBreakdown {
        base_weight_bytes: base_bytes,
        lora_params_and_grads_bytes,
        optimizer_state_bytes,
        activation_bytes,
        total_estimated_bytes: base_bytes
            .saturating_add(lora_params_and_grads_bytes)
            .saturating_add(optimizer_state_bytes)
            .saturating_add(activation_bytes),
    }
}

/// Automatically solve LoRA/QLoRA training hyperparameters and memory budget for `(model, hw, dataset)`.
pub fn solve_finetune_plan(
    meta: &ModelMetadata,
    hw: &HardwareProfile,
    dataset: &DatasetSummary,
) -> FineTunePlan {
    let mut explanations = Vec::new();
    let mut warnings = Vec::new();

    let target_modules = vec![
        "q_proj".to_string(),
        "k_proj".to_string(),
        "v_proj".to_string(),
        "o_proj".to_string(),
    ];

    let cpu_threads = if hw.cpu_logical_cores > 2 {
        hw.cpu_logical_cores - 1
    } else {
        hw.cpu_logical_cores.max(1)
    };

    // Derive sequence length from dataset p95 tokens snapped up to power-of-2 bucket, bounded by model ctx.
    let raw_seq = (dataset.p95_tokens.max(64) as u32).next_power_of_two();
    let max_seq_len = raw_seq.clamp(128, meta.context_length.max(256).min(4096));
    let epochs = if dataset.valid_rows < 200 { 3 } else { 2 };

    let has_gpu = !hw.gpus.is_empty() && hw.total_free_vram_bytes() > 0;
    let free_vram = hw.total_free_vram_bytes();
    let vram_budget = if has_gpu {
        free_vram.saturating_sub(((free_vram as f64 * 0.10) as u64).max(256 * MIB))
    } else {
        0
    };
    let ram_budget = hw
        .available_ram_bytes
        .saturating_sub(((hw.total_ram_bytes as f64 * 0.15) as u64).max(256 * MIB));

    let fp16_base = meta.parameter_count.saturating_mul(2).max(meta.weight_bytes);
    let nf4_base = ((meta.parameter_count as f64) * 0.55) as u64;

    if has_gpu {
        // 1. Try BF16 LoRA on GPU
        for (rank, mb) in [(16u32, 4u32), (16, 2), (8, 1)] {
            let mem = estimate_training_memory(meta, fp16_base, rank, mb, max_seq_len);
            if mem.total_estimated_bytes <= vram_budget {
                let grad_accum = (16 / mb).max(1);
                explanations.push(format!(
                    "BF16 LoRA (r={rank}, alpha={}) fits GPU VRAM with micro_batch={mb}, grad_accum={grad_accum}.",
                    rank * 2
                ));
                return FineTunePlan {
                    method: FineTuneMethod::LoraBf16,
                    fit_verdict: FineTuneFitVerdict::FitsGpuLoraOptimal,
                    lora_rank: rank,
                    lora_alpha: rank * 2,
                    lora_dropout: 0.05,
                    target_modules,
                    micro_batch_size: mb,
                    gradient_accumulation_steps: grad_accum,
                    learning_rate: 2e-4,
                    epochs,
                    max_seq_len,
                    cpu_threads,
                    memory_breakdown: mem,
                    explanations,
                    warnings,
                };
            }
        }

        // 2. Try 4-bit QLoRA on GPU
        for (rank, mb) in [(16u32, 2u32), (8, 1)] {
            let seq = if mb == 1 { max_seq_len.min(2048) } else { max_seq_len };
            let mem = estimate_training_memory(meta, nf4_base, rank, mb, seq);
            if mem.total_estimated_bytes <= vram_budget {
                let grad_accum = (16 / mb).max(1);
                explanations.push(format!(
                    "Selected 4-bit QLoRA (NF4 base + FP32 LoRA r={rank}) to fit within GPU VRAM budget."
                ));
                return FineTunePlan {
                    method: FineTuneMethod::QLoraNf4,
                    fit_verdict: FineTuneFitVerdict::FitsGpuQLora,
                    lora_rank: rank,
                    lora_alpha: rank * 2,
                    lora_dropout: 0.05,
                    target_modules,
                    micro_batch_size: mb,
                    gradient_accumulation_steps: grad_accum,
                    learning_rate: 2e-4,
                    epochs,
                    max_seq_len: seq,
                    cpu_threads,
                    memory_breakdown: mem,
                    explanations,
                    warnings,
                };
            }
        }
    }

    // 3. CPU LoRA fallback
    let cpu_base = meta.weight_bytes.max(meta.file_bytes);
    let rank = 8u32;
    let mem = estimate_training_memory(meta, cpu_base, rank, 1, max_seq_len.min(1024));
    let verdict = if mem.total_estimated_bytes <= ram_budget {
        explanations.push(format!(
            "Configured CPU LoRA (r={rank}, threads={cpu_threads}, seq={}) within host RAM.",
            max_seq_len.min(1024)
        ));
        FineTuneFitVerdict::CpuLoraFallback
    } else {
        warnings.push(format!(
            "Estimated training memory ({} MiB) exceeds available RAM ({} MiB); consider a smaller base model or external GPU node.",
            mem.total_estimated_bytes / MIB,
            hw.available_ram_bytes / MIB
        ));
        FineTuneFitVerdict::InsufficientMemory
    };

    FineTunePlan {
        method: FineTuneMethod::CpuLoraF32,
        fit_verdict: verdict,
        lora_rank: rank,
        lora_alpha: 16,
        lora_dropout: 0.05,
        target_modules,
        micro_batch_size: 1,
        gradient_accumulation_steps: 8,
        learning_rate: 1e-4,
        epochs,
        max_seq_len: max_seq_len.min(1024),
        cpu_threads,
        memory_breakdown: mem,
        explanations,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::DatasetSchema;
    use crate::format::ModelFormat;
    use crate::hardware::{GpuBackend, GpuDevice};
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    #[test]
    fn selects_qlora_when_bf16_exceeds_8gb_gpu() {
        let meta = ModelMetadata {
            format: ModelFormat::Safetensors,
            name: "Llama-3-8B".into(),
            architecture: "llama".into(),
            quantization: "BF16".into(),
            is_quantized: false,
            is_multimodal: false,
            is_vision_projector: false,
            parameter_count: 8_000_000_000,
            weight_bytes: 16 * 1024 * MIB,
            file_bytes: 16 * 1024 * MIB,
            tensor_count: 291,
            n_layers: 32,
            hidden_size: 4096,
            n_heads: 32,
            n_kv_heads: 8,
            context_length: 8192,
            vocab_size: 128000,
            alignment: 8,
            data_offset: 1024,
            dtype_breakdown: BTreeMap::new(),
            sample_vocab: Vec::new(),
            chat_template: None,
            bos_token_id: None,
            eos_token_id: None,
            merges_count: 0,
            companion_files: Vec::new(),
        };
        let hw = HardwareProfile {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_logical_cores: 8,
            cpu_isa_features: vec!["avx2".into()],
            total_ram_bytes: 32 * 1024 * MIB,
            available_ram_bytes: 28 * 1024 * MIB,
            gpus: vec![GpuDevice {
                index: 0,
                name: "RTX 4070 8GB".into(),
                backend: GpuBackend::Cuda,
                total_vram_bytes: 8 * 1024 * MIB,
                free_vram_bytes: 8 * 1024 * MIB,
            }],
        };
        let ds = DatasetSummary {
            id: "ds".into(),
            filename: "train.jsonl".into(),
            path: PathBuf::from("train.jsonl"),
            file_bytes: 4096,
            schema: DatasetSchema::Alpaca,
            total_rows: 100,
            valid_rows: 100,
            malformed_rows: 0,
            min_tokens: 32,
            p50_tokens: 180,
            p95_tokens: 450,
            max_tokens: 900,
            total_tokens: 18000,
            preview: Vec::new(),
        };

        let plan = solve_finetune_plan(&meta, &hw, &ds);
        assert_eq!(plan.method, FineTuneMethod::QLoraNf4);
        assert_eq!(plan.fit_verdict, FineTuneFitVerdict::FitsGpuQLora);
    }
}
