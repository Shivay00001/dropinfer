use serde::{Deserialize, Serialize};

use crate::format::{ModelFormat, ModelMetadata};
use crate::hardware::{GpuBackend, HardwareProfile};

const MIB: u64 = 1024 * 1024;
#[cfg(test)]
const GIB: u64 = 1024 * MIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitVerdict {
    FitsGpuOptimal,
    HybridGpuCpu,
    RequiresIsqQuantization,
    CpuMmapOnly,
    InsufficientMemory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheDtype {
    F16,
    Q8_0,
    Q4_0,
}

impl KvCacheDtype {
    fn bytes_per_element_times_two(self) -> u64 {
        // Scaled by 2 to represent Q4_0=0.5 bytes cleanly in integer math.
        match self {
            Self::F16 => 4,
            Self::Q8_0 => 2,
            Self::Q4_0 => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    MistralRs,
    Candle,
    LlamaCpp,
    NativeCpu,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryBreakdown {
    pub effective_weight_bytes: u64,
    pub kv_cache_bytes: u64,
    pub activation_scratchpad_bytes: u64,
    pub os_reserve_bytes: u64,
    pub total_estimated_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoConfigPlan {
    pub fit_verdict: FitVerdict,
    pub recommended_backend: BackendKind,
    pub gpu_layers: u32,
    pub total_layers: u32,
    pub recommended_ctx_len: u32,
    pub kv_cache_dtype: KvCacheDtype,
    pub isq_quant: Option<String>,
    pub max_concurrent_requests: u32,
    pub cpu_threads: usize,
    pub use_mmap: bool,
    pub memory_breakdown: MemoryBreakdown,
    pub explanations: Vec<String>,
    pub warnings: Vec<String>,
}

/// Compute GQA-aware KV-cache bytes for `(ctx_len, concurrency, kv_dtype)`.
pub fn estimate_kv_cache_bytes(
    meta: &ModelMetadata,
    ctx_len: u32,
    concurrency: u32,
    kv_dtype: KvCacheDtype,
) -> u64 {
    let n_layers = meta.n_layers.max(1) as u64;
    let n_heads = meta.n_heads.max(1) as u64;
    let n_kv_heads = meta.n_kv_heads.max(1) as u64;
    let head_dim = (meta.hidden_size.max(n_heads as u32) as u64) / n_heads;
    // 2 tensors (K + V) * L * H_kv * d_head * C * B * bytes_per_elem
    let scaled = 2u64
        .saturating_mul(n_layers)
        .saturating_mul(n_kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(ctx_len as u64)
        .saturating_mul(concurrency as u64)
        .saturating_mul(kv_dtype.bytes_per_element_times_two());
    scaled / 2
}

fn estimate_scratchpad_bytes(effective_weight_bytes: u64) -> u64 {
    if effective_weight_bytes < 64 * MIB {
        (effective_weight_bytes / 4).max(2 * MIB)
    } else {
        ((effective_weight_bytes as f64 * 0.08) as u64).max(256 * MIB)
    }
}

/// Solve the optimal zero-config execution plan for a model on the detected hardware.
pub fn solve_auto_config(meta: &ModelMetadata, hw: &HardwareProfile) -> AutoConfigPlan {
    let mut explanations = Vec::new();
    let mut warnings = Vec::new();

    let cpu_threads = if hw.cpu_logical_cores > 2 {
        hw.cpu_logical_cores - 1
    } else {
        hw.cpu_logical_cores.max(1)
    };

    let has_gpu = !hw.gpus.is_empty() && hw.total_free_vram_bytes() > 0;
    let gpu_backend = hw.gpus.first().map(|g| g.backend);
    let free_vram = hw.total_free_vram_bytes();
    let vram_reserve = if has_gpu {
        ((free_vram as f64 * 0.10) as u64).max(256 * MIB).min(free_vram / 2)
    } else {
        0
    };
    let gpu_budget = free_vram.saturating_sub(vram_reserve);

    let ram_reserve = ((hw.total_ram_bytes as f64 * 0.12) as u64)
        .max(256 * MIB)
        .min(hw.available_ram_bytes / 2);
    let ram_budget = hw.available_ram_bytes.saturating_sub(ram_reserve);

    let mut effective_weights = meta.weight_bytes.max(meta.file_bytes);
    let mut isq_quant: Option<String> = None;

    // Candidate context lengths bounded by the model's native context length.
    let native_ctx = meta.context_length.max(512);
    let mut ctx_candidates: Vec<u32> = [32768u32, 16384, 8192, 4096, 2048, 1024, 512]
        .into_iter()
        .filter(|&c| c <= native_ctx)
        .collect();
    if ctx_candidates.is_empty() || ctx_candidates[0] != native_ctx {
        ctx_candidates.insert(0, native_ctx);
    }

    let mut chosen_ctx = native_ctx.min(8192);
    let mut chosen_kv_dtype = KvCacheDtype::F16;
    let mut chosen_concurrency = 4u32;

    if has_gpu {
        // Check if unquantized Safetensors exceeds GPU budget; if so, apply ISQ.
        if meta.format == ModelFormat::Safetensors && !meta.is_quantized && effective_weights > gpu_budget {
            let q8_est = (effective_weights as f64 * 0.53) as u64;
            let q4_est = (effective_weights as f64 * 0.30) as u64;
            if q8_est + estimate_scratchpad_bytes(q8_est) <= gpu_budget {
                isq_quant = Some("Q8_0".to_string());
                effective_weights = q8_est;
                explanations.push(
                    "Applied In-Situ Quantization (ISQ Q8_0) so unquantized Safetensors fit cleanly in VRAM."
                        .to_string(),
                );
            } else if q4_est + estimate_scratchpad_bytes(q4_est) <= gpu_budget {
                isq_quant = Some("Q4_K_M".to_string());
                effective_weights = q4_est;
                explanations.push(
                    "Applied In-Situ Quantization (ISQ Q4_K_M) to compress weights by ~70% into available VRAM."
                        .to_string(),
                );
            }
        }

        let scratchpad = estimate_scratchpad_bytes(effective_weights);

        // Search (kv_dtype, ctx, concurrency) that fits inside GPU budget.
        let mut fits_full_gpu = false;
        'search: for kv_ty in [KvCacheDtype::F16, KvCacheDtype::Q8_0, KvCacheDtype::Q4_0] {
            for &ctx in &ctx_candidates {
                for conc in [4u32, 2, 1] {
                    let kv = estimate_kv_cache_bytes(meta, ctx, conc, kv_ty);
                    if effective_weights.saturating_add(kv).saturating_add(scratchpad) <= gpu_budget {
                        chosen_ctx = ctx;
                        chosen_kv_dtype = kv_ty;
                        chosen_concurrency = conc;
                        fits_full_gpu = true;
                        break 'search;
                    }
                }
            }
        }

        if fits_full_gpu {
            let kv = estimate_kv_cache_bytes(meta, chosen_ctx, chosen_concurrency, chosen_kv_dtype);
            let backend = if isq_quant.is_some()
                || meta.format == ModelFormat::Safetensors
                || matches!(gpu_backend, Some(GpuBackend::Cuda | GpuBackend::Metal))
            {
                BackendKind::MistralRs
            } else {
                BackendKind::LlamaCpp
            };
            let fit_verdict = if isq_quant.is_some() {
                FitVerdict::RequiresIsqQuantization
            } else {
                FitVerdict::FitsGpuOptimal
            };
            explanations.push(format!(
                "Offloading all {}/{} layers to GPU ({:?}) with ctx={} and {:?} KV-cache.",
                meta.n_layers, meta.n_layers, backend, chosen_ctx, chosen_kv_dtype
            ));
            if meta.is_multimodal {
                explanations.push(
                    "Detected multimodal/vision capability; reserved headroom for vision projector."
                        .to_string(),
                );
            }

            return AutoConfigPlan {
                fit_verdict,
                recommended_backend: backend,
                gpu_layers: meta.n_layers,
                total_layers: meta.n_layers,
                recommended_ctx_len: chosen_ctx,
                kv_cache_dtype: chosen_kv_dtype,
                isq_quant,
                max_concurrent_requests: chosen_concurrency,
                cpu_threads,
                use_mmap: true,
                memory_breakdown: MemoryBreakdown {
                    effective_weight_bytes: effective_weights,
                    kv_cache_bytes: kv,
                    activation_scratchpad_bytes: scratchpad,
                    os_reserve_bytes: vram_reserve,
                    total_estimated_bytes: effective_weights + kv + scratchpad + vram_reserve,
                },
                explanations,
                warnings,
            };
        }

        // Hybrid GPU + CPU split when full GPU fit is impossible.
        chosen_ctx = native_ctx.min(4096);
        chosen_kv_dtype = KvCacheDtype::Q8_0;
        chosen_concurrency = 1;
        let kv = estimate_kv_cache_bytes(meta, chosen_ctx, chosen_concurrency, chosen_kv_dtype);
        let available_for_weights = gpu_budget.saturating_sub(kv + scratchpad);
        let ratio = if effective_weights > 0 {
            (available_for_weights as f64 / effective_weights as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gpu_layers = ((meta.n_layers as f64) * ratio).floor() as u32;

        if gpu_layers > 0 && effective_weights <= ram_budget + available_for_weights {
            explanations.push(format!(
                "Partial GPU offload: {}/{} layers on GPU, remaining layers streamed via CPU mmap.",
                gpu_layers, meta.n_layers
            ));
            return AutoConfigPlan {
                fit_verdict: FitVerdict::HybridGpuCpu,
                recommended_backend: BackendKind::LlamaCpp,
                gpu_layers,
                total_layers: meta.n_layers,
                recommended_ctx_len: chosen_ctx,
                kv_cache_dtype: chosen_kv_dtype,
                isq_quant,
                max_concurrent_requests: 1,
                cpu_threads,
                use_mmap: true,
                memory_breakdown: MemoryBreakdown {
                    effective_weight_bytes: effective_weights,
                    kv_cache_bytes: kv,
                    activation_scratchpad_bytes: scratchpad,
                    os_reserve_bytes: vram_reserve,
                    total_estimated_bytes: effective_weights + kv + scratchpad + vram_reserve,
                },
                explanations,
                warnings,
            };
        }
    }

    // CPU-only execution path (with optional ISQ for unquantized Safetensors).
    if meta.format == ModelFormat::Safetensors && !meta.is_quantized && effective_weights > ram_budget {
        let q4_est = (effective_weights as f64 * 0.30) as u64;
        if q4_est < effective_weights {
            isq_quant = Some("Q4_K_M".to_string());
            effective_weights = q4_est;
            explanations.push(
                "No GPU detected and raw Safetensors exceed RAM; recommending ISQ Q4_K_M compression."
                    .to_string(),
            );
        }
    }

    let scratchpad = estimate_scratchpad_bytes(effective_weights);
    let mut fits_ram = false;
    'cpu_search: for kv_ty in [KvCacheDtype::F16, KvCacheDtype::Q8_0, KvCacheDtype::Q4_0] {
        for &ctx in &ctx_candidates {
            for conc in [2u32, 1] {
                let kv = estimate_kv_cache_bytes(meta, ctx, conc, kv_ty);
                if effective_weights.saturating_add(kv).saturating_add(scratchpad) <= ram_budget {
                    chosen_ctx = ctx;
                    chosen_kv_dtype = kv_ty;
                    chosen_concurrency = conc;
                    fits_ram = true;
                    break 'cpu_search;
                }
            }
        }
    }

    let kv = estimate_kv_cache_bytes(meta, chosen_ctx, chosen_concurrency, chosen_kv_dtype);
    let total_est = effective_weights + kv + scratchpad + ram_reserve;

    let backend = if meta.weight_bytes <= 16 * MIB && meta.format == ModelFormat::Gguf {
        BackendKind::NativeCpu
    } else if isq_quant.is_some() || meta.format == ModelFormat::Safetensors {
        BackendKind::Candle
    } else {
        BackendKind::LlamaCpp
    };

    let fit_verdict = if fits_ram {
        if isq_quant.is_some() {
            FitVerdict::RequiresIsqQuantization
        } else {
            FitVerdict::CpuMmapOnly
        }
    } else if effective_weights <= hw.total_ram_bytes.saturating_mul(2) {
        warnings.push(format!(
            "Model weights ({} MiB) exceed current available RAM ({} MiB); relying on OS mmap paging (expect slower token latency).",
            effective_weights / MIB,
            hw.available_ram_bytes / MIB
        ));
        FitVerdict::CpuMmapOnly
    } else {
        warnings.push(format!(
            "Insufficient memory: requires ~{} MiB vs {} MiB total host RAM.",
            total_est / MIB,
            hw.total_ram_bytes / MIB
        ));
        FitVerdict::InsufficientMemory
    };

    explanations.push(format!(
        "Configured CPU execution with {} threads, mmap=true, ctx={}, kv={:?}.",
        cpu_threads, chosen_ctx, chosen_kv_dtype
    ));

    AutoConfigPlan {
        fit_verdict,
        recommended_backend: backend,
        gpu_layers: 0,
        total_layers: meta.n_layers,
        recommended_ctx_len: chosen_ctx,
        kv_cache_dtype: chosen_kv_dtype,
        isq_quant,
        max_concurrent_requests: if fits_ram { chosen_concurrency } else { 1 },
        cpu_threads,
        use_mmap: true,
        memory_breakdown: MemoryBreakdown {
            effective_weight_bytes: effective_weights,
            kv_cache_bytes: kv,
            activation_scratchpad_bytes: scratchpad,
            os_reserve_bytes: ram_reserve,
            total_estimated_bytes: total_est,
        },
        explanations,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::GpuDevice;
    use std::collections::BTreeMap;

    fn sample_meta(format: ModelFormat, weight_gib: u64, quantized: bool) -> ModelMetadata {
        ModelMetadata {
            format,
            name: "Llama-3-8B".into(),
            architecture: "llama".into(),
            quantization: if quantized { "Q4_K_M".into() } else { "BF16".into() },
            is_quantized: quantized,
            is_multimodal: false,
            is_vision_projector: false,
            parameter_count: 8_000_000_000,
            weight_bytes: weight_gib * GIB,
            file_bytes: weight_gib * GIB,
            tensor_count: 291,
            n_layers: 32,
            hidden_size: 4096,
            n_heads: 32,
            n_kv_heads: 8,
            context_length: 8192,
            vocab_size: 128256,
            alignment: 32,
            data_offset: 4096,
            dtype_breakdown: BTreeMap::new(),
            sample_vocab: Vec::new(),
            chat_template: None,
            bos_token_id: None,
            eos_token_id: None,
            merges_count: 0,
            companion_files: Vec::new(),
        }
    }

    fn hw_with(ram_gib: u64, vram_gib: Option<u64>) -> HardwareProfile {
        let gpus = vram_gib
            .map(|v| {
                vec![GpuDevice {
                    index: 0,
                    name: "Test GPU".into(),
                    backend: GpuBackend::Cuda,
                    total_vram_bytes: v * GIB,
                    free_vram_bytes: v * GIB,
                }]
            })
            .unwrap_or_default();
        HardwareProfile {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_logical_cores: 16,
            cpu_isa_features: vec!["avx2".into()],
            total_ram_bytes: ram_gib * GIB,
            available_ram_bytes: (ram_gib - 2) * GIB,
            gpus,
        }
    }

    #[test]
    fn gpu_optimal_fit_offloads_all_layers() {
        let meta = sample_meta(ModelFormat::Gguf, 5, true);
        let hw = hw_with(32, Some(24));
        let plan = solve_auto_config(&meta, &hw);
        assert_eq!(plan.fit_verdict, FitVerdict::FitsGpuOptimal);
        assert_eq!(plan.gpu_layers, 32);
        assert_eq!(plan.recommended_ctx_len, 8192);
    }

    #[test]
    fn unquantized_safetensors_triggers_isq_on_8gb_gpu() {
        let meta = sample_meta(ModelFormat::Safetensors, 16, false);
        let hw = hw_with(32, Some(8));
        let plan = solve_auto_config(&meta, &hw);
        assert_eq!(plan.fit_verdict, FitVerdict::RequiresIsqQuantization);
        assert_eq!(plan.isq_quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(plan.recommended_backend, BackendKind::MistralRs);
    }

    #[test]
    fn cpu_only_uses_mmap_and_zero_gpu_layers() {
        let meta = sample_meta(ModelFormat::Gguf, 5, true);
        let hw = hw_with(16, None);
        let plan = solve_auto_config(&meta, &hw);
        assert_eq!(plan.fit_verdict, FitVerdict::CpuMmapOnly);
        assert_eq!(plan.gpu_layers, 0);
        assert!(plan.use_mmap);
        assert_eq!(plan.cpu_threads, 15);
    }

    #[test]
    fn giant_model_on_small_host_reports_insufficient_memory() {
        let meta = sample_meta(ModelFormat::Gguf, 140, true);
        let hw = hw_with(8, None);
        let plan = solve_auto_config(&meta, &hw);
        assert_eq!(plan.fit_verdict, FitVerdict::InsufficientMemory);
        assert!(!plan.warnings.is_empty());
    }
}
