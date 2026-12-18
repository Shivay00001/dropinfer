use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, RwLock};
use uuid::Uuid;

use dropinfer_core::{
    inspect_model_file, sanitize_model_filename, solve_auto_config, solve_finetune_plan,
    DatasetSchema, DatasetSummary, DropInferError, FineTuneFitVerdict, FineTuneMethod,
    FitVerdict, GpuBackend, GpuDevice, HardwareProfile, ModelFormat, ModelMetadata, ModelRegistry,
    TokenizerEngine,
};
use dropinfer_engine::{train_lora_adapter, HybridBackend, TrainingProgressEvent};

use crate::api::build_router;
use crate::pipeline::{AppState, TelemetryMetrics};
use crate::watcher::{run_datasets_watcher, run_models_watcher};

#[derive(Debug, Clone, Serialize)]
pub struct GateResult {
    pub gate: String,
    pub passed: bool,
    pub duration_ms: f64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalScorecard {
    pub overall_passed: bool,
    pub gates_passed: usize,
    pub gates_total: usize,
    pub total_duration_ms: f64,
    pub gates: Vec<GateResult>,
}

fn synthetic_gguf_bytes(name: &str) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    let write_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&7u64.to_le_bytes());

    write_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut buf, "llama");

    write_str(&mut buf, "general.name");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut buf, name);

    write_str(&mut buf, "general.file_type");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&7u32.to_le_bytes()); // Q8_0

    write_str(&mut buf, "llama.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&2u32.to_le_bytes());

    write_str(&mut buf, "llama.embedding_length");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&64u32.to_le_bytes());

    write_str(&mut buf, "llama.head_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());

    write_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&4u64.to_le_bytes());
    for tok in ["<bos>", "dropinfer", "production", "ready"] {
        write_str(&mut buf, tok);
    }

    write_str(&mut buf, "tok_embd.weight");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&32u64.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());

    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    buf.extend_from_slice(&0x3C00u16.to_le_bytes());
    buf.extend_from_slice(&[5u8; 32]);
    buf
}

async fn http_call(base: &str, raw_req: &[u8]) -> Result<String, String> {
    let host_port = base.strip_prefix("http://").unwrap_or(base);
    let mut stream = TcpStream::connect(host_port)
        .await
        .map_err(|e| format!("connect {host_port} failed: {e}"))?;
    stream
        .write_all(raw_req)
        .await
        .map_err(|e| format!("write failed: {e}"))?;
    stream.flush().await.map_err(|e| format!("flush failed: {e}"))?;
    let mut buf = Vec::new();
    stream
        .read_to_end(&mut buf)
        .await
        .map_err(|e| format!("read failed: {e}"))?;
    Ok(String::from_utf8_lossy(&buf).to_string())
}

fn gate_format_and_security(tmp: &PathBuf) -> Result<String, String> {
    let gguf_path = tmp.join("valid.gguf");
    std::fs::write(&gguf_path, synthetic_gguf_bytes("EvalModel")).map_err(|e| e.to_string())?;
    let meta = inspect_model_file(&gguf_path).map_err(|e| e.to_string())?;
    if meta.quantization != "Q8_0" || meta.n_layers != 2 {
        return Err(format!("unexpected GGUF metadata: {meta:?}"));
    }

    // Malformed magic
    let bad = tmp.join("bad.gguf");
    std::fs::write(&bad, b"JUNK12345678").map_err(|e| e.to_string())?;
    if !matches!(inspect_model_file(&bad), Err(DropInferError::MalformedGguf(_))) {
        return Err("failed to reject invalid GGUF magic".into());
    }

    // Safetensors OOM header bomb
    let bomb = tmp.join("bomb.safetensors");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&u64::MAX.to_le_bytes());
    bytes.extend_from_slice(b"{}");
    std::fs::write(&bomb, &bytes).map_err(|e| e.to_string())?;
    if !matches!(
        inspect_model_file(&bomb),
        Err(DropInferError::MalformedSafetensors(_))
    ) {
        return Err("failed to reject safetensors OOM header bomb".into());
    }

    // Path traversal rejection
    for evil in ["../../etc/passwd", "..\\evil.gguf", ".hidden.gguf", "a/b.gguf"] {
        if sanitize_model_filename(evil).is_ok() {
            return Err(format!("unsafe filename '{evil}' was not rejected"));
        }
    }
    Ok("GGUF/Safetensors parsing + OOM bombs + path traversal guards verified".into())
}

fn gate_solver_invariants() -> Result<String, String> {
    let gib = 1024 * 1024 * 1024u64;
    let st_16gb = ModelMetadata {
        format: ModelFormat::Safetensors,
        name: "8B-BF16".into(),
        architecture: "llama".into(),
        quantization: "BF16".into(),
        is_quantized: false,
        is_multimodal: true,
        is_vision_projector: false,
        parameter_count: 8_000_000_000,
        weight_bytes: 16 * gib,
        file_bytes: 16 * gib,
        tensor_count: 291,
        n_layers: 32,
        hidden_size: 4096,
        n_heads: 32,
        n_kv_heads: 8,
        context_length: 8192,
        vocab_size: 128256,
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

    let hw_8gb_gpu = HardwareProfile {
        os: "linux".into(),
        arch: "x86_64".into(),
        cpu_logical_cores: 16,
        cpu_isa_features: vec!["avx2".into()],
        total_ram_bytes: 32 * gib,
        available_ram_bytes: 28 * gib,
        gpus: vec![GpuDevice {
            index: 0,
            name: "RTX 4070 8GB".into(),
            backend: GpuBackend::Cuda,
            total_vram_bytes: 8 * gib,
            free_vram_bytes: 8 * gib,
        }],
    };

    let inf_plan = solve_auto_config(&st_16gb, &hw_8gb_gpu);
    if inf_plan.fit_verdict != FitVerdict::RequiresIsqQuantization {
        return Err(format!("expected ISQ verdict, got {:?}", inf_plan.fit_verdict));
    }
    if inf_plan.memory_breakdown.total_estimated_bytes > 8 * gib {
        return Err("inference solver exceeded 8 GiB VRAM budget".into());
    }

    let ds = DatasetSummary {
        id: "ds".into(),
        filename: "train.jsonl".into(),
        path: PathBuf::from("train.jsonl"),
        file_bytes: 1024,
        schema: DatasetSchema::Alpaca,
        total_rows: 100,
        valid_rows: 100,
        malformed_rows: 0,
        min_tokens: 16,
        p50_tokens: 128,
        p95_tokens: 512,
        max_tokens: 768,
        total_tokens: 12800,
        preview: Vec::new(),
    };
    let ft_plan = solve_finetune_plan(&st_16gb, &hw_8gb_gpu, &ds);
    if ft_plan.method != FineTuneMethod::QLoraNf4
        || ft_plan.fit_verdict != FineTuneFitVerdict::FitsGpuQLora
    {
        return Err(format!("expected QLoRA fit, got {:?}", ft_plan));
    }
    if ft_plan.memory_breakdown.total_estimated_bytes > 8 * gib {
        return Err("fine-tune solver exceeded 8 GiB VRAM budget".into());
    }

    Ok("Inference ISQ + QLoRA memory budget invariants strictly satisfied".into())
}

fn gate_tokenizer_fidelity(tmp: &PathBuf) -> Result<String, String> {
    let gguf_path = tmp.join("valid.gguf");
    let meta = inspect_model_file(&gguf_path).map_err(|e| e.to_string())?;
    let tok = TokenizerEngine::from_model(&gguf_path, &meta);

    let samples = [
        "dropinfer production ready!",
        "fn main() { println!(\"🦀 Rust\"); }",
        "Multi-lingual UTF-8: नमस्ते • مرحبا • こんにちは",
    ];
    for s in samples {
        let ids = tok.encode(s);
        let decoded = tok.decode(&ids);
        if decoded != s {
            return Err(format!("lossy roundtrip: '{s}' -> '{decoded}'"));
        }
    }

    let rendered = tok.render_chat(&[("user".into(), "ping".into())]);
    if !rendered.contains("ping") {
        return Err("chat template rendering dropped user message".into());
    }
    Ok("Lossless UTF-8/emoji/code tokenization roundtrip + chat template verified".into())
}

async fn gate_lora_training_and_delta(tmp: &PathBuf) -> Result<String, String> {
    let gguf_path = tmp.join("valid.gguf");
    let meta = inspect_model_file(&gguf_path).map_err(|e| e.to_string())?;
    let tok = TokenizerEngine::from_model(&gguf_path, &meta);
    let hw = HardwareProfile::detect();

    let ds_path = tmp.join("eval_ds.jsonl");
    std::fs::write(
        &ds_path,
        "{\"instruction\":\"greet\",\"input\":\"\",\"output\":\"dropinfer production ready\"}\n\
         {\"instruction\":\"status\",\"input\":\"\",\"output\":\"production ready\"}",
    )
    .map_err(|e| e.to_string())?;
    let (summary, samples) =
        dropinfer_core::inspect_and_load_dataset("eval".into(), &ds_path, &tok)
            .map_err(|e| e.to_string())?;
    let mut plan = solve_finetune_plan(&meta, &hw, &summary);
    plan.epochs = 10;

    let (tx, mut rx) = mpsc::channel::<TrainingProgressEvent>(64);
    let out_dir = tmp.join("eval_adapters");
    let weights = train_lora_adapter(
        "eval-lora".into(),
        "valid".into(),
        samples,
        tok,
        plan,
        &out_dir,
        Some(tx),
    )
    .await
    .map_err(|e| e.to_string())?;

    let mut losses = Vec::new();
    while let Some(ev) = rx.recv().await {
        if !ev.loss.is_finite() || !ev.grad_norm.is_finite() {
            return Err("non-finite loss or gradient detected during LoRA training".into());
        }
        losses.push(ev.loss);
    }
    if losses.len() < 2 || losses.last().unwrap() >= losses.first().unwrap() {
        return Err(format!("loss did not strictly decrease: {losses:?}"));
    }
    if weights.a_matrix.iter().any(|v| !v.is_finite())
        || weights.b_matrix.iter().any(|v| !v.is_finite())
    {
        return Err("non-finite LoRA weights persisted".into());
    }

    Ok(format!(
        "LoRA loss converged ({:.6} -> {:.6}) with finite weights",
        losses.first().unwrap(),
        losses.last().unwrap()
    ))
}

async fn gate_live_e2e_folder_drop_and_api(tmp: &PathBuf) -> Result<String, String> {
    let models_dir = tmp.join("live_models");
    let datasets_dir = tmp.join("live_datasets");
    let adapters_dir = tmp.join("live_adapters");
    std::fs::create_dir_all(&models_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&datasets_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&adapters_dir).map_err(|e| e.to_string())?;

    let state = Arc::new(AppState {
        models_dir: models_dir.clone(),
        datasets_dir: datasets_dir.clone(),
        adapters_dir,
        hardware: HardwareProfile::detect(),
        registry: Arc::new(ModelRegistry::new()),
        backend: Arc::new(HybridBackend::new()),
        tokenizers: RwLock::new(HashMap::new()),
        datasets: RwLock::new(HashMap::new()),
        finetune_jobs: RwLock::new(HashMap::new()),
        metrics: Arc::new(TelemetryMetrics::default()),
        shutting_down: AtomicBool::new(false),
    });

    let m_watch = tokio::spawn(run_models_watcher(state.clone()));
    let d_watch = tokio::spawn(run_datasets_watcher(state.clone()));

    let app = build_router(state.clone(), 64 * 1024 * 1024);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| e.to_string())?;
    let base = format!("http://{}", listener.local_addr().unwrap());
    let srv_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Drop model & dataset directly into watched directories (zero-click folder drop)
    std::fs::write(models_dir.join("auto-drop.gguf"), synthetic_gguf_bytes("AutoDrop"))
        .map_err(|e| e.to_string())?;
    std::fs::write(
        datasets_dir.join("auto-sft.jsonl"),
        "{\"instruction\":\"Test\",\"input\":\"\",\"output\":\"dropinfer production ready\"}\n\
         {\"instruction\":\"Check\",\"input\":\"\",\"output\":\"production ready\"}",
    )
    .map_err(|e| e.to_string())?;

    // Wait up to 6s for 2-tick stability watchers to ingest both
    let mut ready = false;
    for _ in 0..30 {
        let m_resp = http_call(
            &base,
            b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await?;
        let d_resp = http_call(
            &base,
            b"GET /api/datasets HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await?;
        if m_resp.contains("\"id\":\"auto-drop\"")
            && m_resp.contains("\"state\":\"ready\"")
            && d_resp.contains("\"id\":\"auto-sft\"")
        {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    if !ready {
        return Err("watched folder auto-ingestion timed out".into());
    }

    // Check base embedding
    let emb_req_body =
        serde_json::json!({"model":"auto-drop","input":"dropinfer production"}).to_string();
    let emb_req = format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        emb_req_body.len(),
        emb_req_body
    );
    let emb_resp = http_call(&base, emb_req.as_bytes()).await?;
    let emb_json: serde_json::Value =
        serde_json::from_str(emb_resp.split("\r\n\r\n").nth(1).unwrap_or("{}"))
            .map_err(|e| e.to_string())?;
    let base_vec: Vec<f64> = emb_json["data"][0]["embedding"]
        .as_array()
        .ok_or("missing base embedding")?
        .iter()
        .filter_map(|v| v.as_f64())
        .collect();

    // Fine-tune on dropped dataset & hot-deploy
    let ft_body = serde_json::json!({
        "model_id": "auto-drop",
        "dataset_id": "auto-sft",
        "output_name": "auto-drop-ft",
        "epochs": 10,
        "lora_rank": 4
    })
    .to_string();
    let ft_req = format!(
        "POST /api/finetune/jobs HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        ft_body.len(),
        ft_body
    );
    let ft_resp = http_call(&base, ft_req.as_bytes()).await?;
    let ft_json: serde_json::Value =
        serde_json::from_str(ft_resp.split("\r\n\r\n").nth(1).unwrap_or("{}"))
            .map_err(|e| e.to_string())?;
    let job_id = ft_json["job_id"]
        .as_str()
        .ok_or("missing job_id")?
        .to_string();

    let mut ft_done = false;
    for _ in 0..50 {
        let p_req = format!(
            "GET /api/finetune/jobs/{job_id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        );
        let p_resp = http_call(&base, p_req.as_bytes()).await?;
        if p_resp.contains("\"status\":\"completed\"") {
            ft_done = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    if !ft_done {
        return Err("fine-tune job did not finish".into());
    }

    let dep_req = format!(
        "POST /api/finetune/jobs/{job_id}/deploy HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    let dep_resp = http_call(&base, dep_req.as_bytes()).await?;
    if !dep_resp.contains("200 OK") {
        return Err(format!("deploy failed: {dep_resp}"));
    }

    // Verify deployed LoRA adapter measurably shifts embedding vector
    let emb_ft_body =
        serde_json::json!({"model":"auto-drop-ft","input":"dropinfer production"}).to_string();
    let emb_ft_req = format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        emb_ft_body.len(),
        emb_ft_body
    );
    let emb_ft_resp = http_call(&base, emb_ft_req.as_bytes()).await?;
    let emb_ft_json: serde_json::Value =
        serde_json::from_str(emb_ft_resp.split("\r\n\r\n").nth(1).unwrap_or("{}"))
            .map_err(|e| e.to_string())?;
    let ft_vec: Vec<f64> = emb_ft_json["data"][0]["embedding"]
        .as_array()
        .ok_or("missing ft embedding")?
        .iter()
        .filter_map(|v| v.as_f64())
        .collect();

    let l2_diff: f64 = base_vec
        .iter()
        .zip(ft_vec.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    if l2_diff <= 1e-4 {
        return Err(format!(
            "LoRA adapter produced negligible embedding shift (L2={l2_diff})"
        ));
    }

    // Verify 429 concurrency backpressure when leases are exhausted
    let mut held_leases = Vec::new();
    for _ in 0..8 {
        match state.registry.acquire_lease("auto-drop-ft").await {
            Ok(lease) => held_leases.push(lease),
            Err(DropInferError::Overloaded) => break,
            Err(e) => return Err(format!("unexpected lease error: {e}")),
        }
    }
    let chat_429_body = serde_json::json!({
        "model": "auto-drop-ft",
        "stream": false,
        "messages": [{"role": "user", "content": "hi"}]
    })
    .to_string();
    let chat_429_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        chat_429_body.len(),
        chat_429_body
    );
    let resp_429 = http_call(&base, chat_429_req.as_bytes()).await?;
    if !resp_429.contains("429 Too Many Requests") || !resp_429.to_ascii_lowercase().contains("retry-after") {
        return Err(format!("expected 429 + Retry-After under saturation, got: {resp_429}"));
    }
    drop(held_leases);

    // Check /healthz, /readyz, /metrics
    let hz = http_call(&base, b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await?;
    let rz = http_call(&base, b"GET /readyz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await?;
    let mx = http_call(&base, b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await?;
    if !hz.contains("200 OK")
        || !rz.contains("200 OK")
        || !mx.contains("dropinfer_requests_rejected_429_total 1")
    {
        return Err(format!("health/metrics mismatch: hz={hz}, rz={rz}, mx={mx}"));
    }

    state.shutting_down.store(true, Ordering::SeqCst);
    m_watch.abort();
    d_watch.abort();
    srv_handle.abort();

    Ok(format!(
        "Folder drop, LoRA training, hot-deploy (embedding delta L2={l2_diff:.4}), 429 backpressure, and telemetry all verified"
    ))
}

/// Execute the full strict adversarial & E2E evaluation suite.
pub async fn run_strict_evaluator() -> EvalScorecard {
    let t_total = Instant::now();
    let tmp = std::env::temp_dir().join(format!("dropinfer_eval_{}", Uuid::new_v4()));
    let _ = std::fs::create_dir_all(&tmp);

    let mut gates = Vec::new();

    let run_sync = |name: &str, f: Box<dyn FnOnce() -> Result<String, String>>| -> GateResult {
        let t = Instant::now();
        match f() {
            Ok(detail) => GateResult {
                gate: name.to_string(),
                passed: true,
                duration_ms: t.elapsed().as_secs_f64() * 1000.0,
                detail,
            },
            Err(detail) => GateResult {
                gate: name.to_string(),
                passed: false,
                duration_ms: t.elapsed().as_secs_f64() * 1000.0,
                detail,
            },
        }
    };

    let tmp1 = tmp.clone();
    gates.push(run_sync(
        "1_format_and_security",
        Box::new(move || gate_format_and_security(&tmp1)),
    ));
    gates.push(run_sync(
        "2_solver_invariants",
        Box::new(gate_solver_invariants),
    ));
    let tmp3 = tmp.clone();
    gates.push(run_sync(
        "3_tokenizer_fidelity",
        Box::new(move || gate_tokenizer_fidelity(&tmp3)),
    ));

    let t4 = Instant::now();
    gates.push(match gate_lora_training_and_delta(&tmp).await {
        Ok(detail) => GateResult {
            gate: "4_lora_training_and_delta".into(),
            passed: true,
            duration_ms: t4.elapsed().as_secs_f64() * 1000.0,
            detail,
        },
        Err(detail) => GateResult {
            gate: "4_lora_training_and_delta".into(),
            passed: false,
            duration_ms: t4.elapsed().as_secs_f64() * 1000.0,
            detail,
        },
    });

    let t5 = Instant::now();
    gates.push(match gate_live_e2e_folder_drop_and_api(&tmp).await {
        Ok(detail) => GateResult {
            gate: "5_live_e2e_folder_drop_and_backpressure".into(),
            passed: true,
            duration_ms: t5.elapsed().as_secs_f64() * 1000.0,
            detail,
        },
        Err(detail) => GateResult {
            gate: "5_live_e2e_folder_drop_and_backpressure".into(),
            passed: false,
            duration_ms: t5.elapsed().as_secs_f64() * 1000.0,
            detail,
        },
    });

    let _ = std::fs::remove_dir_all(&tmp);

    let gates_total = gates.len();
    let gates_passed = gates.iter().filter(|g| g.passed).count();
    EvalScorecard {
        overall_passed: gates_passed == gates_total,
        gates_passed,
        gates_total,
        total_duration_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        gates,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn strict_evaluator_passes_all_gates() {
        let scorecard = run_strict_evaluator().await;
        assert!(
            scorecard.overall_passed,
            "strict evaluator failed: {}",
            serde_json::to_string_pretty(&scorecard).unwrap()
        );
    }
}
