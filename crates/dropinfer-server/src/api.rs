use axum::{
    extract::{DefaultBodyLimit, Multipart, Path as AxumPath, State},
    http::{header, HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        Html, IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::AsyncWriteExt;
use tokio::sync::{mpsc, RwLock};
use tokio_stream::wrappers::ReceiverStream;
use tower_http::cors::CorsLayer;
use uuid::Uuid;

use dropinfer_core::{
    inspect_and_load_dataset, model_id_from_path, sanitize_model_filename, solve_finetune_plan,
    DropInferError, ModelEntry, ModelFormat, ModelMetadata, ModelState, TokenizerEngine,
};
use dropinfer_engine::{
    train_lora_adapter, ChatCompletionChoice, ChatCompletionRequest, ChatCompletionResponse,
    ChatResponseMessage, EngineError, EngineResult, TokenChunk, TrainingProgressEvent, UsageStats,
};

use crate::pipeline::{
    ingest_model_file, AppState, FineTuneJobRecord, FineTuneJobStatus, StoredDataset,
};
use crate::ui::CONSOLE_HTML;

pub fn build_router(state: Arc<AppState>, max_upload_bytes: usize) -> Router {
    Router::new()
        .route("/", get(serve_ui))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics))
        .route("/api/hardware", get(get_hardware))
        .route("/api/models", get(list_models_api))
        .route(
            "/api/models/upload",
            post(upload_model).layer(DefaultBodyLimit::max(max_upload_bytes)),
        )
        .route("/api/models/pull", post(pull_model))
        .route("/api/models/:id", delete(delete_model))
        .route("/api/datasets", get(list_datasets_api))
        .route(
            "/api/datasets/upload",
            post(upload_dataset).layer(DefaultBodyLimit::max(max_upload_bytes)),
        )
        .route("/api/finetune/plan", post(preview_finetune_plan))
        .route("/api/finetune/jobs", get(list_finetune_jobs).post(start_finetune_job))
        .route("/api/finetune/jobs/:id", get(get_finetune_job))
        .route("/api/finetune/jobs/:id/deploy", post(deploy_finetune_adapter))
        .route("/v1/models", get(openai_list_models))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/v1/tokenize", post(tokenize_endpoint))
        .route("/v1/detokenize", post(detokenize_endpoint))
        .route("/v1/embeddings", post(embeddings_endpoint))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn serve_ui() -> Html<&'static str> {
    Html(CONSOLE_HTML)
}

async fn healthz() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "status": "ok" })))
}

async fn readyz(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    if state.shutting_down.load(Ordering::Relaxed) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "draining" })),
        );
    }
    let ready = state.registry.ready_count().await;
    (
        StatusCode::OK,
        Json(json!({ "status": "ready", "models_ready": ready })),
    )
}

async fn metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let models = state.registry.list().await;
    let active_reqs: usize = models.iter().map(|m| m.active_requests).sum();
    let body = format!(
        "# HELP dropinfer_requests_total Total inference requests received.\n\
         # TYPE dropinfer_requests_total counter\n\
         dropinfer_requests_total {}\n\
         # HELP dropinfer_requests_failed_total Total failed inference requests.\n\
         # TYPE dropinfer_requests_failed_total counter\n\
         dropinfer_requests_failed_total {}\n\
         # HELP dropinfer_requests_rejected_429_total Requests rejected by admission control.\n\
         # TYPE dropinfer_requests_rejected_429_total counter\n\
         dropinfer_requests_rejected_429_total {}\n\
         # HELP dropinfer_tokens_generated_total Total generated tokens emitted.\n\
         # TYPE dropinfer_tokens_generated_total counter\n\
         dropinfer_tokens_generated_total {}\n\
         # HELP dropinfer_upload_bytes_total Total uploaded model bytes.\n\
         # TYPE dropinfer_upload_bytes_total counter\n\
         dropinfer_upload_bytes_total {}\n\
         # HELP dropinfer_models_loaded Currently registered models.\n\
         # TYPE dropinfer_models_loaded gauge\n\
         dropinfer_models_loaded {}\n\
         # HELP dropinfer_active_requests Active in-flight inference requests.\n\
         # TYPE dropinfer_active_requests gauge\n\
         dropinfer_active_requests {}\n",
        state.metrics.requests_total.load(Ordering::Relaxed),
        state.metrics.requests_failed_total.load(Ordering::Relaxed),
        state
            .metrics
            .requests_rejected_429_total
            .load(Ordering::Relaxed),
        state.metrics.tokens_generated_total.load(Ordering::Relaxed),
        state.metrics.upload_bytes_total.load(Ordering::Relaxed),
        models.len(),
        active_reqs,
    );
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        body,
    )
}

async fn get_hardware(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.hardware.clone())
}

async fn list_models_api(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let models = state.registry.list().await;
    Json(models)
}

async fn delete_model(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> impl IntoResponse {
    if state.registry.remove(&id).await.is_some() {
        let _ = state.backend.unload_model(&id).await;
        (StatusCode::OK, Json(json!({ "deleted": id }))).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("model '{id}' not found") })),
        )
            .into_response()
    }
}

async fn upload_model(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> impl IntoResponse {
    tokio::fs::create_dir_all(&state.models_dir)
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
        })
        .ok();

    let mut model_paths = Vec::new();
    let mut companion_names = Vec::new();

    while let Ok(Some(mut field)) = multipart.next_field().await {
        let field_name = field.name().unwrap_or("");
        if field_name != "file" && field_name != "files" && field.file_name().is_none() {
            continue;
        }
        let raw_name = field.file_name().unwrap_or("uploaded.gguf").to_string();
        let safe_name = match sanitize_model_filename(&raw_name) {
            Ok(n) => n,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": e.to_string() })),
                )
                    .into_response();
            }
        };

        let temp_path = state
            .models_dir
            .join(format!(".upload_{}.part", Uuid::new_v4()));
        let final_path = state.models_dir.join(&safe_name);

        let mut file = match tokio::fs::File::create(&temp_path).await {
            Ok(f) => f,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("failed to stage upload: {e}") })),
                )
                    .into_response();
            }
        };

        while let Ok(Some(chunk)) = field.chunk().await {
            if let Err(e) = file.write_all(&chunk).await {
                let _ = tokio::fs::remove_file(&temp_path).await;
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("failed writing upload chunk: {e}") })),
                )
                    .into_response();
            }
            state
                .metrics
                .upload_bytes_total
                .fetch_add(chunk.len() as u64, Ordering::Relaxed);
        }

        if let Err(e) = file.flush().await {
            let _ = tokio::fs::remove_file(&temp_path).await;
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed flushing upload: {e}") })),
            )
                .into_response();
        }
        drop(file);

        if let Err(e) = tokio::fs::rename(&temp_path, &final_path).await {
            let _ = tokio::fs::remove_file(&temp_path).await;
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed finalizing upload: {e}") })),
            )
                .into_response();
        }

        let lower = safe_name.to_ascii_lowercase();
        if lower.ends_with(".gguf") || lower.ends_with(".safetensors") {
            model_paths.push(final_path);
        } else {
            companion_names.push(safe_name);
        }
    }

    if model_paths.is_empty() && companion_names.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "missing multipart 'file' field" })),
        )
            .into_response();
    }

    // Sort so .safetensors/.gguf files ingest after companion JSON files are already on disk.
    if model_paths.is_empty() {
        return (
            StatusCode::CREATED,
            Json(json!({
                "status": "companions_saved",
                "companion_files": companion_names,
            })),
        )
            .into_response();
    }

    let mut records = Vec::with_capacity(model_paths.len());
    for path in model_paths {
        match ingest_model_file(state.clone(), path).await {
            Ok(rec) => records.push(rec),
            Err(err) => {
                return (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({ "error": err })),
                )
                    .into_response();
            }
        }
    }

    if records.len() == 1 {
        (StatusCode::CREATED, Json(records.into_iter().next().unwrap())).into_response()
    } else {
        (
            StatusCode::CREATED,
            Json(json!({
                "uploaded": records,
                "companion_files": companion_names,
            })),
        )
            .into_response()
    }
}

#[derive(Deserialize)]
struct PullModelRequest {
    url: String,
    filename: Option<String>,
}

async fn pull_model(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PullModelRequest>,
) -> Response {
    let url = req.url.trim();
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "url must start with http:// or https://" })),
        )
            .into_response();
    }

    let inferred_name = req
        .filename
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            url.split('?')
                .next()
                .unwrap_or(url)
                .rsplit('/')
                .next()
                .unwrap_or("pulled-model.gguf")
                .to_string()
        });
    let safe_name = match sanitize_model_filename(&inferred_name) {
        Ok(n) => n,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response();
        }
    };
    let lower = safe_name.to_ascii_lowercase();
    if !(lower.ends_with(".gguf") || lower.ends_with(".safetensors")) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "pulled file must end with .gguf or .safetensors" })),
        )
            .into_response();
    }

    let _ = tokio::fs::create_dir_all(&state.models_dir).await;
    let temp_path = state
        .models_dir
        .join(format!(".pull_{}.part", Uuid::new_v4()));
    let final_path = state.models_dir.join(&safe_name);

    let output = tokio::process::Command::new("curl")
        .args(["-fsSL", "--max-time", "1800", "-o"])
        .arg(&temp_path)
        .arg(url)
        .output()
        .await;

    match output {
        Ok(out) if out.status.success() => {
            if let Ok(meta) = tokio::fs::metadata(&temp_path).await {
                state
                    .metrics
                    .upload_bytes_total
                    .fetch_add(meta.len(), Ordering::Relaxed);
            }
            if let Err(e) = tokio::fs::rename(&temp_path, &final_path).await {
                let _ = tokio::fs::remove_file(&temp_path).await;
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("failed moving downloaded file: {e}") })),
                )
                    .into_response();
            }
            match ingest_model_file(state, final_path).await {
                Ok(record) => (StatusCode::CREATED, Json(record)).into_response(),
                Err(err) => (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({ "error": err })),
                )
                    .into_response(),
            }
        }
        Ok(out) => {
            let _ = tokio::fs::remove_file(&temp_path).await;
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("download failed: {stderr}") })),
            )
                .into_response()
        }
        Err(e) => {
            let _ = tokio::fs::remove_file(&temp_path).await;
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed spawning curl downloader: {e}") })),
            )
                .into_response()
        }
    }
}

async fn openai_list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let models = state.registry.list().await;
    let data: Vec<_> = models
        .into_iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "created": m.created_at,
                "owned_by": "dropinfer",
                "dropinfer": {
                    "state": m.state,
                    "format": m.metadata.format,
                    "quantization": m.metadata.quantization,
                    "multimodal": m.metadata.is_multimodal,
                    "fit_verdict": m.plan.fit_verdict,
                    "recommended_ctx_len": m.plan.recommended_ctx_len,
                }
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

fn map_acquire_error(err: DropInferError, state: &AppState) -> Response {
    match err {
        DropInferError::ModelNotFound(id) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": { "message": format!("model '{id}' not found"), "type": "invalid_request_error" } })),
        )
            .into_response(),
        DropInferError::Overloaded => {
            state
                .metrics
                .requests_rejected_429_total
                .fetch_add(1, Ordering::Relaxed);
            let mut headers = HeaderMap::new();
            headers.insert(header::RETRY_AFTER, "1".parse().unwrap());
            (
                StatusCode::TOO_MANY_REQUESTS,
                headers,
                Json(json!({ "error": { "message": "model concurrency slots saturated; retry shortly", "type": "rate_limit_error" } })),
            )
                .into_response()
        }
        other => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": { "message": other.to_string(), "type": "server_error" } })),
        )
            .into_response(),
    }
}

async fn openai_chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    if state.shutting_down.load(Ordering::Relaxed) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": { "message": "server is draining", "type": "server_error" } })),
        )
            .into_response();
    }

    let (_entry, lease) = match state.registry.acquire_lease(&req.model).await {
        Ok(pair) => pair,
        Err(err) => {
            state.metrics.requests_failed_total.fetch_add(1, Ordering::Relaxed);
            return map_acquire_error(err, &state);
        }
    };

    let completion_id = format!("chatcmpl-{}", Uuid::new_v4());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let model_name = req.model.clone();

    let (tx, mut rx) = mpsc::channel::<EngineResult<TokenChunk>>(32);
    let backend = state.backend.clone();
    let metrics = state.metrics.clone();

    if req.stream {
        tokio::spawn(async move {
            let _lease = lease; // Keep semaphore permit & active_requests held for stream lifetime.
            if let Err(err) = backend.generate_stream(&model_name, req, tx.clone()).await {
                metrics.requests_failed_total.fetch_add(1, Ordering::Relaxed);
                let _ = tx.send(Err(err)).await;
            }
        });

        let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(32);
        let model_for_sse = _entry.id.clone();
        let metrics_sse = state.metrics.clone();

        tokio::spawn(async move {
            while let Some(item) = rx.recv().await {
                match item {
                    Ok(chunk) => {
                        metrics_sse
                            .tokens_generated_total
                            .fetch_add(1, Ordering::Relaxed);
                        let payload = json!({
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_for_sse,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": chunk.content },
                                "finish_reason": chunk.finish_reason,
                            }]
                        });
                        if sse_tx
                            .send(Ok(Event::default().data(payload.to_string())))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    Err(err) => {
                        let payload = json!({ "error": { "message": err.to_string() } });
                        let _ = sse_tx
                            .send(Ok(Event::default().data(payload.to_string())))
                            .await;
                        break;
                    }
                }
            }
            let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
        });

        let stream = ReceiverStream::new(sse_rx);
        Sse::new(stream)
            .keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_secs(15))
                    .text("keep-alive"),
            )
            .into_response()
    } else {
        let gen_res = backend.generate_stream(&model_name, req, tx).await;
        drop(lease);
        if let Err(err) = gen_res {
            state.metrics.requests_failed_total.fetch_add(1, Ordering::Relaxed);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": { "message": err.to_string(), "type": "server_error" } })),
            )
                .into_response();
        }

        let mut full_content = String::new();
        let mut prompt_tokens = 0u32;
        let mut completion_tokens = 0u32;
        let mut finish_reason = "stop".to_string();

        while let Some(item) = rx.recv().await {
            match item {
                Ok(chunk) => {
                    full_content.push_str(&chunk.content);
                    prompt_tokens = chunk.prompt_tokens;
                    completion_tokens = chunk.completion_tokens;
                    if let Some(fr) = chunk.finish_reason {
                        finish_reason = fr;
                    }
                }
                Err(EngineError::ExecutionFailed(msg)) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({ "error": { "message": msg } })),
                    )
                        .into_response();
                }
                Err(err) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({ "error": { "message": err.to_string() } })),
                    )
                        .into_response();
                }
            }
        }

        state
            .metrics
            .tokens_generated_total
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);

        let resp = ChatCompletionResponse {
            id: completion_id,
            object: "chat.completion".to_string(),
            created,
            model: _entry.id.clone(),
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatResponseMessage {
                    role: "assistant".to_string(),
                    content: full_content,
                },
                finish_reason,
            }],
            usage: UsageStats {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
        };
        (StatusCode::OK, Json(resp)).into_response()
    }
}

#[derive(Deserialize)]
struct TokenizeRequest {
    model: String,
    text: Option<String>,
    messages: Option<Vec<dropinfer_engine::ChatMessage>>,
}

#[derive(Deserialize)]
struct DetokenizeRequest {
    model: String,
    tokens: Vec<u32>,
}

#[derive(Deserialize)]
struct EmbeddingsRequest {
    model: String,
    input: String,
}

#[derive(Deserialize)]
struct FineTunePlanRequest {
    model_id: String,
    dataset_id: String,
}

#[derive(Deserialize)]
struct StartFineTuneRequest {
    model_id: String,
    dataset_id: String,
    output_name: Option<String>,
    epochs: Option<u32>,
    lora_rank: Option<u32>,
}

async fn resolve_tokenizer_for_model(state: &AppState, model_id: &str) -> Arc<TokenizerEngine> {
    if let Some(tok) = state.tokenizers.read().await.get(model_id) {
        return tok.clone();
    }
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

async fn tokenize_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TokenizeRequest>,
) -> Response {
    let Some(entry) = state.registry.get(&req.model).await else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("model '{}' not found", req.model) })),
        )
            .into_response();
    };
    let tok = resolve_tokenizer_for_model(&state, &req.model).await;
    let rendered = if let Some(msgs) = req.messages {
        let pairs: Vec<(String, String)> = msgs
            .into_iter()
            .map(|m| (m.role, m.content.as_text()))
            .collect();
        tok.render_chat(&pairs)
    } else {
        req.text.unwrap_or_default()
    };

    let infos = tok.tokenize_with_strings(&rendered);
    let ids: Vec<u32> = infos.iter().map(|t| t.id).collect();
    let count = ids.len();
    let ctx_len = entry.plan.recommended_ctx_len.max(1) as f64;
    let usage_pct = ((count as f64 / ctx_len) * 100.0 * 100.0).round() / 100.0;

    (
        StatusCode::OK,
        Json(json!({
            "model": req.model,
            "tokenizer_source": tok.source,
            "chat_style": tok.chat_style,
            "vocab_size": tok.vocab_size(),
            "count": count,
            "context_length": entry.plan.recommended_ctx_len,
            "context_usage_pct": usage_pct,
            "rendered_prompt": rendered,
            "token_ids": ids,
            "tokens": infos,
        })),
    )
        .into_response()
}

async fn detokenize_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DetokenizeRequest>,
) -> Response {
    if state.registry.get(&req.model).await.is_none() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("model '{}' not found", req.model) })),
        )
            .into_response();
    }
    let tok = resolve_tokenizer_for_model(&state, &req.model).await;
    let text = tok.decode(&req.tokens);
    (StatusCode::OK, Json(json!({ "model": req.model, "text": text }))).into_response()
}

async fn embeddings_endpoint(
    State(state): State<Arc<AppState>>,
    Json(req): Json<EmbeddingsRequest>,
) -> Response {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    let (_entry, lease) = match state.registry.acquire_lease(&req.model).await {
        Ok(pair) => pair,
        Err(err) => {
            state.metrics.requests_failed_total.fetch_add(1, Ordering::Relaxed);
            return map_acquire_error(err, &state);
        }
    };
    let tok = resolve_tokenizer_for_model(&state, &req.model).await;
    let prompt_tokens = tok.encode(&req.input).len() as u32;

    let res = state.backend.compute_embedding(&req.model, &req.input).await;
    drop(lease);

    match res {
        Ok(embedding) => (
            StatusCode::OK,
            Json(json!({
                "object": "list",
                "data": [{
                    "object": "embedding",
                    "index": 0,
                    "embedding": embedding,
                }],
                "model": req.model,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "total_tokens": prompt_tokens,
                }
            })),
        )
            .into_response(),
        Err(err) => {
            state.metrics.requests_failed_total.fetch_add(1, Ordering::Relaxed);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": err.to_string() })),
            )
                .into_response()
        }
    }
}

async fn list_datasets_api(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let map = state.datasets.read().await;
    let mut list: Vec<_> = map.values().map(|d| d.summary.clone()).collect();
    list.sort_by(|a, b| a.id.cmp(&b.id));
    Json(list)
}

async fn upload_dataset(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> impl IntoResponse {
    let _ = tokio::fs::create_dir_all(&state.datasets_dir).await;
    let mut uploaded_path = None;
    let mut target_model: Option<String> = None;

    while let Ok(Some(mut field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        if name == "model_id" {
            if let Ok(txt) = field.text().await {
                if !txt.trim().is_empty() {
                    target_model = Some(txt.trim().to_string());
                }
            }
            continue;
        }
        if name != "file" && field.file_name().is_none() {
            continue;
        }

        let raw_name = field.file_name().unwrap_or("dataset.jsonl").to_string();
        let safe_name = match sanitize_model_filename(&raw_name) {
            Ok(n) => n,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": e.to_string() })),
                )
                    .into_response();
            }
        };

        let temp_path = state
            .datasets_dir
            .join(format!(".ds_{}.part", Uuid::new_v4()));
        let final_path = state.datasets_dir.join(&safe_name);
        let Ok(mut file) = tokio::fs::File::create(&temp_path).await else {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": "failed creating staged dataset file" })),
            )
                .into_response();
        };

        while let Ok(Some(chunk)) = field.chunk().await {
            if file.write_all(&chunk).await.is_err() {
                let _ = tokio::fs::remove_file(&temp_path).await;
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": "failed writing dataset chunk" })),
                )
                    .into_response();
            }
            state
                .metrics
                .upload_bytes_total
                .fetch_add(chunk.len() as u64, Ordering::Relaxed);
        }
        let _ = file.flush().await;
        drop(file);
        if tokio::fs::rename(&temp_path, &final_path).await.is_err() {
            let _ = tokio::fs::remove_file(&temp_path).await;
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": "failed finalizing dataset file" })),
            )
                .into_response();
        }
        uploaded_path = Some(final_path);
    }

    let Some(final_path) = uploaded_path else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "missing multipart 'file' field" })),
        )
            .into_response();
    };

    let ds_id = model_id_from_path(&final_path);
    let tok = resolve_tokenizer_for_model(
        &state,
        target_model.as_deref().unwrap_or(""),
    )
    .await;

    let ds_id_clone = ds_id.clone();
    let path_clone = final_path.clone();
    let parsed = tokio::task::spawn_blocking(move || {
        inspect_and_load_dataset(ds_id_clone, &path_clone, &tok)
    })
    .await;

    match parsed {
        Ok(Ok((summary, samples))) => {
            state
                .datasets
                .write()
                .await
                .insert(ds_id, StoredDataset { summary: summary.clone(), samples });
            (StatusCode::CREATED, Json(summary)).into_response()
        }
        Ok(Err(err)) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn preview_finetune_plan(
    State(state): State<Arc<AppState>>,
    Json(req): Json<FineTunePlanRequest>,
) -> Response {
    let Some(entry) = state.registry.get(&req.model_id).await else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("model '{}' not found", req.model_id) })),
        )
            .into_response();
    };
    let ds_map = state.datasets.read().await;
    let Some(ds) = ds_map.get(&req.dataset_id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("dataset '{}' not found", req.dataset_id) })),
        )
            .into_response();
    };
    let plan = solve_finetune_plan(&entry.metadata, &state.hardware, &ds.summary);
    (StatusCode::OK, Json(plan)).into_response()
}

async fn start_finetune_job(
    State(state): State<Arc<AppState>>,
    Json(req): Json<StartFineTuneRequest>,
) -> Response {
    let Some(entry) = state.registry.get(&req.model_id).await else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("model '{}' not found", req.model_id) })),
        )
            .into_response();
    };
    let (summary, samples) = {
        let ds_map = state.datasets.read().await;
        let Some(ds) = ds_map.get(&req.dataset_id) else {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("dataset '{}' not found", req.dataset_id) })),
            )
                .into_response();
        };
        (ds.summary.clone(), ds.samples.clone())
    };

    let mut plan = solve_finetune_plan(&entry.metadata, &state.hardware, &summary);
    if let Some(ep) = req.epochs {
        plan.epochs = ep.clamp(1, 50);
    }
    if let Some(r) = req.lora_rank {
        plan.lora_rank = r.clamp(2, 64);
        plan.lora_alpha = plan.lora_rank * 2;
    }

    let job_id = format!("ft-{}", &Uuid::new_v4().to_string()[..8]);
    let output_model_id = req
        .output_name
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("{}-lora-{}", req.model_id, &job_id[3..]));
    let total_steps = samples.len() * plan.epochs as usize;

    let job_record = Arc::new(RwLock::new(FineTuneJobRecord {
        job_id: job_id.clone(),
        base_model_id: req.model_id.clone(),
        dataset_id: req.dataset_id.clone(),
        output_model_id: output_model_id.clone(),
        status: FineTuneJobStatus::Queued,
        plan: plan.clone(),
        current_step: 0,
        total_steps,
        current_epoch: 0,
        latest_loss: None,
        loss_history: Vec::new(),
        adapter_path: None,
        deployed: false,
        error_message: None,
    }));

    state
        .finetune_jobs
        .write()
        .await
        .insert(job_id.clone(), job_record.clone());
    state
        .metrics
        .finetune_jobs_total
        .fetch_add(1, Ordering::Relaxed);

    let tok = (*resolve_tokenizer_for_model(&state, &req.model_id).await).clone();
    let adapters_dir = state.adapters_dir.clone();
    let base_model_id = req.model_id.clone();

    tokio::spawn(async move {
        {
            let mut j = job_record.write().await;
            j.status = FineTuneJobStatus::Running;
        }
        let (tx, mut rx) = mpsc::channel::<TrainingProgressEvent>(64);
        let progress_job = job_record.clone();
        let collector = tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                let mut j = progress_job.write().await;
                j.current_step = ev.step;
                j.total_steps = ev.total_steps;
                j.current_epoch = ev.epoch;
                j.latest_loss = Some(ev.loss);
                j.loss_history.push(ev);
            }
        });

        let res = train_lora_adapter(
            output_model_id.clone(),
            base_model_id,
            samples,
            tok,
            plan,
            &adapters_dir,
            Some(tx),
        )
        .await;
        let _ = collector.await;

        let mut j = job_record.write().await;
        match res {
            Ok(_) => {
                j.status = FineTuneJobStatus::Completed;
                j.adapter_path = Some(adapters_dir.join(format!("{output_model_id}.lora.json")));
            }
            Err(err) => {
                j.status = FineTuneJobStatus::Failed;
                j.error_message = Some(err.to_string());
            }
        }
    });

    let snapshot = state
        .finetune_jobs
        .read()
        .await
        .get(&job_id)
        .unwrap()
        .read()
        .await
        .clone();
    (StatusCode::ACCEPTED, Json(snapshot)).into_response()
}

async fn list_finetune_jobs(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let jobs: Vec<_> = state.finetune_jobs.read().await.values().cloned().collect();
    let mut out = Vec::with_capacity(jobs.len());
    for job in jobs {
        out.push(job.read().await.clone());
    }
    out.sort_by(|a, b| a.job_id.cmp(&b.job_id));
    Json(out)
}

async fn get_finetune_job(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let job = state.finetune_jobs.read().await.get(&id).cloned();
    match job {
        Some(j) => Json(j.read().await.clone()).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("fine-tune job '{id}' not found") })),
        )
            .into_response(),
    }
}

async fn deploy_finetune_adapter(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let Some(job_lock) = state.finetune_jobs.read().await.get(&id).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("fine-tune job '{id}' not found") })),
        )
            .into_response();
    };

    let job = job_lock.read().await.clone();
    if job.status != FineTuneJobStatus::Completed {
        return (
            StatusCode::CONFLICT,
            Json(json!({ "error": format!("job '{}' is not completed yet ({:?})", id, job.status) })),
        )
            .into_response();
    }

    let Some(adapter_path) = job.adapter_path.clone() else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "missing adapter artifact path" })),
        )
            .into_response();
    };
    let Some(base_entry) = state.registry.get(&job.base_model_id).await else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("base model '{}' no longer loaded", job.base_model_id) })),
        )
            .into_response();
    };

    if let Err(err) = state
        .backend
        .register_lora_adapter(&job.output_model_id, &job.base_model_id, &adapter_path)
        .await
    {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response();
    }

    let mut meta = base_entry.metadata.clone();
    meta.name = job.output_model_id.clone();
    let new_entry = Arc::new(ModelEntry::new(
        job.output_model_id.clone(),
        adapter_path,
        base_entry.sha256.clone(),
        meta,
        base_entry.plan.clone(),
    ));
    *new_entry.state.write().await = ModelState::Ready;
    state.registry.upsert(new_entry.clone()).await;

    let base_tok = state.tokenizers.read().await.get(&job.base_model_id).cloned();
    if let Some(tok) = base_tok {
        state
            .tokenizers
            .write()
            .await
            .insert(job.output_model_id.clone(), tok);
    }

    job_lock.write().await.deployed = true;
    (StatusCode::OK, Json(new_entry.snapshot().await)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::TelemetryMetrics;
    use dropinfer_core::{HardwareProfile, ModelRegistry};
    use dropinfer_engine::HybridBackend;
    use std::collections::HashMap;
    use std::sync::atomic::AtomicBool;
    use tokio::net::TcpListener;

    fn build_synthetic_gguf_bytes() -> Vec<u8> {
        let mut buf: Vec<u8> = Vec::new();
        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&7u64.to_le_bytes()); // n_kv

        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "llama");

        write_str(&mut buf, "general.name");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "TinyHTTP-Test");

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
        for tok in ["<bos>", "dropinfer", "works", "great"] {
            write_str(&mut buf, tok);
        }

        // 1 tensor [32, 1] Q8_0 (34 bytes)
        write_str(&mut buf, "tok_embd.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(&0x3C00u16.to_le_bytes()); // scale 1.0
        buf.extend_from_slice(&[3u8; 32]);
        buf
    }

    async fn spawn_test_server() -> (String, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("dropinfer_srv_{}", Uuid::new_v4()));
        let models_dir = dir.join("models");
        let datasets_dir = dir.join("datasets");
        let adapters_dir = dir.join("adapters");
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::create_dir_all(&datasets_dir).unwrap();
        std::fs::create_dir_all(&adapters_dir).unwrap();
        let state = Arc::new(AppState {
            models_dir,
            datasets_dir,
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
        let app = build_router(state, 64 * 1024 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{}", addr), dir)
    }

    async fn raw_http_request(addr: &str, req_bytes: &[u8]) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let host_port = addr.strip_prefix("http://").unwrap();
        let mut stream = tokio::net::TcpStream::connect(host_port).await.unwrap();
        stream.write_all(req_bytes).await.unwrap();
        stream.flush().await.unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        String::from_utf8_lossy(&resp).to_string()
    }

    #[tokio::test]
    async fn end_to_end_upload_auto_config_and_openai_inference() {
        let (base, dir) = spawn_test_server().await;
        let gguf = build_synthetic_gguf_bytes();

        // 1. Multipart upload via raw HTTP
        let boundary = "----DROPINFERBOUNDARY";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"tiny-demo.gguf\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&gguf);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let upload_req = format!(
            "POST /api/models/upload HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let mut full_upload = upload_req.into_bytes();
        full_upload.extend_from_slice(&body);
        let upload_resp = raw_http_request(&base, &full_upload).await;
        assert!(upload_resp.contains("201 Created"), "resp={upload_resp}");
        assert!(upload_resp.contains("\"state\":\"ready\""));

        // 2. OpenAI /v1/models check
        let models_resp = raw_http_request(
            &base,
            b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(models_resp.contains("\"id\":\"tiny-demo\""));

        // 3. OpenAI non-streaming /v1/chat/completions
        let chat_body = serde_json::json!({
            "model": "tiny-demo",
            "stream": false,
            "messages": [{"role": "user", "content": "hello"}]
        })
        .to_string();
        let chat_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            chat_body.len(),
            chat_body
        );
        let chat_resp = raw_http_request(&base, chat_req.as_bytes()).await;
        assert!(chat_resp.contains("200 OK"), "chat_resp={chat_resp}");
        assert!(chat_resp.contains("chat.completion"));

        // 4. OpenAI SSE streaming /v1/chat/completions
        let sse_body = serde_json::json!({
            "model": "tiny-demo",
            "stream": true,
            "messages": [{"role": "user", "content": "stream test"}]
        })
        .to_string();
        let sse_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            sse_body.len(),
            sse_body
        );
        let sse_resp = raw_http_request(&base, sse_req.as_bytes()).await;
        assert!(sse_resp.contains("text/event-stream"), "sse_resp={sse_resp}");
        assert!(sse_resp.contains("data: [DONE]"));

        // 5. Reject unsafe path-traversal upload
        let mut bad_body = Vec::new();
        bad_body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"../../evil.gguf\"\r\n\r\nGGUF"
            )
            .as_bytes(),
        );
        bad_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let bad_req = format!(
            "POST /api/models/upload HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            bad_body.len()
        );
        let mut full_bad = bad_req.into_bytes();
        full_bad.extend_from_slice(&bad_body);
        let bad_resp = raw_http_request(&base, &full_bad).await;
        assert!(bad_resp.contains("400 Bad Request"), "bad_resp={bad_resp}");

        // 6. Prometheus metrics check
        let metrics_resp = raw_http_request(
            &base,
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(metrics_resp.contains("dropinfer_requests_total 2"));
        assert!(metrics_resp.contains("dropinfer_models_loaded 1"));

        // 7. Tokenize & Detokenize roundtrip
        let tok_body = serde_json::json!({
            "model": "tiny-demo",
            "text": "dropinfer works great!"
        })
        .to_string();
        let tok_req = format!(
            "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            tok_body.len(),
            tok_body
        );
        let tok_resp = raw_http_request(&base, tok_req.as_bytes()).await;
        assert!(tok_resp.contains("200 OK"), "tok_resp={tok_resp}");
        assert!(tok_resp.contains("\"tokenizer_source\":\"gguf_embedded\""));
        let tok_json: serde_json::Value =
            serde_json::from_str(tok_resp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        let token_ids = tok_json["token_ids"].clone();

        let detok_body = serde_json::json!({
            "model": "tiny-demo",
            "tokens": token_ids
        })
        .to_string();
        let detok_req = format!(
            "POST /v1/detokenize HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            detok_body.len(),
            detok_body
        );
        let detok_resp = raw_http_request(&base, detok_req.as_bytes()).await;
        assert!(detok_resp.contains("\"text\":\"dropinfer works great!\""));

        // 8. Embeddings endpoint
        let emb_body = serde_json::json!({
            "model": "tiny-demo",
            "input": "semantic rust inference"
        })
        .to_string();
        let emb_req = format!(
            "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            emb_body.len(),
            emb_body
        );
        let emb_resp = raw_http_request(&base, emb_req.as_bytes()).await;
        assert!(emb_resp.contains("200 OK"), "emb_resp={emb_resp}");
        assert!(emb_resp.contains("\"object\":\"embedding\""));

        // 9. Drag-and-Drop Dataset Upload + Auto-Schema + Fine-Tuning + Hot-Deploy
        let ds_jsonl = r#"{"instruction":"Say hi","input":"","output":"dropinfer works great"}
{"instruction":"Rust mode","input":"","output":"dropinfer works"}"#;
        let mut ds_body = Vec::new();
        ds_body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sft.jsonl\"\r\n\r\n{ds_jsonl}\r\n--{boundary}--\r\n"
            )
            .as_bytes(),
        );
        let ds_req = format!(
            "POST /api/datasets/upload HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            ds_body.len()
        );
        let mut full_ds = ds_req.into_bytes();
        full_ds.extend_from_slice(&ds_body);
        let ds_resp = raw_http_request(&base, &full_ds).await;
        assert!(ds_resp.contains("201 Created"), "ds_resp={ds_resp}");
        assert!(ds_resp.contains("\"schema\":\"alpaca\""));

        // Start fine-tuning job
        let ft_body = serde_json::json!({
            "model_id": "tiny-demo",
            "dataset_id": "sft",
            "output_name": "tiny-demo-sft",
            "epochs": 6,
            "lora_rank": 4
        })
        .to_string();
        let ft_req = format!(
            "POST /api/finetune/jobs HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            ft_body.len(),
            ft_body
        );
        let ft_resp = raw_http_request(&base, ft_req.as_bytes()).await;
        assert!(ft_resp.contains("202 Accepted"), "ft_resp={ft_resp}");
        let ft_json: serde_json::Value =
            serde_json::from_str(ft_resp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        let job_id = ft_json["job_id"].as_str().unwrap().to_string();

        // Poll until completed
        let mut completed = false;
        for _ in 0..50 {
            let poll_req = format!(
                "GET /api/finetune/jobs/{job_id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            );
            let poll_resp = raw_http_request(&base, poll_req.as_bytes()).await;
            if poll_resp.contains("\"status\":\"completed\"") {
                completed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(completed, "fine-tuning job did not complete in time");

        // Hot-deploy fine-tuned LoRA adapter and run chat inference on it
        let deploy_req = format!(
            "POST /api/finetune/jobs/{job_id}/deploy HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let deploy_resp = raw_http_request(&base, deploy_req.as_bytes()).await;
        assert!(deploy_resp.contains("200 OK"), "deploy_resp={deploy_resp}");
        assert!(deploy_resp.contains("\"id\":\"tiny-demo-sft\""));

        let ft_chat_body = serde_json::json!({
            "model": "tiny-demo-sft",
            "stream": false,
            "messages": [{"role": "user", "content": "Say hi"}]
        })
        .to_string();
        let ft_chat_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            ft_chat_body.len(),
            ft_chat_body
        );
        let ft_chat_resp = raw_http_request(&base, ft_chat_req.as_bytes()).await;
        assert!(ft_chat_resp.contains("200 OK"), "ft_chat_resp={ft_chat_resp}");

        // 10. Multi-file Safetensors + config.json + tokenizer.json bundle drop & pull URL guard
        let cfg_bytes = br#"{"architectures":["Qwen2ForCausalLM"],"num_hidden_layers":2,"hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2}"#;
        let tok_bundle = br#"{"model":{"vocab":{"hello":0,"world":1}}}"#;
        let st_header = serde_json::json!({
            "w": {"dtype":"BF16","shape":[8,8],"data_offsets":[0,128]}
        });
        let st_hbytes = serde_json::to_vec(&st_header).unwrap();
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&(st_hbytes.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&st_hbytes);
        st_bytes.resize(st_bytes.len() + 128, 0);

        let mut bundle = Vec::new();
        bundle.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"config.json\"\r\n\r\n").as_bytes(),
        );
        bundle.extend_from_slice(cfg_bytes);
        bundle.extend_from_slice(
            format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"tokenizer.json\"\r\n\r\n").as_bytes(),
        );
        bundle.extend_from_slice(tok_bundle);
        bundle.extend_from_slice(
            format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"bundle-demo.safetensors\"\r\n\r\n").as_bytes(),
        );
        bundle.extend_from_slice(&st_bytes);
        bundle.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let bundle_req = format!(
            "POST /api/models/upload HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            bundle.len()
        );
        let mut full_bundle = bundle_req.into_bytes();
        full_bundle.extend_from_slice(&bundle);
        let bundle_resp = raw_http_request(&base, &full_bundle).await;
        assert!(bundle_resp.contains("201 Created"), "bundle_resp={bundle_resp}");
        assert!(bundle_resp.contains("Qwen2ForCausalLM"));
        assert!(bundle_resp.contains("tokenizer.json"));

        // Pull endpoint rejects non-http URL
        let bad_pull = r#"{"url":"file:///etc/passwd"}"#;
        let pull_req = format!(
            "POST /api/models/pull HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            bad_pull.len(),
            bad_pull
        );
        let pull_resp = raw_http_request(&base, pull_req.as_bytes()).await;
        assert!(pull_resp.contains("400 Bad Request"), "pull_resp={pull_resp}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
