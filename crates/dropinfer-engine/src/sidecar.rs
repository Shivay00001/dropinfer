use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, Mutex, RwLock};
use tracing::{info, warn};

use dropinfer_core::{AutoConfigPlan, BackendKind, KvCacheDtype, ModelMetadata};

use crate::backend::{
    BoxFuture, ChatCompletionRequest, EngineError, EngineResult, InferenceBackend, TokenChunk,
};
use crate::native_tiny::NativeRustEngine;

struct SidecarInstance {
    port: u16,
    child: Mutex<Child>,
}

/// Synthesize production CLI arguments for `llama-server` or `mistralrs` from an `AutoConfigPlan`.
pub fn build_sidecar_launch_args(model_path: &Path, plan: &AutoConfigPlan, port: u16) -> Vec<String> {
    match plan.recommended_backend {
        BackendKind::MistralRs => {
            let mut args = vec![
                "--port".to_string(),
                port.to_string(),
                "plain".to_string(),
                "-m".to_string(),
                model_path.display().to_string(),
            ];
            if let Some(ref isq) = plan.isq_quant {
                args.push("--isq".to_string());
                args.push(isq.clone());
            }
            args
        }
        BackendKind::LlamaCpp | BackendKind::Candle | BackendKind::NativeCpu => {
            let kv_str = match plan.kv_cache_dtype {
                KvCacheDtype::F16 => "f16",
                KvCacheDtype::Q8_0 => "q8_0",
                KvCacheDtype::Q4_0 => "q4_0",
            };
            vec![
                "-m".to_string(),
                model_path.display().to_string(),
                "--port".to_string(),
                port.to_string(),
                "--ctx-size".to_string(),
                plan.recommended_ctx_len.to_string(),
                "--n-gpu-layers".to_string(),
                plan.gpu_layers.to_string(),
                "--threads".to_string(),
                plan.cpu_threads.to_string(),
                "--cache-type-k".to_string(),
                kv_str.to_string(),
                "--cache-type-v".to_string(),
                kv_str.to_string(),
                "--parallel".to_string(),
                plan.max_concurrent_requests.to_string(),
            ]
        }
    }
}

fn find_executable_on_path(bin_name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn resolve_sidecar_binary(plan: &AutoConfigPlan) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("DROPINFER_SIDECAR_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    match plan.recommended_backend {
        BackendKind::MistralRs => find_executable_on_path("mistralrs")
            .or_else(|| find_executable_on_path("llama-server")),
        BackendKind::LlamaCpp | BackendKind::Candle => find_executable_on_path("llama-server")
            .or_else(|| find_executable_on_path("mistralrs")),
        BackendKind::NativeCpu => None,
    }
}

fn reserve_ephemeral_port() -> EngineResult<u16> {
    let sock = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(sock.local_addr()?.port())
}

async fn wait_for_sidecar_ready(
    port: u16,
    child: &Mutex<Child>,
    timeout: Duration,
) -> EngineResult<()> {
    let deadline = tokio::time::Instant::now() + timeout;
    let addr = format!("127.0.0.1:{port}");
    while tokio::time::Instant::now() < deadline {
        {
            let mut guard = child.lock().await;
            if let Ok(Some(status)) = guard.try_wait() {
                return Err(EngineError::LoadFailed(format!(
                    "sidecar exited prematurely with status {status}"
                )));
            }
        }
        if let Ok(mut stream) = TcpStream::connect(&addr).await {
            let req = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            if stream.write_all(req).await.is_ok() {
                let mut buf = [0u8; 256];
                if let Ok(n) = stream.read(&mut buf).await {
                    let head = String::from_utf8_lossy(&buf[..n]);
                    if head.contains("200 OK") || head.contains("404") {
                        return Ok(());
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    Err(EngineError::LoadFailed(format!(
        "timed out waiting for sidecar on port {port}"
    )))
}

async fn proxy_sse_chat(
    port: u16,
    request: &ChatCompletionRequest,
    tx: &mpsc::Sender<EngineResult<TokenChunk>>,
) -> EngineResult<()> {
    let addr = format!("127.0.0.1:{port}");
    let mut stream = TcpStream::connect(&addr)
        .await
        .map_err(|e| EngineError::ExecutionFailed(format!("sidecar connect failed: {e}")))?;

    let mut payload = serde_json::to_value(request)
        .map_err(|e| EngineError::ExecutionFailed(format!("serialize request failed: {e}")))?;
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("stream".to_string(), serde_json::Value::Bool(true));
    }
    let body = serde_json::to_string(&payload)
        .map_err(|e| EngineError::ExecutionFailed(e.to_string()))?;

    let http_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(http_req.as_bytes()).await?;
    stream.flush().await?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let mut in_headers = true;
    let mut completion_tokens = 0u32;

    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if in_headers {
            if trimmed.is_empty() {
                in_headers = false;
            }
            continue;
        }

        if let Some(data_str) = trimmed.strip_prefix("data:") {
            let data = data_str.trim();
            if data == "[DONE]" {
                break;
            }
            if let Ok(json_val) = serde_json::from_str::<serde_json::Value>(data) {
                let delta = json_val
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get("content"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("");
                let finish_reason = json_val
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("finish_reason"))
                    .and_then(|s| s.as_str())
                    .map(|s| s.to_string());
                if !delta.is_empty() || finish_reason.is_some() {
                    if !delta.is_empty() {
                        completion_tokens += 1;
                    }
                    let chunk = TokenChunk {
                        content: delta.to_string(),
                        finish_reason,
                        prompt_tokens: 1,
                        completion_tokens,
                    };
                    if tx.send(Ok(chunk)).await.is_err() {
                        break;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Production hybrid inference backend:
/// - Automatically spawns and proxies `mistralrs` / `llama-server` for real 7B–70B GPU/CPU models when installed.
/// - Runs Pure-Rust `NativeRustEngine` (`mmap` + `Q8_0`/`F32` + LoRA) for embedded models and zero-dep deployments.
#[derive(Default)]
pub struct HybridBackend {
    native: NativeRustEngine,
    sidecars: RwLock<HashMap<String, Arc<SidecarInstance>>>,
}

impl HybridBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawn an explicit sidecar command (useful for custom binaries and testing).
    pub async fn attach_sidecar_command(
        &self,
        model_id: &str,
        mut cmd: Command,
        port: u16,
        timeout: Duration,
    ) -> EngineResult<()> {
        let child = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| EngineError::LoadFailed(format!("failed spawning sidecar: {e}")))?;

        let instance = Arc::new(SidecarInstance {
            port,
            child: Mutex::new(child),
        });
        wait_for_sidecar_ready(port, &instance.child, timeout).await?;
        self.sidecars
            .write()
            .await
            .insert(model_id.to_string(), instance);
        Ok(())
    }
}

impl InferenceBackend for HybridBackend {
    fn backend_name(&self) -> &'static str {
        "hybrid-rust-and-sidecar"
    }

    fn load_model<'a>(
        &'a self,
        model_id: &'a str,
        path: &'a Path,
        metadata: &'a ModelMetadata,
        plan: &'a AutoConfigPlan,
    ) -> BoxFuture<'a, EngineResult<()>> {
        Box::pin(async move {
            let force_sidecar = std::env::var("DROPINFER_FORCE_SIDECAR")
                .map(|v| v == "1")
                .unwrap_or(false);
            if metadata.parameter_count > 1_000_000 || force_sidecar {
                if let Some(bin) = resolve_sidecar_binary(plan) {
                    let port = reserve_ephemeral_port()?;
                    let args = build_sidecar_launch_args(path, plan, port);
                    let mut cmd = Command::new(&bin);
                    cmd.args(&args);
                    match self
                        .attach_sidecar_command(model_id, cmd, port, Duration::from_secs(30))
                        .await
                    {
                        Ok(()) => {
                            info!(model_id = %model_id, bin = %bin.display(), port = port, "Sidecar engine attached");
                            return Ok(());
                        }
                        Err(err) => {
                            warn!(model_id = %model_id, error = %err, "Sidecar attach failed; falling back to NativeRustEngine");
                        }
                    }
                }
            }
            self.native.load_model(model_id, path, metadata, plan).await
        })
    }

    fn generate_stream<'a>(
        &'a self,
        model_id: &'a str,
        request: ChatCompletionRequest,
        tx: mpsc::Sender<EngineResult<TokenChunk>>,
    ) -> BoxFuture<'a, EngineResult<()>> {
        Box::pin(async move {
            let sidecar = self.sidecars.read().await.get(model_id).cloned();
            if let Some(sc) = sidecar {
                return proxy_sse_chat(sc.port, &request, &tx).await;
            }
            self.native.generate_stream(model_id, request, tx).await
        })
    }

    fn compute_embedding<'a>(
        &'a self,
        model_id: &'a str,
        input: &'a str,
    ) -> BoxFuture<'a, EngineResult<Vec<f32>>> {
        Box::pin(async move {
            let sidecar = self.sidecars.read().await.get(model_id).cloned();
            if let Some(sc) = sidecar {
                let addr = format!("127.0.0.1:{}", sc.port);
                if let Ok(mut stream) = TcpStream::connect(&addr).await {
                    let body = serde_json::json!({ "model": model_id, "input": input }).to_string();
                    let req = format!(
                        "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    if stream.write_all(req.as_bytes()).await.is_ok() {
                        let mut raw = Vec::new();
                        if stream.read_to_end(&mut raw).await.is_ok() {
                            let text = String::from_utf8_lossy(&raw);
                            if let Some(json_part) = text.split("\r\n\r\n").nth(1) {
                                if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_part) {
                                    if let Some(arr) = v
                                        .get("data")
                                        .and_then(|d| d.get(0))
                                        .and_then(|o| o.get("embedding"))
                                        .and_then(|e| e.as_array())
                                    {
                                        let vec: Vec<f32> = arr
                                            .iter()
                                            .filter_map(|x| x.as_f64().map(|f| f as f32))
                                            .collect();
                                        if !vec.is_empty() {
                                            return Ok(vec);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            self.native.compute_embedding(model_id, input).await
        })
    }

    fn register_lora_adapter<'a>(
        &'a self,
        adapter_model_id: &'a str,
        base_model_id: &'a str,
        adapter_json_path: &'a Path,
    ) -> BoxFuture<'a, EngineResult<()>> {
        self.native
            .register_lora_adapter(adapter_model_id, base_model_id, adapter_json_path)
    }

    fn unload_model<'a>(&'a self, model_id: &'a str) -> BoxFuture<'a, EngineResult<()>> {
        Box::pin(async move {
            let removed = self.sidecars.write().await.remove(model_id);
            if let Some(sc) = removed {
                let mut child = sc.child.lock().await;
                let _ = child.kill().await;
            }
            self.native.unload_model(model_id).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{ChatMessage, MessageContent};
    use dropinfer_core::{FitVerdict, MemoryBreakdown};

    #[test]
    fn generates_mistralrs_isq_args_when_recommended() {
        let plan = AutoConfigPlan {
            fit_verdict: FitVerdict::RequiresIsqQuantization,
            recommended_backend: BackendKind::MistralRs,
            gpu_layers: 32,
            total_layers: 32,
            recommended_ctx_len: 8192,
            kv_cache_dtype: KvCacheDtype::Q8_0,
            isq_quant: Some("Q4_K_M".into()),
            max_concurrent_requests: 4,
            cpu_threads: 8,
            use_mmap: true,
            memory_breakdown: MemoryBreakdown {
                effective_weight_bytes: 100,
                kv_cache_bytes: 10,
                activation_scratchpad_bytes: 10,
                os_reserve_bytes: 10,
                total_estimated_bytes: 130,
            },
            explanations: vec![],
            warnings: vec![],
        };
        let args = build_sidecar_launch_args(Path::new("model.safetensors"), &plan, 9001);
        assert!(args.contains(&"--isq".to_string()));
        assert!(args.contains(&"Q4_K_M".to_string()));
    }

    #[tokio::test]
    async fn proxies_live_sse_from_attached_sidecar_tcp_server() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { break };
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let _ = sock.read(&mut buf).await;
                    let req = String::from_utf8_lossy(&buf);
                    if req.starts_with("GET /health") {
                        let _ = sock
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                            .await;
                    } else if req.starts_with("POST /v1/chat/completions") {
                        let sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                                   data: {\"choices\":[{\"delta\":{\"content\":\"real-\"}}]}\n\n\
                                   data: {\"choices\":[{\"delta\":{\"content\":\"sidecar\"},\"finish_reason\":\"stop\"}]}\n\n\
                                   data: [DONE]\n\n";
                        let _ = sock.write_all(sse.as_bytes()).await;
                    }
                });
            }
        });

        let backend = HybridBackend::new();
        let mut cmd = Command::new("sleep");
        cmd.arg("5");
        backend
            .attach_sidecar_command("sc-model", cmd, port, Duration::from_secs(3))
            .await
            .unwrap();

        let (tx, mut rx) = mpsc::channel(16);
        let req = ChatCompletionRequest {
            model: "sc-model".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: MessageContent::Text("hi".into()),
            }],
            stream: true,
            temperature: 0.7,
            max_tokens: 16,
        };
        backend.generate_stream("sc-model", req, tx).await.unwrap();

        let mut text = String::new();
        while let Some(res) = rx.recv().await {
            text.push_str(&res.unwrap().content);
        }
        assert_eq!(text, "real-sidecar");
        backend.unload_model("sc-model").await.unwrap();
    }
}
