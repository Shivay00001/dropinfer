mod api;
mod eval;
mod pipeline;
mod ui;
mod watcher;

use clap::{Parser, Subcommand};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, RwLock};
use tracing::{info, Level};

use dropinfer_core::{
    compute_sha256_file, inspect_model_file, solve_auto_config, HardwareProfile, ModelRegistry,
};
use dropinfer_engine::{
    ChatCompletionRequest, ChatMessage, HybridBackend, InferenceBackend, MessageContent,
};

use crate::api::build_router;
use crate::pipeline::{ingest_model_file, AppState, TelemetryMetrics};
use crate::watcher::{run_datasets_watcher, run_models_watcher};

#[derive(Parser)]
#[command(
    name = "dropinfer",
    version,
    about = "Zero-config production model hosting & auto-inference engine in Rust"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the zero-config HTTP/SSE server, Drag-and-Drop UI, and folder watcher
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value = "./models")]
        models_dir: PathBuf,
        #[arg(long, default_value = "./datasets")]
        datasets_dir: PathBuf,
        #[arg(long, default_value = "./adapters")]
        adapters_dir: PathBuf,
        #[arg(long, default_value_t = 32768)]
        max_upload_mb: usize,
    },
    /// Inspect a .gguf or .safetensors model file and compute its AutoConfigPlan
    Inspect {
        path: PathBuf,
    },
    /// Benchmark load + streaming inference latency on a model file
    Bench {
        path: PathBuf,
        #[arg(long, default_value_t = 64)]
        tokens: u32,
    },
    /// Run the strict adversarial & live E2E production evaluator
    Eval,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_max_level(Level::INFO)
        .with_target(false)
        .init();

    let cli = Cli::parse();
    let command = cli.command.unwrap_or(Commands::Serve {
        host: "127.0.0.1".to_string(),
        port: 8080,
        models_dir: PathBuf::from("./models"),
        datasets_dir: PathBuf::from("./datasets"),
        adapters_dir: PathBuf::from("./adapters"),
        max_upload_mb: 32768,
    });

    match command {
        Commands::Inspect { path } => {
            let hw = HardwareProfile::detect();
            let meta = inspect_model_file(&path)?;
            let plan = solve_auto_config(&meta, &hw);
            let sha = compute_sha256_file(&path)?;
            let report = serde_json::json!({
                "file": path,
                "sha256": sha,
                "hardware": hw,
                "metadata": meta,
                "auto_config_plan": plan,
            });
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Bench { path, tokens } => {
            let hw = HardwareProfile::detect();
            let meta = inspect_model_file(&path)?;
            let plan = solve_auto_config(&meta, &hw);
            let engine = HybridBackend::new();
            let t0 = Instant::now();
            engine.load_model("bench-model", &path, &meta, &plan).await?;
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let (tx, mut rx) = mpsc::channel(64);
            let req = ChatCompletionRequest {
                model: "bench-model".to_string(),
                messages: vec![ChatMessage {
                    role: "user".to_string(),
                    content: MessageContent::Text("Benchmark prompt for DropInfer.".to_string()),
                }],
                stream: true,
                temperature: 0.7,
                max_tokens: tokens,
            };

            let t1 = Instant::now();
            engine.generate_stream("bench-model", req, tx).await?;
            let mut emitted = 0u32;
            while let Some(res) = rx.recv().await {
                if res.is_ok() {
                    emitted += 1;
                }
            }
            let gen_secs = t1.elapsed().as_secs_f64();
            let tok_per_sec = if gen_secs > 0.0 {
                emitted as f64 / gen_secs
            } else {
                0.0
            };

            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "model": meta.name,
                    "format": meta.format,
                    "quantization": meta.quantization,
                    "fit_verdict": plan.fit_verdict,
                    "load_ms": load_ms,
                    "tokens_emitted": emitted,
                    "elapsed_ms": gen_secs * 1000.0,
                    "tokens_per_sec": tok_per_sec,
                }))?
            );
        }
        Commands::Eval => {
            let scorecard = eval::run_strict_evaluator().await;
            println!("{}", serde_json::to_string_pretty(&scorecard)?);
            if !scorecard.overall_passed {
                std::process::exit(1);
            }
        }
        Commands::Serve {
            host,
            port,
            models_dir,
            datasets_dir,
            adapters_dir,
            max_upload_mb,
        } => {
            tokio::fs::create_dir_all(&models_dir).await?;
            tokio::fs::create_dir_all(&datasets_dir).await?;
            tokio::fs::create_dir_all(&adapters_dir).await?;
            let hw = HardwareProfile::detect();
            info!(
                os = %hw.os,
                arch = %hw.arch,
                cores = hw.cpu_logical_cores,
                ram_mib = hw.available_ram_bytes / (1024 * 1024),
                gpus = hw.gpus.len(),
                "Hardware profile detected"
            );

            let state = Arc::new(AppState {
                models_dir: models_dir.clone(),
                datasets_dir: datasets_dir.clone(),
                adapters_dir: adapters_dir.clone(),
                hardware: hw,
                registry: Arc::new(ModelRegistry::new()),
                backend: Arc::new(HybridBackend::new()),
                tokenizers: RwLock::new(HashMap::new()),
                datasets: RwLock::new(HashMap::new()),
                finetune_jobs: RwLock::new(HashMap::new()),
                metrics: Arc::new(TelemetryMetrics::default()),
                shutting_down: AtomicBool::new(false),
            });

            // Immediately ingest any pre-existing model files on startup.
            if let Ok(mut rd) = tokio::fs::read_dir(&models_dir).await {
                while let Ok(Some(entry)) = rd.next_entry().await {
                    let p = entry.path();
                    if p.is_file()
                        && matches!(
                            p.extension().and_then(|s| s.to_str()),
                            Some("gguf" | "safetensors")
                        )
                    {
                        let _ = ingest_model_file(state.clone(), p).await;
                    }
                }
            }

            let watcher_state = state.clone();
            tokio::spawn(async move {
                run_models_watcher(watcher_state).await;
            });
            let ds_watcher_state = state.clone();
            tokio::spawn(async move {
                run_datasets_watcher(ds_watcher_state).await;
            });

            let max_upload_bytes = max_upload_mb.saturating_mul(1024 * 1024);
            let app = build_router(state.clone(), max_upload_bytes);
            let bind_addr = format!("{host}:{port}");
            let listener = TcpListener::bind(&bind_addr).await?;
            let actual_addr = listener.local_addr()?;
            println!(
                "\n  DropInfer is LIVE! (Zero-Config Model Host & Fine-Tuning Studio)\n  \
                   Web Console : http://{actual_addr}/\n  \
                   OpenAI API  : http://{actual_addr}/v1/chat/completions\n  \
                   Drop Models : {}\n  \
                   Drop Data   : {}\n  \
                   Evaluator   : dropinfer eval\n",
                models_dir.display(),
                datasets_dir.display()
            );
            info!("DropInfer listening on http://{actual_addr}");

            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal(state))
                .await?;
        }
    }

    Ok(())
}

async fn shutdown_signal(state: Arc<AppState>) {
    let _ = tokio::signal::ctrl_c().await;
    info!("Shutdown signal received; draining active inference requests...");
    state.shutting_down.store(true, Ordering::SeqCst);
}
