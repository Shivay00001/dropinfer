# DropInfer

Zero-configuration, production-grade model hosting & auto-inference engine written in Rust.

Drop a `.gguf` or `.safetensors` model into the web console or watched `models/` directory — DropInfer automatically parses the binary weights, probes host hardware (CPU/ISA/RAM/GPU), computes an explainable VRAM & KV-cache `AutoConfigPlan`, hot-loads via zero-copy `mmap`, and exposes an OpenAI-compatible REST/SSE API with Prometheus telemetry.

## Documentation

- [Product Requirements Document (PRD)](docs/PRD.md)
- [Technical Requirements Document (TRD)](docs/TRD.md)

## Quickstart

```bash
# Run full workspace unit + integration tests
cargo test --workspace

# Start immediately with zero arguments (http://127.0.0.1:8080, watches ./models & ./datasets)
cargo run --release --bin dropinfer

# Or customize port/directories
cargo run --release --bin dropinfer -- serve --models-dir ./models --port 8080

# Inspect a GGUF or Safetensors file and view its AutoConfigPlan
cargo run --bin dropinfer -- inspect path/to/model.gguf

# Benchmark load + streaming inference latency
cargo run --bin dropinfer -- bench path/to/model.gguf --tokens 64

# Run the strict adversarial & live E2E evaluator scorecard
cargo run --bin dropinfer -- eval
```

## Licensing

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or the [DropInfer Commercial Enterprise License](LICENSE-COMMERCIAL). See [LICENSE](LICENSE).

## Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Embedded Drag-and-Drop Model, Tokenizer & Fine-Tuning Studio |
| `GET /v1/models` | OpenAI-compatible model listing + auto-config metadata |
| `POST /v1/chat/completions` | OpenAI-compatible JSON & SSE (`stream: true`) inference |
| `POST /v1/tokenize`, `/v1/detokenize` | Unified zero-config GGUF / HuggingFace BPE tokenization & context check |
| `POST /v1/embeddings` | OpenAI-compatible embedding vector endpoint |
| `POST /api/models/upload` | Streaming multipart model upload with anti-traversal sanitization |
| `POST /api/datasets/upload` | Drag-and-drop `.jsonl`/`.json`/`.csv` dataset auto-inspector |
| `POST /api/finetune/plan`, `/api/finetune/jobs`, `/api/finetune/jobs/:id/deploy` | Auto-configured LoRA/QLoRA fine-tuning + one-click hot-deploy |
| `GET /api/hardware` | Live CPU, SIMD ISA, RAM, and GPU profile |
| `GET /healthz`, `GET /readyz`, `GET /metrics` | Kubernetes probes & Prometheus text exposition |
