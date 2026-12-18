# Product Requirements Document (PRD): DropInfer

**Product Name:** DropInfer  
**Version:** 1.0  
**Date:** 2026-12-18  
**Status:** Approved for MVP Implementation  
**Language & Runtime:** Rust (Single-Binary Control Plane + Modular Inference Backends)  

---

## 1. Executive Summary

Hosting open-weight LLMs and Vision-Language Models (VLMs) in production today requires stitching together Python environments, CUDA toolkit versions, manual layer-offload flags (`-ngl`), trial-and-error VRAM sizing, custom reverse proxies, and separate observability stacks. One misconfigured context length or unquantized weight file triggers silent Out-Of-Memory (OOM) crashes under load.

**DropInfer** eliminates deployment friction while delivering production-grade reliability: **download a `.gguf` or `.safetensors` model (or drag-and-drop it into a browser UI or watched folder), and DropInfer automatically inspects the binary weights, profiles host hardware, solves the optimal memory/quantization/batching plan, hot-loads the model with zero-copy `mmap`, and exposes an OpenAI-compatible streaming API and Prometheus telemetry in seconds.**

---

## 2. Problem Statement & Core Contradiction

### The Hosting Paradox (TRIZ Formulation)
- **Desirable State (Consumer Simplicity):** Users want "drag-and-drop" zero-configuration hosting—drop a file and immediately chat or call `/v1/chat/completions`.
- **Degrading Factor (Production Reality):** Production inference demands strict VRAM/RAM admission control, optimal GPU/CPU split, KV-cache budgeting, continuous batching, request backpressure, cryptographic integrity, and zero-downtime model updates.
- **DropInfer Resolution:** Replace manual configuration flags with a **deterministic Hardware-Aware Auto-Tuning Solver** embedded in a single Rust binary. Users provide *zero flags* by default, while operators retain deterministic overrides, SLO guardrails, and Prometheus observability.

---

## 3. Target Personas & Use Cases

| Persona | Primary Pain Point | DropInfer Value Proposition |
| :--- | :--- | :--- |
| **Solo AI Builder / Local Developer** | Python dependency hell, guessing `-ngl` and context sizes, slow setup | Single binary (`dropinfer serve`); drag-and-drop `.gguf` or `.safetensors` into Web UI or `./models/` and start streaming immediately |
| **Self-Hosted Team / Startup Infra Engineer** | Managing vLLM/llama.cpp wrappers, OOM crashes during concurrent traffic, missing metrics | Automatic VRAM/KV-cache admission caps, OpenAI drop-in API, `/healthz`, `/readyz`, `/metrics`, graceful drain |
| **Edge / Workstation Operator** | Heterogeneous hardware (Apple Metal, NVIDIA CUDA, Vulkan, ARM64/x86 CPU) | Unified hardware probe selects optimal backend, `mmap` streaming, and In-Situ Quantization (ISQ) fallback automatically |

---

## 4. Product Scope & Functional Requirements

### 4.1 Model Ingestion ("Download & Drag-and-Drop")
- **FR-1.1 Drag-and-Drop Web Console (`/`):** Built-in single-page web UI supporting drag-and-drop chunked/streaming upload of `.gguf`, `.safetensors`, multi-shard `.safetensors` + `model.safetensors.index.json`, `config.json`, `tokenizer.json`, and VLM vision projectors (`mmproj*.gguf`).
- **FR-1.2 Zero-Config Hot-Folder Watcher (`./models`):** Dropping or downloading a model file into the watched directory automatically triggers atomic stability detection (waiting for download/copy completion), checksum verification, inspection, auto-configuration, and registration.
- **FR-1.3 Direct Pull / URL Registration (Optional CLI/API):** `dropinfer pull <hf-repo-or-url>` downloads weights atomically into staging (`.part` -> verified rename) before ingestion.

### 4.2 Automatic Format Inspection & Multimodal Detection
- **FR-2.1 GGUF Binary Inspector (v2/v3):** Extracts architecture (`llama`, `qwen2`, `mistral`, `gemma`, `phi3`, etc.), parameter scale, quantization scheme (`Q4_K_M`, `Q8_0`, `F16`, etc.), `block_count`, `embedding_length`, `head_count`, `head_count_kv` (GQA/MQA), native `context_length`, embedded tokenizer metadata, and multimodal projector tags.
- **FR-2.2 Safetensors Inspector:** Parses the 8-byte little-endian header length and JSON tensor manifest without loading weights into RAM; computes exact tensor byte footprint, parameter count, dtype mix (`BF16`/`F16`/`F32`/`FP8`), sharded layout, and sibling Hugging Face `config.json` / `preprocessor_config.json` (VLM vision towers).

### 4.3 Hardware Profiling & Auto-Configuration Engine
- **FR-3.1 Hardware Discovery:** Automatically detects CPU logical/physical cores, SIMD ISA (`NEON`/`FP16`/`AVX2`/`AVX-512`), total & available system RAM, and GPU devices (VRAM free/total, compute capability, Metal/CUDA/Vulkan availability).
- **FR-3.2 Auto-Tuning Solver:** Given model metadata + live hardware headroom, automatically computes and explains:
  - Target backend (`mistralrs` / `candle` / `llama.cpp` / native CPU).
  - GPU offload layers (`0..=n_layers`) vs. CPU `mmap` fallback.
  - Safe context window (`ctx_len`) and max concurrent sequences.
  - KV-cache precision (`f16` vs. `q8_0` vs. `q4_0`) to prevent OOM.
  - In-Situ Quantization (ISQ) recommendation (`Q4_K_M` / `Q8_0`) when unquantized `.safetensors` exceed VRAM.
  - Optimal CPU thread count and batch sizes.
- **FR-3.3 Preflight Safety Verdict:** Never silently OOM. Classifies models as `FitsGpuOptimal`, `HybridGpuCpu`, `CpuMmapOnly`, `RequiresIsqQuantization`, or `InsufficientMemory` with exact byte breakdown before loading.

### 4.4 Production Serving & OpenAI Compatibility
- **FR-4.1 OpenAI-Compatible API:**
  - `GET /v1/models` — lists ready models with auto-configured metadata.
  - `POST /v1/chat/completions` — supports non-streaming JSON and Server-Sent Events (`stream: true`) with `delta`, `finish_reason`, and `[DONE]`, plus multimodal `image_url` payloads for VLMs.
- **FR-4.2 Hot-Swap & Zero-Downtime Lifecycle:** Epoch-based RCU routing allows loading a new model or reloading config while draining in-flight streams cleanly (`Draining -> Unloaded`).
- **FR-4.3 Control & Telemetry Endpoints:**
  - `GET /api/hardware` — live hardware profile.
  - `GET /api/models` / `POST /api/models/upload` / `DELETE /api/models/:id` — model lifecycle management and auto-config plan inspection.
  - `GET /healthz` (liveness), `GET /readyz` (readiness), `GET /metrics` (Prometheus exposition format).

### 4.5 Unified Zero-Config Tokenization & Chat Formatting
- **FR-5.1 Zero-Config Tokenizer Resolution:** Automatically extracts tokenizers from GGUF embedded metadata (`tokenizer.ggml.tokens`, `merges`, `bos_token_id`, `eos_token_id`, `chat_template`) or Hugging Face sibling `tokenizer.json` + `tokenizer_config.json`, falling back gracefully when minimal weights lack an explicit tokenizer.
- **FR-5.2 Easy Tokenization Endpoints:**
  - `POST /v1/tokenize` — returns `tokens` (IDs), `token_strings`, `count`, and context-window utilization percentage.
  - `POST /v1/detokenize` — converts token IDs back into UTF-8 text.
  - `POST /v1/embeddings` — OpenAI-compatible embedding vector generation using the active model's hidden representation.
- **FR-5.3 Automatic Chat Template Rendering:** Detects `chat_template` (ChatML, Llama-3, Mistral, Gemma) and formats `messages[]` cleanly without manual prompt-engineering boilerplate.

### 4.6 Drag-and-Drop Fine-Tuning Studio
- **FR-6.1 Drag-and-Drop Dataset Ingestion:** Drop `.jsonl`, `.json`, or `.csv` files into the Web Console (or `./datasets/`). DropInfer auto-detects schema (`openai_messages`, `alpaca`, `sharegpt`, or `raw_text`), validates rows, and profiles token-length percentiles (`p50`, `p95`, `max`) using the target model's tokenizer.
- **FR-6.2 Fine-Tuning Auto-Config Solver:** Automatically computes LoRA vs. QLoRA (`NF4`/8-bit) vs. CPU-LoRA feasibility, rank `r`, `lora_alpha`, micro-batch size, gradient accumulation steps, learning rate, and `max_seq_len` within host VRAM/RAM limits.
- **FR-6.3 Real-Time Training & One-Click Hot-Deploy:** Streams live step/epoch loss, gradient norm, tokens/sec, and ETA over SSE, saves LoRA adapter weights + metadata, and registers the fine-tuned model/adapter directly into the serving registry for immediate inference.

---

## 5. Non-Functional Requirements (Production SLOs)

| Category | Requirement / Target |
| :--- | :--- |
| **Cold Start & Inspection** | Binary header inspection `< 20 ms` regardless of model size (via `mmap` / bounded header read) |
| **Memory Safety** | Zero buffer overreads on malformed GGUF/Safetensors headers; hard cap on header JSON size (`64 MiB`) and upload path sanitization |
| **Concurrency & Backpressure** | Bounded request queue with explicit HTTP `429 Too Many Requests` / `503 Service Unavailable` when memory or slot budget is saturated |
| **Cancellation** | Client HTTP disconnect immediately cancels token generation task and frees KV-cache slots |
| **Portability** | Single static/minimal Rust binary supporting Linux (`x86_64`, `aarch64`), macOS (Apple Silicon Metal), and Windows |
| **Observability** | Structured JSON/compact logs (`tracing`), Prometheus counters/histograms (`requests_total`, `tokens_generated_total`, `ttft_seconds`, `vram_used_bytes`) |

---

## 6. Innovation Highlights

1. **Explainable Auto-Tuning Solver:** Instead of opaque heuristics, every configuration decision emits a deterministic byte-level budget (`weights + kv_cache + scratchpad + os_reserve <= available_memory`) surfaced directly in the UI and API.
2. **Unified GGUF + Safetensors + VLM Capability Graph:** Single ingestion pipeline automatically links `.safetensors` shards, `config.json`, `tokenizer.json`, and GGUF `mmproj` vision adapters into one logical servable endpoint.
3. **Inversion-Driven Safety Guardrails:** Malformed headers, partial uploads, path-traversal filenames, and memory exhaustion are enforced as hard protocol boundaries before any tensor allocation occurs.
4. **Pure-Rust Control Plane + Feature-Gated Compute Backends:** The control plane compiles cleanly with zero C/C++ dependencies while supporting pluggable acceleration (`mistralrs` PagedAttention/ISQ, `candle`, `llama-cpp-2`, or external `llama-server` sidecar).

---

## 7. Milestones & Success Metrics

| Phase | Scope | Exit Criteria |
| :--- | :--- | :--- |
| **M1 (Current MVP)** | Rust workspace (`dropinfer-core`, `dropinfer-engine`, `dropinfer-server`), real GGUF/Safetensors parsers, Hardware Profiler, Auto-Tuning Solver, Hot-Folder Watcher, Drag-and-Drop Web UI, OpenAI SSE API, Pure-Rust Tiny Transformer test engine, Prometheus `/metrics` | `cargo test` passes unit + integration + adversarial tests; live `dropinfer serve` ingests dropped GGUF/Safetensors and streams `/v1/chat/completions` SSE |
| **M2 (GPU Acceleration)** | Enable `candle` (`cuda`/`metal`) and `mistralrs` (`PagedAttention` + `ISQ`) feature backends + `mmproj` VLM image encoding | Real 7B–14B GGUF/Safetensors models served with automatic ISQ and GPU offload |
| **M3 (Cluster Scale)** | Multi-GPU tensor parallelism, API key auth/rate limiting, distributed model cache | Horizontal readiness & load-test benchmarks verified |
