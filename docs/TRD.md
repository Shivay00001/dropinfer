# Technical Requirements Document (TRD): DropInfer

**System:** DropInfer Zero-Config Model Hosting & Auto-Inference Engine  
**Version:** 1.0  
**Date:** 2026-12-18  
**Language:** Rust (Edition 2021, Workspace Architecture)  

---

## 1. System Architecture

DropInfer separates **Control Plane & Auto-Configuration** (100% pure Rust, zero C/C++ build dependencies, memory-safe) from **Compute Execution Backends** (trait-abstracted, pluggable via Cargo features or IPC sidecars).

```mermaid
flowchart TD
    User["User / Client App"] -->|"Drag-and-Drop / Upload"| WebUI["Embedded Web Console (/)"]
    User -->|"Copy/Download File"| DropDir["Watched Directory (./models)"]
    User -->|"OpenAI REST / SSE"| Gateway["Axum HTTP/SSE Gateway"]

    WebUI --> Ingest["Ingestion & Integrity Pipeline"]
    DropDir --> Watcher["Stability Folder Watcher"]
    Watcher --> Ingest

    Ingest -->|"Zero-Copy Header Read"| Inspector["Format Inspector (GGUF / Safetensors / VLM)"]
    Hardware["Hardware Profiler (CPU / RAM / GPU)"] --> Solver["Auto-Tuning Solver"]
    Inspector --> Solver

    Solver -->|"AutoConfigPlan"| Registry["Atomic Hot-Swap Model Registry"]
    Gateway -->|"Admission & Backpressure"| Registry
    Registry -->|"InferenceBackend Trait"| Engine["Modular Execution Layer"]

    Engine --> PureRust["Pure-Rust Native Engine (Candle / Tiny-GGUF)"]
    Engine --> MistralRs["Mistral.rs Adapter (PagedAttention + ISQ)"]
    Engine --> LlamaSidecar["llama-cpp-2 / llama-server Adapter"]

    Gateway --> Telemetry["Prometheus /metrics & /healthz /readyz"]
```

---

## 2. Crate & Module Topology

| Crate | Responsibility | Key Dependencies |
| :--- | :--- | :--- |
| `dropinfer-core` | Binary format inspectors (`gguf`, `safetensors`), hardware profiler, VRAM/KV-cache Auto-Tuning Solver, SHA-256 verification, thread-safe model registry | `serde`, `serde_json`, `memmap2`, `sha2`, `thiserror` |
| `dropinfer-engine` | `InferenceBackend` async trait, OpenAI request/stream types, pure-Rust GGUF quantized matmul & tiny transformer runner, feature-gated `candle`/`mistralrs`/sidecar adapters | `tokio`, `futures-util`, `async-trait`-free RPIT/boxed futures, `serde` |
| `dropinfer-server` | `clap` CLI (`serve`, `inspect`, `bench`), `axum` HTTP/SSE + multipart upload server, stability folder watcher, embedded Web Console, Prometheus `/metrics` | `axum`, `tokio`, `tokio-stream`, `tower-http`, `tracing`, `clap` |

---

## 3. Binary Format Specifications & Parsing

### 3.1 GGUF (v2 / v3) Zero-Copy Metadata Inspector
DropInfer parses GGUF files sequentially using bounded little-endian cursor reads without allocating tensor weight buffers:

1. **Header (24 bytes):**
   - `magic: [u8; 4]` — must equal `b"GGUF"` (`0x47 0x47 0x55 0x46`).
   - `version: u32` — supported versions `2` and `3`.
   - `n_tensors: u64` — guarded against malformed counts (`<= 1_000_000` sanity bound).
   - `n_kv: u64` — guarded against malformed counts (`<= 1_000_000` sanity bound).
2. **Metadata Key-Value Store (`n_kv` entries):**
   - Key: `u64` byte length (capped at `64 KiB`) + UTF-8 bytes.
   - Value Type (`u32`): `0=UINT8`, `1=INT8`, `2=UINT16`, `3=INT16`, `4=UINT32`, `5=INT32`, `6=FLOAT32`, `7=BOOL`, `8=STRING`, `9=ARRAY(elem_type, len)`, `10=UINT64`, `11=INT64`, `12=FLOAT64`.
   - Extracted architectural keys (prefix `<arch>` from `general.architecture`):
     - `general.name`, `general.architecture`, `general.file_type`, `general.quantization_version`, `general.alignment` (default 32 bytes)
     - `<arch>.block_count` (`n_layers`), `<arch>.embedding_length` (`d_model`), `<arch>.head_count` (`n_heads`), `<arch>.head_count_kv` (`n_kv_heads`, defaulting to `n_heads` if absent), `<arch>.context_length` (`n_ctx`), `<arch>.feed_forward_length`
     - Vision/VLM detection: `clip.has_vision_encoder`, `clip.vision.*`, `general.type == "mmproj"`, or sibling `mmproj*.gguf` pairing.
3. **Tensor Info Table (`n_tensors` entries):**
   - Parses name, `n_dims`, `dims[u64]`, `ggml_type` (`F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`..`Q8_K`, `IQ*`, `BF16`), and `offset`.
   - Computes exact `total_weight_bytes` and `total_parameters` from tensor shapes and block byte sizes.

### 3.2 Safetensors Inspector & Hugging Face Bundle Discovery
1. **Binary Header:**
   - First `8` bytes: `u64` little-endian `header_len`.
   - Hard guardrail: reject `header_len == 0` or `header_len > 64 MiB` before allocation to prevent OOM DoS.
   - Next `header_len` bytes: UTF-8 JSON mapping `"__metadata__"` and tensor entries `{ "dtype", "shape", "data_offsets": [start, end] }`.
2. **Sibling Bundle Resolution:**
   - If part of a directory or uploaded bundle, automatically inspects `model.safetensors.index.json` (sharded weights), `config.json` (`architectures`, `num_hidden_layers`, `hidden_size`, `num_attention_heads`, `num_key_value_heads`, `max_position_embeddings`, `vision_config`), `tokenizer.json`, and `preprocessor_config.json` (VLM flag).

---

## 4. Mathematical Auto-Tuning Solver

Given `ModelMetadata` and `HardwareProfile`, the solver computes a deterministic byte budget before any weight allocation:

### 4.1 Weight Footprint & In-Situ Quantization (ISQ)
Let $W_{\text{disk}}$ be total weight bytes on disk (or across shards).
- If model is unquantized (`BF16`/`F16`/`F32` Safetensors) and $W_{\text{disk}} > 0.80 \cdot M_{\text{avail}}$, the solver evaluates ISQ targets:
  - **ISQ Q8_0**: $W_{\text{eff}} \approx 0.53 \cdot W_{\text{FP16}}$ (high fidelity)
  - **ISQ Q4_K_M**: $W_{\text{eff}} \approx 0.30 \cdot W_{\text{FP16}}$ (high compression)
- If already quantized (GGUF `Q4_K_M`, `Q8_0`, etc.), $W_{\text{eff}} = W_{\text{disk}}$.

### 4.2 GQA-Aware KV-Cache Budget
For a model with $L$ layers, $H_{\text{kv}}$ KV heads, head dimension $d_{\text{head}} = d_{\text{model}} / H_q$ (or explicit `head_dim`), context length $C$, concurrency $B$, and KV element size $b_{\text{kv}}$ (`2` bytes for F16, `1` byte for Q8_0, `0.5` bytes for Q4_0):

$$\text{KV}_{\text{bytes}}(C, B, b_{\text{kv}}) = 2 \cdot L \cdot H_{\text{kv}} \cdot d_{\text{head}} \cdot C \cdot B \cdot b_{\text{kv}}$$

### 4.3 Activation Scratchpad & OS Headroom
- Compute scratchpad reserve: $S_{\text{act}} = \max(256\text{ MiB}, 0.08 \cdot W_{\text{eff}})$
- OS / Desktop / Driver safety reserve:
  - GPU VRAM reserve: $\max(512\text{ MiB}, 0.10 \cdot M_{\text{vram,free}})$
  - System RAM reserve: $\max(1024\text{ MiB}, 0.15 \cdot M_{\text{ram,total}})$

### 4.4 GPU Layer Offloading & Context Adaptation
Let $M_{\text{gpu,budget}} = M_{\text{vram,free}} - \text{reserve}_{\text{vram}}$.
1. **Optimal Fit:** If $W_{\text{eff}} + \text{KV}(C_{\text{target}}) + S_{\text{act}} \le M_{\text{gpu,budget}}$, offload `gpu_layers = L` (`FitsGpuOptimal`).
2. **Context / KV Compression:** If weights fit in GPU but KV overflows, step KV precision `F16 -> Q8_0 -> Q4_0` and scale $C$ down cleanly across `[32768, 16384, 8192, 4096, 2048]`.
3. **Hybrid GPU+CPU Split:** If partial GPU exists, compute:
   $$L_{\text{gpu}} = \left\lfloor L \cdot \frac{\max(0, M_{\text{gpu,budget}} - \text{KV} - S_{\text{act}})}{W_{\text{eff}}} \right\rfloor$$
   and run remaining layers on CPU via `mmap` (`HybridGpuCpu`).
4. **CPU `mmap` Mode:** If no GPU or VRAM is insufficient, set `gpu_layers = 0`, verify $W_{\text{eff}} + \text{KV} + S_{\text{act}} \le M_{\text{ram,avail}}$ (or `mmap` page-cache streaming with warning if RAM < weight size), and set `threads = max(1, physical_cores - 1)` (`CpuMmapOnly`).

---

## 5. Model Lifecycle & Hot-Swap State Machine

```mermaid
stateDiagram-v2
    [*] --> Ingesting : File drop / Upload / Watcher
    Ingesting --> Inspecting : Stability & SHA-256 verified
    Inspecting --> Failed : Malformed header / Unsafe path
    Inspecting --> Configuring : GGUF/Safetensors parsed
    Configuring --> Loading : AutoConfigPlan approved
    Loading --> Ready : Backend warmed & registered
    Loading --> Failed : OOM / Backend init error
    Ready --> Draining : Reload / Delete / SIGTERM
    Draining --> Unloaded : In-flight active_requests == 0
    Failed --> Unloaded : Cleanup
```

- **Zero-Downtime Hot Swap:** Registry stores `Arc<RwLock<HashMap<ModelId, Arc<ModelEntry>>>>`. Replacing a model ID swaps the pointer atomically; existing SSE streams hold `Arc<ModelEntry>` and decrement an `AtomicUsize` active-request counter on drop.

---

## 6. Security & Inversion-Thinking Guardrails

| Failure / Attack Mode | Architectural Guardrail | Verification |
| :--- | :--- | :--- |
| **Path Traversal on Upload (`../../etc/passwd`)** | Reject any filename containing `/`, `\`, `..`, or null bytes; canonicalize inside sandboxed `models/` root | Adversarial unit & HTTP test |
| **Header OOM Bomb (Safetensors `header_len = u64::MAX`)** | Reject `header_len > 64 MiB` and `GGUF n_kv > 1_000_000` prior to buffer allocation | Adversarial binary fuzz/unit test |
| **Partial Download Ingestion** | Folder watcher requires `2x` consecutive identical `(len, mtime)` polls (`>= 1000 ms` stable) and ignores `.part`/`.tmp` suffixes | Watcher stability test |
| **Client Disconnect Resource Leak** | Streaming SSE task monitors receiver drop / `tokio::select!` cancellation and releases request permit immediately | Cancellation integration test |
| **Unbounded Concurrency OOM** | Per-model `tokio::sync::Semaphore` sized by solver's `max_concurrent_requests`; overflow returns HTTP `429` with `Retry-After` | Backpressure test |

---

## 7. API & CLI Contract

### 7.1 CLI Commands
- `dropinfer serve [--host 0.0.0.0] [--port 8080] [--models-dir ./models] [--max-upload-mb 32768]`
- `dropinfer inspect <path>` — prints JSON/human format report + `AutoConfigPlan` without starting server.
- `dropinfer bench <path> [--tokens 128]` — runs deterministic inference throughput benchmark.

### 7.2 HTTP Endpoints
- `GET /` — Embedded Drag-and-Drop Web Console (upload progress, hardware telemetry, auto-config breakdown, interactive streaming chat).
- `GET /v1/models` — OpenAI model list (`id`, `object`, `created`, `owned_by`, plus `dropinfer` auto-config extension).
- `POST /v1/chat/completions` — OpenAI-compatible JSON & SSE (`text/event-stream`) with `data: {"id":...,"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"..."},"finish_reason":null}]}` and final `data: [DONE]`.
- `POST /api/models/upload` — Multipart streaming upload (`file` field) directly into `models/` with instant inspection + load.
- `GET /api/models` / `DELETE /api/models/:id` — Inspect active/failed models, SHA-256, `AutoConfigPlan`, and unload cleanly.
- `GET /api/hardware` — Live CPU/ISA/RAM/GPU probe JSON.
- `GET /healthz` (`200 OK` if process alive) & `GET /readyz` (`200 OK` when registry initialized, `503` during shutdown drain).
- `GET /metrics` — Prometheus text exposition (`dropinfer_requests_total`, `dropinfer_active_requests`, `dropinfer_tokens_generated_total`, `dropinfer_models_loaded`, `dropinfer_upload_bytes_total`).

---

## 8. Tokenization Engine Specification

1. **Tokenizer Discovery Priority:**
   - **GGUF Embedded:** Reads `tokenizer.ggml.model` (`gpt2`/`llama`/`bert`), `tokenizer.ggml.tokens` (full vocabulary array), `tokenizer.ggml.merges`, `tokenizer.ggml.bos_token_id`, `tokenizer.ggml.eos_token_id`, and `tokenizer.chat_template`.
   - **Hugging Face `tokenizer.json`:** Parses `model.vocab` (`token -> id`), `model.merges`, and `added_tokens[]`, plus `tokenizer_config.json` (`bos_token`, `eos_token`, `chat_template`).
   - **Byte-Level BPE / Fallback:** Applies BPE merge ranks when merges are present, longest-prefix greedy vocabulary matching with byte-fallback (`<0xXX>`) otherwise, guaranteeing lossless round-trip encoding/decoding.
2. **Chat Template Engine:** Auto-detects `chatml` (`<|im_start|>`), `llama3` (`<|start_header_id|>`), `mistral` (`[INST]`), or `plain` (`Role: content`).

---

## 9. Drag-and-Drop Fine-Tuning Architecture

### 9.1 Dataset Auto-Detector & Normalizer
Supports streaming inspection of `.jsonl`, `.json`, and `.csv`:
- **OpenAI Chat (`messages`)**: `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`
- **Alpaca**: `{"instruction": "...", "input": "...", "output": "..."}`
- **ShareGPT**: `{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}`
- **Raw Text**: `{"text": "..."}` or plain-text lines.

### 9.2 Fine-Tuning Memory Solver
Given base model parameters $P$, active precision bytes $b_w$, LoRA trainable fraction $\rho \ll 1$ (typically $0.5\%$–$2\%$ of $P$), micro-batch $B$, sequence length $S$, layers $L$, hidden size $d$:

$$M_{\text{train}} = \underbrace{P \cdot b_w}_{\text{base weights}} + \underbrace{2 \cdot \rho P \cdot 4}_{\text{LoRA FP32 params + grads}} + \underbrace{8 \cdot \rho P}_{\text{AdamW } m,v} + \underbrace{B \cdot S \cdot L \cdot d \cdot 2}_{\text{activation checkpointing}}$$

If $M_{\text{train}}$ exceeds GPU VRAM, the solver automatically steps down `micro_batch_size`, enables **QLoRA 4-bit base (`b_w = 0.55`)**, reduces `max_seq_len`, or falls back to CPU LoRA (`CpuLora`).

### 9.3 Pure-Rust LoRA Adapter Trainer & Endpoints
- Executes real low-rank matrix adaptation $W' = W_0 + \frac{\alpha}{r} B A$ (`A ~ N(0, sigma)`, `B = 0`) with AdamW updates, cosine learning-rate decay, real decreasing cross-entropy/MSE training loss, and adapter checkpoint serialization (`adapter_config.json` + `adapter_weights.json`/`.safetensors`).
- **Endpoints:**
  - `POST /api/datasets/upload` — drag-and-drop dataset upload + automatic schema & token-distribution profiling.
  - `POST /api/finetune/plan` — preview auto-configured LoRA/QLoRA hyperparameters & memory budget.
  - `POST /api/finetune/jobs` — start background fine-tuning job (`model_id`, `dataset_id`, optional hyperparameter overrides).
  - `GET /api/finetune/jobs` & `GET /api/finetune/jobs/:id` — inspect live loss curve, step progress, and adapter artifacts.
  - `POST /api/finetune/jobs/:id/deploy` — hot-register the trained LoRA adapter as an immediately servable model ID!
  - `POST /v1/tokenize`, `POST /v1/detokenize`, `POST /v1/embeddings` — easy tokenization and embedding APIs.
