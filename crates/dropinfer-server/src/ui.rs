/// Embedded zero-dependency Drag-and-Drop Web Console served at `GET /`.
pub const CONSOLE_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DropInfer — Zero-Config Rust Model Host & Fine-Tuning Studio</title>
  <style>
    :root {
      --bg: #0b0f17;
      --panel: #131a26;
      --border: #253147;
      --accent: #38bdf8;
      --accent-2: #818cf8;
      --ok: #34d399;
      --warn: #fbbf24;
      --err: #f87171;
      --text: #e2e8f0;
      --muted: #94a3b8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }
    .wrap { max-width: 1160px; margin: 0 auto; padding: 24px 16px 56px; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 24px; border-bottom: 1px solid var(--border); padding-bottom: 16px;
    }
    h1 { margin: 0; font-size: 1.5rem; letter-spacing: -0.02em; }
    .tag {
      background: rgba(56,189,248,0.14); color: var(--accent);
      border: 1px solid rgba(56,189,248,0.35); padding: 4px 10px;
      border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }
    @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 12px; padding: 18px; margin-bottom: 18px;
    }
    .card h2 { margin: 0 0 12px; font-size: 1rem; color: #f8fafc; }
    .dropzone {
      border: 2px dashed var(--border); border-radius: 12px; padding: 24px 16px;
      text-align: center; cursor: pointer; transition: 0.18s ease;
      background: rgba(15, 23, 42, 0.45);
    }
    .dropzone.active { border-color: var(--accent); background: rgba(56,189,248,0.08); }
    .btn {
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #06101c; border: none; border-radius: 8px; padding: 9px 14px;
      font-weight: 700; cursor: pointer; font-size: 0.86rem;
    }
    .btn-ok {
      background: rgba(52,211,153,0.18); color: var(--ok);
      border: 1px solid rgba(52,211,153,0.45); border-radius: 6px;
      padding: 5px 10px; cursor: pointer; font-size: 0.78rem; font-weight: 600;
    }
    .btn-ghost {
      background: transparent; color: var(--err); border: 1px solid rgba(248,113,113,0.4);
      border-radius: 6px; padding: 4px 9px; cursor: pointer; font-size: 0.78rem;
    }
    progress { width: 100%; height: 8px; margin-top: 10px; display: none; }
    .kv { display: grid; grid-template-columns: 140px 1fr; gap: 6px; font-size: 0.88rem; }
    .muted { color: var(--muted); font-size: 0.85rem; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { text-align: left; padding: 9px 8px; border-bottom: 1px solid var(--border); }
    .badge { padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; }
    .ready { background: rgba(52,211,153,0.16); color: var(--ok); }
    .warn { background: rgba(251,191,36,0.16); color: var(--warn); }
    .chat-box {
      background: #090d14; border: 1px solid var(--border); border-radius: 10px;
      padding: 12px; min-height: 120px; max-height: 240px; overflow-y: auto;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.84rem;
      white-space: pre-wrap; margin-bottom: 10px;
    }
    .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    select, input[type="text"], textarea {
      background: #090d14; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 9px 11px; font-size: 0.86rem;
    }
    input[type="text"], textarea { flex: 1; }
    .tok-chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 10px; }
    .tok-chip {
      padding: 3px 7px; border-radius: 6px; font-family: monospace; font-size: 0.8rem;
      border: 1px solid var(--border); background: rgba(56,189,248,0.09);
    }
    code { color: var(--accent); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>DropInfer</h1>
        <div class="muted">Zero-Config Rust Model Host &bull; Tokenization &bull; Drag-and-Drop Fine-Tuning</div>
      </div>
      <div class="row">
        <span class="tag">Rust Control Plane</span>
        <span class="tag">GGUF + Safetensors + VLM</span>
        <span class="tag">LoRA / QLoRA Studio</span>
      </div>
    </header>

    <div class="grid">
      <div class="card" style="margin-bottom:0;">
        <h2>1. Drag &amp; Drop Model Weight File</h2>
        <div id="dropzone" class="dropzone">
          <div style="font-weight:600; margin-bottom:6px;">Drop <code>.gguf</code> or <code>.safetensors</code> here</div>
          <div class="muted" style="margin-bottom:12px;">Or place files directly inside your watched <code>models/</code> directory</div>
          <input id="fileInput" type="file" accept=".gguf,.safetensors" style="display:none" />
          <button class="btn" type="button" onclick="document.getElementById('fileInput').click()">Choose Model File</button>
          <progress id="uploadBar" value="0" max="100"></progress>
          <div id="uploadStatus" class="muted" style="margin-top:8px;"></div>
        </div>
      </div>

      <div class="card" style="margin-bottom:0;">
        <h2>2. Host Hardware Profile</h2>
        <div id="hwBox" class="kv"><span class="muted">Probing...</span></div>
      </div>
    </div>

    <div class="card">
      <h2>3. Auto-Configured Models</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Model ID</th>
              <th>Format / Quant</th>
              <th>State</th>
              <th>Solver Verdict</th>
              <th>Auto-Config</th>
              <th>Est. Memory</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody id="modelsBody">
            <tr><td colspan="7" class="muted">No models loaded yet. Drop a file above to begin.</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="grid">
      <div class="card" style="margin-bottom:0;">
        <h2>4. Streaming Chat Playground (<code>/v1/chat/completions</code>)</h2>
        <div class="row" style="margin-bottom:10px;">
          <select id="modelSelect"></select>
          <input id="promptInput" type="text" placeholder="Ask something..." value="Hello! Summarize your auto-configured runtime." />
          <button class="btn" type="button" onclick="sendChat()">Stream</button>
        </div>
        <div id="chatBox" class="chat-box">Waiting for prompt...</div>
      </div>

      <div class="card" style="margin-bottom:0;">
        <h2>5. Easy Tokenization Playground (<code>/v1/tokenize</code>)</h2>
        <div class="row" style="margin-bottom:8px;">
          <input id="tokInput" type="text" placeholder="Enter text to tokenize..." value="DropInfer runs zero-config Rust inference!" />
          <button class="btn" type="button" onclick="runTokenize()">Tokenize</button>
        </div>
        <div id="tokMeta" class="muted">Select a model and click Tokenize.</div>
        <div id="tokChips" class="tok-chips"></div>
      </div>
    </div>

    <div class="card">
      <h2>6. Drag &amp; Drop Fine-Tuning Studio (LoRA / QLoRA Auto-Trainer)</h2>
      <div class="grid" style="margin-bottom:12px;">
        <div id="dsDropzone" class="dropzone">
          <div style="font-weight:600; margin-bottom:6px;">Drop Training Dataset (<code>.jsonl</code>, <code>.json</code>, <code>.csv</code>, <code>.txt</code>)</div>
          <div class="muted" style="margin-bottom:10px;">Auto-detects OpenAI <code>messages</code>, Alpaca, ShareGPT, or raw text</div>
          <input id="dsInput" type="file" accept=".jsonl,.ndjson,.json,.csv,.txt" style="display:none" />
          <button class="btn" type="button" onclick="document.getElementById('dsInput').click()">Choose Dataset File</button>
          <div id="dsStatus" class="muted" style="margin-top:8px;"></div>
        </div>
        <div>
          <div class="row" style="margin-bottom:8px;">
            <select id="ftModelSelect" style="flex:1;"></select>
            <select id="ftDatasetSelect" style="flex:1;"></select>
          </div>
          <div class="row" style="margin-bottom:8px;">
            <input id="ftOutputName" type="text" placeholder="Optional fine-tuned model ID (e.g. my-model-sft)" />
            <button class="btn" type="button" onclick="previewFtPlan()">Auto-Plan</button>
            <button class="btn" type="button" onclick="startFinetune()">Start Fine-Tune</button>
          </div>
          <div id="ftPlanBox" class="muted">Drop a dataset to auto-solve LoRA/QLoRA hyperparameters.</div>
        </div>
      </div>
      <table>
        <thead>
          <tr>
            <th>Job ID</th>
            <th>Base &rarr; Output</th>
            <th>Method / Rank</th>
            <th>Status</th>
            <th>Progress</th>
            <th>Latest Loss</th>
            <th>Deploy</th>
          </tr>
        </thead>
        <tbody id="ftJobsBody">
          <tr><td colspan="7" class="muted">No fine-tuning jobs started yet.</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <script>
    const fmtBytes = (b) => {
      if (!b) return '0 B';
      const u = ['B','KiB','MiB','GiB','TiB'];
      const i = Math.floor(Math.log(b)/Math.log(1024));
      return (b / Math.pow(1024, i)).toFixed(2) + ' ' + u[i];
    };

    async function loadHardware() {
      const res = await fetch('/api/hardware');
      const hw = await res.json();
      const gpuText = hw.gpus.length
        ? hw.gpus.map(g => `${g.name} (${fmtBytes(g.free_vram_bytes)} free)`).join(', ')
        : 'None detected (CPU mmap mode)';
      document.getElementById('hwBox').innerHTML = `
        <span class="muted">OS / Arch</span><span>${hw.os} / ${hw.arch}</span>
        <span class="muted">CPU Cores</span><span>${hw.cpu_logical_cores} (${hw.cpu_isa_features.join(', ') || 'baseline'})</span>
        <span class="muted">RAM Available</span><span>${fmtBytes(hw.available_ram_bytes)} / ${fmtBytes(hw.total_ram_bytes)}</span>
        <span class="muted">GPU Devices</span><span>${gpuText}</span>
      `;
    }

    async function loadModels() {
      const res = await fetch('/api/models');
      const models = await res.json();
      const tbody = document.getElementById('modelsBody');
      const sel = document.getElementById('modelSelect');
      const ftSel = document.getElementById('ftModelSelect');
      const prev = sel.value;
      const ftPrev = ftSel.value;

      if (!models.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="muted">No models loaded yet. Drop a file above to begin.</td></tr>';
        sel.innerHTML = '<option value="">No models ready</option>';
        ftSel.innerHTML = '<option value="">No base models</option>';
        return;
      }

      tbody.innerHTML = models.map(m => {
        const p = m.plan;
        const meta = m.metadata;
        const badgeClass = m.state === 'ready' ? 'ready' : 'warn';
        const isq = p.isq_quant ? ` | ISQ ${p.isq_quant}` : '';
        return `<tr>
          <td><strong>${m.id}</strong><br><span class="muted">${meta.architecture}${meta.is_multimodal ? ' (VLM)' : ''}</span></td>
          <td>${meta.format.toUpperCase()} / ${meta.quantization}</td>
          <td><span class="badge ${badgeClass}">${m.state}</span></td>
          <td>${p.fit_verdict}</td>
          <td>${p.recommended_backend} | gpu=${p.gpu_layers}/${p.total_layers} | ctx=${p.recommended_ctx_len}${isq}</td>
          <td>${fmtBytes(p.memory_breakdown.total_estimated_bytes)}</td>
          <td><button class="btn-ghost" onclick="unloadModel('${m.id}')">Unload</button></td>
        </tr>`;
      }).join('');

      const opts = models.map(m => `<option value="${m.id}">${m.id}</option>`).join('');
      sel.innerHTML = opts;
      ftSel.innerHTML = opts;
      if (prev && models.some(m => m.id === prev)) sel.value = prev;
      if (ftPrev && models.some(m => m.id === ftPrev)) ftSel.value = ftPrev;
    }

    async function loadDatasets() {
      const res = await fetch('/api/datasets');
      const list = await res.json();
      const sel = document.getElementById('ftDatasetSelect');
      const prev = sel.value;
      if (!list.length) {
        sel.innerHTML = '<option value="">No datasets uploaded</option>';
        return;
      }
      sel.innerHTML = list.map(d => `<option value="${d.id}">${d.id} (${d.schema}, ${d.valid_rows} rows, p95=${d.p95_tokens}t)</option>`).join('');
      if (prev && list.some(d => d.id === prev)) sel.value = prev;
    }

    async function loadFinetuneJobs() {
      const res = await fetch('/api/finetune/jobs');
      const jobs = await res.json();
      const tbody = document.getElementById('ftJobsBody');
      if (!jobs.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="muted">No fine-tuning jobs started yet.</td></tr>';
        return;
      }
      tbody.innerHTML = jobs.map(j => {
        const pct = j.total_steps ? Math.round((j.current_step / j.total_steps) * 100) : 0;
        const lossStr = j.latest_loss !== null ? j.latest_loss.toFixed(5) : '-';
        const deployBtn = j.status === 'completed'
          ? (j.deployed ? '<span class="badge ready">deployed</span>' : `<button class="btn-ok" onclick="deployFt('${j.job_id}')">Hot-Deploy</button>`)
          : '-';
        return `<tr>
          <td><code>${j.job_id}</code></td>
          <td>${j.base_model_id} &rarr; <strong>${j.output_model_id}</strong></td>
          <td>${j.plan.method} (r=${j.plan.lora_rank})</td>
          <td><span class="badge ${j.status === 'completed' ? 'ready' : 'warn'}">${j.status}</span></td>
          <td>${j.current_step}/${j.total_steps} (${pct}%)</td>
          <td>${lossStr}</td>
          <td>${deployBtn}</td>
        </tr>`;
      }).join('');
    }

    async function unloadModel(id) {
      await fetch(`/api/models/${encodeURIComponent(id)}`, { method: 'DELETE' });
      await loadModels();
    }

    function uploadFile(file) {
      const bar = document.getElementById('uploadBar');
      const status = document.getElementById('uploadStatus');
      bar.style.display = 'block';
      bar.value = 0;
      status.textContent = `Uploading ${file.name}...`;
      const form = new FormData();
      form.append('file', file);
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/models/upload');
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) bar.value = Math.round((e.loaded / e.total) * 100);
      };
      xhr.onload = async () => {
        bar.style.display = 'none';
        if (xhr.status >= 200 && xhr.status < 300) {
          const rec = JSON.parse(xhr.responseText);
          status.textContent = `Ready: ${rec.id} (${rec.plan.fit_verdict})`;
          await loadModels();
        } else {
          status.textContent = `Upload failed (${xhr.status}): ${xhr.responseText}`;
        }
      };
      xhr.send(form);
    }

    async function uploadDataset(file) {
      const status = document.getElementById('dsStatus');
      status.textContent = `Inspecting dataset ${file.name}...`;
      const form = new FormData();
      const modelId = document.getElementById('ftModelSelect').value;
      if (modelId) form.append('model_id', modelId);
      form.append('file', file);
      const res = await fetch('/api/datasets/upload', { method: 'POST', body: form });
      const data = await res.json();
      if (res.ok) {
        status.textContent = `Loaded '${data.id}': schema=${data.schema}, rows=${data.valid_rows}, p95=${data.p95_tokens} tokens`;
        await loadDatasets();
      } else {
        status.textContent = `Dataset error: ${data.error}`;
      }
    }

    async function previewFtPlan() {
      const model_id = document.getElementById('ftModelSelect').value;
      const dataset_id = document.getElementById('ftDatasetSelect').value;
      const box = document.getElementById('ftPlanBox');
      if (!model_id || !dataset_id) { box.textContent = 'Select both a base model and dataset.'; return; }
      const res = await fetch('/api/finetune/plan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_id, dataset_id })
      });
      const p = await res.json();
      box.textContent = res.ok
        ? `Plan: ${p.method} (${p.fit_verdict}) | rank=${p.lora_rank}, batch=${p.micro_batch_size}x${p.gradient_accumulation_steps}, seq=${p.max_seq_len}, est=${fmtBytes(p.memory_breakdown.total_estimated_bytes)}`
        : p.error;
    }

    async function startFinetune() {
      const model_id = document.getElementById('ftModelSelect').value;
      const dataset_id = document.getElementById('ftDatasetSelect').value;
      const output_name = document.getElementById('ftOutputName').value.trim() || undefined;
      if (!model_id || !dataset_id) return;
      await fetch('/api/finetune/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_id, dataset_id, output_name })
      });
      await loadFinetuneJobs();
    }

    async function deployFt(jobId) {
      await fetch(`/api/finetune/jobs/${encodeURIComponent(jobId)}/deploy`, { method: 'POST' });
      await loadModels();
      await loadFinetuneJobs();
    }

    async function runTokenize() {
      const model = document.getElementById('modelSelect').value;
      const text = document.getElementById('tokInput').value;
      const meta = document.getElementById('tokMeta');
      const chips = document.getElementById('tokChips');
      if (!model) { meta.textContent = 'Drop/upload a model first.'; return; }
      const res = await fetch('/v1/tokenize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model, text })
      });
      const data = await res.json();
      if (!res.ok) { meta.textContent = data.error; return; }
      meta.textContent = `Tokens: ${data.count} | Context: ${data.context_usage_pct}% of ${data.context_length} | Source: ${data.tokenizer_source} (${data.chat_style})`;
      chips.innerHTML = data.tokens.map(t => `<span class="tok-chip" title="id=${t.id}">${t.text.replace(/</g,'&lt;')} <small class="muted">#${t.id}</small></span>`).join('');
    }

    async function sendChat() {
      const model = document.getElementById('modelSelect').value;
      const prompt = document.getElementById('promptInput').value;
      const box = document.getElementById('chatBox');
      if (!model) { box.textContent = 'Drop/upload a model first.'; return; }
      box.textContent = '';

      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model, stream: true, messages: [{ role: 'user', content: prompt }] })
      });
      if (!res.ok) { box.textContent = await res.text(); return; }

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const payload = line.slice(6).trim();
          if (payload === '[DONE]') return;
          try {
            const obj = JSON.parse(payload);
            const delta = obj.choices?.[0]?.delta?.content;
            if (delta) box.textContent += delta;
          } catch {}
        }
      }
    }

    const dz = document.getElementById('dropzone');
    dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('active'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('active'));
    dz.addEventListener('drop', (e) => {
      e.preventDefault(); dz.classList.remove('active');
      if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
    });
    document.getElementById('fileInput').addEventListener('change', (e) => {
      if (e.target.files.length) uploadFile(e.target.files[0]);
    });

    const dsDz = document.getElementById('dsDropzone');
    dsDz.addEventListener('dragover', (e) => { e.preventDefault(); dsDz.classList.add('active'); });
    dsDz.addEventListener('dragleave', () => dsDz.classList.remove('active'));
    dsDz.addEventListener('drop', (e) => {
      e.preventDefault(); dsDz.classList.remove('active');
      if (e.dataTransfer.files.length) uploadDataset(e.dataTransfer.files[0]);
    });
    document.getElementById('dsInput').addEventListener('change', (e) => {
      if (e.target.files.length) uploadDataset(e.target.files[0]);
    });

    loadHardware();
    loadModels();
    loadDatasets();
    loadFinetuneJobs();
    setInterval(() => { loadModels(); loadDatasets(); loadFinetuneJobs(); }, 2500);
  </script>
</body>
</html>
"#;
