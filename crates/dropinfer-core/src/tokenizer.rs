use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

use crate::format::ModelMetadata;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerSource {
    HuggingFaceJson,
    GgufEmbedded,
    ByteFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatTemplateStyle {
    ChatMl,
    Llama3,
    Mistral,
    Plain,
}

/// Zero-config unified tokenizer supporting HuggingFace `tokenizer.json`,
/// GGUF embedded vocabularies, BPE merges, and lossless byte fallback.
#[derive(Debug, Clone)]
pub struct TokenizerEngine {
    pub source: TokenizerSource,
    pub chat_style: ChatTemplateStyle,
    pub bos_token: String,
    pub eos_token: String,
    token_to_id: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    bpe_ranks: HashMap<(String, String), usize>,
    max_token_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenInfo {
    pub id: u32,
    pub text: String,
}

impl TokenizerEngine {
    /// Discover and load the best available tokenizer for a model automatically.
    pub fn from_model(model_path: &Path, meta: &ModelMetadata) -> Self {
        if let Some(parent) = model_path.parent() {
            let hf_tok = parent.join("tokenizer.json");
            if hf_tok.is_file() {
                if let Some(engine) = Self::try_load_hf_json(&hf_tok, parent, meta) {
                    return engine;
                }
            }
        }

        if !meta.sample_vocab.is_empty() {
            return Self::from_vocab_list(&meta.sample_vocab, meta);
        }

        Self::byte_fallback(meta)
    }

    fn try_load_hf_json(
        tok_path: &Path,
        parent: &Path,
        meta: &ModelMetadata,
    ) -> Option<Self> {
        let raw = std::fs::read(tok_path).ok()?;
        let root: Value = serde_json::from_slice(&raw).ok()?;

        let mut token_to_id = HashMap::new();
        let mut id_to_token = HashMap::new();
        let mut max_token_len = 1usize;

        if let Some(vocab) = root
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| v.as_object())
        {
            for (tok, id_val) in vocab {
                if let Some(id) = id_val.as_u64() {
                    let id32 = id as u32;
                    max_token_len = max_token_len.max(tok.len());
                    token_to_id.insert(tok.clone(), id32);
                    id_to_token.insert(id32, tok.clone());
                }
            }
        }

        if let Some(added) = root.get("added_tokens").and_then(|a| a.as_array()) {
            for item in added {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(|v| v.as_str()),
                    item.get("id").and_then(|v| v.as_u64()),
                ) {
                    let id32 = id as u32;
                    max_token_len = max_token_len.max(content.len());
                    token_to_id.insert(content.to_string(), id32);
                    id_to_token.insert(id32, content.to_string());
                }
            }
        }

        if token_to_id.is_empty() {
            return None;
        }

        let mut bpe_ranks = HashMap::new();
        if let Some(merges) = root
            .get("model")
            .and_then(|m| m.get("merges"))
            .and_then(|m| m.as_array())
        {
            for (rank, entry) in merges.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = entry.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        let mut template_hint = meta.chat_template.clone().unwrap_or_default();
        let mut bos_token = "<bos>".to_string();
        let mut eos_token = "<eos>".to_string();

        let tok_cfg = parent.join("tokenizer_config.json");
        if tok_cfg.is_file() {
            if let Ok(cfg_bytes) = std::fs::read(&tok_cfg) {
                if let Ok(cfg) = serde_json::from_slice::<Value>(&cfg_bytes) {
                    if let Some(t) = cfg.get("chat_template").and_then(|v| v.as_str()) {
                        template_hint = t.to_string();
                    }
                    if let Some(b) = cfg.get("bos_token").and_then(|v| v.as_str()) {
                        bos_token = b.to_string();
                    }
                    if let Some(e) = cfg.get("eos_token").and_then(|v| v.as_str()) {
                        eos_token = e.to_string();
                    }
                }
            }
        }

        let chat_style = detect_chat_style(&template_hint, &meta.architecture);
        Some(Self {
            source: TokenizerSource::HuggingFaceJson,
            chat_style,
            bos_token,
            eos_token,
            token_to_id,
            id_to_token,
            bpe_ranks,
            max_token_len,
        })
    }

    fn from_vocab_list(vocab: &[String], meta: &ModelMetadata) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab.len() + 256);
        let mut id_to_token = HashMap::with_capacity(vocab.len() + 256);
        let mut max_token_len = 1usize;

        for (idx, tok) in vocab.iter().enumerate() {
            let id = idx as u32;
            max_token_len = max_token_len.max(tok.len());
            token_to_id.insert(tok.clone(), id);
            id_to_token.insert(id, tok.clone());
        }

        // Ensure byte-level fallback slots exist after embedded vocabulary for lossless roundtrip.
        let byte_base = vocab.len() as u32 + 1024;
        for b in 0u32..=255 {
            let byte_tok = format!("<0x{b:02X}>");
            if !token_to_id.contains_key(&byte_tok) {
                let id = byte_base + b;
                token_to_id.insert(byte_tok.clone(), id);
                id_to_token.insert(id, byte_tok);
            }
        }

        let bos_token = meta
            .bos_token_id
            .and_then(|id| id_to_token.get(&id).cloned())
            .unwrap_or_else(|| "<bos>".to_string());
        let eos_token = meta
            .eos_token_id
            .and_then(|id| id_to_token.get(&id).cloned())
            .unwrap_or_else(|| "<eos>".to_string());
        let chat_style = detect_chat_style(
            meta.chat_template.as_deref().unwrap_or(""),
            &meta.architecture,
        );

        Self {
            source: TokenizerSource::GgufEmbedded,
            chat_style,
            bos_token,
            eos_token,
            token_to_id,
            id_to_token,
            bpe_ranks: HashMap::new(),
            max_token_len,
        }
    }

    /// Pure byte-level fallback tokenizer guaranteeing lossless encoding/decoding.
    pub fn byte_fallback(meta: &ModelMetadata) -> Self {
        let mut token_to_id = HashMap::with_capacity(260);
        let mut id_to_token = HashMap::with_capacity(260);
        for b in 0u32..=255 {
            let tok = format!("<0x{b:02X}>");
            token_to_id.insert(tok.clone(), b);
            id_to_token.insert(b, tok);
        }
        token_to_id.insert("<bos>".to_string(), 256);
        id_to_token.insert(256, "<bos>".to_string());
        token_to_id.insert("<eos>".to_string(), 257);
        id_to_token.insert(257, "<eos>".to_string());

        Self {
            source: TokenizerSource::ByteFallback,
            chat_style: detect_chat_style(
                meta.chat_template.as_deref().unwrap_or(""),
                &meta.architecture,
            ),
            bos_token: "<bos>".to_string(),
            eos_token: "<eos>".to_string(),
            token_to_id,
            id_to_token,
            bpe_ranks: HashMap::new(),
            max_token_len: 6,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Encode UTF-8 text into token IDs using BPE merges (when available) or greedy longest-match + byte fallback.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }

        if !self.bpe_ranks.is_empty() {
            return self.encode_bpe(text);
        }

        let mut ids = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;

        while i < bytes.len() {
            let mut matched = None;
            if self.source != TokenizerSource::ByteFallback {
                let max_end = (i + self.max_token_len).min(bytes.len());
                // Find longest valid UTF-8 slice present in vocab (excluding synthetic <0x..> markers).
                for end in (i + 1..=max_end).rev() {
                    if let Ok(sub) = std::str::from_utf8(&bytes[i..end]) {
                        if !sub.starts_with("<0x") {
                            if let Some(&id) = self.token_to_id.get(sub) {
                                matched = Some((id, end - i));
                                break;
                            }
                        }
                    }
                }
            }

            if let Some((id, step)) = matched {
                ids.push(id);
                i += step;
            } else {
                let byte_tok = format!("<0x{:02X}>", bytes[i]);
                if let Some(&id) = self.token_to_id.get(&byte_tok) {
                    ids.push(id);
                } else {
                    ids.push(bytes[i] as u32);
                }
                i += 1;
            }
        }
        ids
    }

    fn encode_bpe(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for piece in text.split_inclusive(char::is_whitespace) {
            if let Some(&exact) = self.token_to_id.get(piece) {
                out.push(exact);
                continue;
            }
            let mut parts: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
            while parts.len() > 1 {
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for idx in 0..parts.len() - 1 {
                    if let Some(&rank) = self.bpe_ranks.get(&(parts[idx].clone(), parts[idx + 1].clone())) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(idx);
                        }
                    }
                }
                let Some(idx) = best_idx else { break };
                let merged = format!("{}{}", parts[idx], parts[idx + 1]);
                parts[idx] = merged;
                parts.remove(idx + 1);
            }
            for p in parts {
                if let Some(&id) = self.token_to_id.get(&p) {
                    out.push(id);
                } else {
                    for &b in p.as_bytes() {
                        let byte_tok = format!("<0x{b:02X}>");
                        if let Some(&id) = self.token_to_id.get(&byte_tok) {
                            out.push(id);
                        } else {
                            out.push(b as u32);
                        }
                    }
                }
            }
        }
        out
    }

    /// Decode token IDs back into UTF-8 text losslessly.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw_bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if let Some(tok) = self.id_to_token.get(&id) {
                if let Some(hex_byte) = parse_byte_token(tok) {
                    raw_bytes.push(hex_byte);
                } else {
                    raw_bytes.extend_from_slice(tok.as_bytes());
                }
            } else if id <= 255 {
                raw_bytes.push(id as u8);
            }
        }
        String::from_utf8_lossy(&raw_bytes).to_string()
    }

    /// Return token IDs paired with their human-readable token text.
    pub fn tokenize_with_strings(&self, text: &str) -> Vec<TokenInfo> {
        self.encode(text)
            .into_iter()
            .map(|id| {
                let text = self
                    .id_to_token
                    .get(&id)
                    .cloned()
                    .unwrap_or_else(|| format!("<unk:{id}>"));
                TokenInfo { id, text }
            })
            .collect()
    }

    /// Render OpenAI role/content messages using the detected model chat template.
    pub fn render_chat(&self, messages: &[(String, String)]) -> String {
        let mut out = String::new();
        match self.chat_style {
            ChatTemplateStyle::ChatMl => {
                for (role, content) in messages {
                    out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
                }
                out.push_str("<|im_start|>assistant\n");
            }
            ChatTemplateStyle::Llama3 => {
                out.push_str("<|begin_of_text|>");
                for (role, content) in messages {
                    out.push_str(&format!(
                        "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
                    ));
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            ChatTemplateStyle::Mistral => {
                for (role, content) in messages {
                    if role == "user" || role == "system" {
                        out.push_str(&format!("[INST] {content} [/INST]"));
                    } else {
                        out.push_str(&format!(" {content}</s>"));
                    }
                }
            }
            ChatTemplateStyle::Plain => {
                for (role, content) in messages {
                    out.push_str(&format!("{role}: {content}\n"));
                }
                out.push_str("assistant: ");
            }
        }
        out
    }
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

fn detect_chat_style(template: &str, arch: &str) -> ChatTemplateStyle {
    if template.contains("<|im_start|>") {
        return ChatTemplateStyle::ChatMl;
    }
    if template.contains("<|start_header_id|>") {
        return ChatTemplateStyle::Llama3;
    }
    if template.contains("[INST]") {
        return ChatTemplateStyle::Mistral;
    }
    let lower = arch.to_ascii_lowercase();
    if lower.contains("qwen") {
        ChatTemplateStyle::ChatMl
    } else if lower.contains("mistral") {
        ChatTemplateStyle::Mistral
    } else if lower.contains("llama") {
        ChatTemplateStyle::Llama3
    } else {
        ChatTemplateStyle::Plain
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::ModelFormat;
    use std::collections::BTreeMap;

    fn dummy_meta(vocab: Vec<&str>, template: Option<&str>) -> ModelMetadata {
        ModelMetadata {
            format: ModelFormat::Gguf,
            name: "TokTest".into(),
            architecture: "qwen2".into(),
            quantization: "Q8_0".into(),
            is_quantized: true,
            is_multimodal: false,
            is_vision_projector: false,
            parameter_count: 100,
            weight_bytes: 100,
            file_bytes: 200,
            tensor_count: 1,
            n_layers: 2,
            hidden_size: 64,
            n_heads: 4,
            n_kv_heads: 4,
            context_length: 4096,
            vocab_size: vocab.len() as u32,
            alignment: 32,
            data_offset: 64,
            dtype_breakdown: BTreeMap::new(),
            sample_vocab: vocab.into_iter().map(|s| s.to_string()).collect(),
            chat_template: template.map(|s| s.to_string()),
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            merges_count: 0,
            companion_files: Vec::new(),
        }
    }

    #[test]
    fn gguf_embedded_vocab_and_lossless_roundtrip() {
        let meta = dummy_meta(vec!["<bos>", "<eos>", "hello", " world", "rust"], None);
        let tok = TokenizerEngine::from_model(Path::new("nonexistent.gguf"), &meta);
        assert_eq!(tok.source, TokenizerSource::GgufEmbedded);
        assert_eq!(tok.chat_style, ChatTemplateStyle::ChatMl);

        let text = "hello world! rust 🚀";
        let ids = tok.encode(text);
        assert!(ids.contains(&2)); // "hello"
        assert!(ids.contains(&3)); // " world"
        assert!(ids.contains(&4)); // "rust"
        assert_eq!(tok.decode(&ids), text);
    }

    #[test]
    fn hf_tokenizer_json_with_bpe_merges_and_chat_template() {
        let dir = std::env::temp_dir().join("dropinfer_hf_tok_test");
        let _ = std::fs::create_dir_all(&dir);
        let tok_json = serde_json::json!({
            "model": {
                "vocab": { "h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "ll": 5, "hell": 6, "hello": 7 },
                "merges": ["h e", "l l", "he ll", "hell o"]
            }
        });
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok_json).unwrap()).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template": "{% for m in messages %}<|start_header_id|>{{m.role}}{% endfor %}"}"#,
        )
        .unwrap();

        let meta = dummy_meta(vec![], None);
        let tok = TokenizerEngine::from_model(&dir.join("model.safetensors"), &meta);
        assert_eq!(tok.source, TokenizerSource::HuggingFaceJson);
        assert_eq!(tok.chat_style, ChatTemplateStyle::Llama3);
        assert_eq!(tok.encode("hello"), vec![7]);
        assert_eq!(tok.decode(&[7]), "hello");

        let rendered = tok.render_chat(&[("user".into(), "hi".into())]);
        assert!(rendered.contains("<|start_header_id|>user<|end_header_id|>"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
