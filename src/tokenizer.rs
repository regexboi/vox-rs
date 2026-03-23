use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
struct TokenizerConfig {
    default_vocab_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct VocabEntry {
    rank: usize,
    token_bytes: String,
}

#[derive(Debug, Clone, Deserialize)]
struct SpecialTokenEntry {
    rank: usize,
    token_str: String,
    is_control: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct AudioMetadata {
    sampling_rate: usize,
    frame_rate: f32,
    transcription_delay_ms: f32,
    streaming_n_left_pad_tokens: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct TekkenFile {
    config: TokenizerConfig,
    vocab: Vec<VocabEntry>,
    special_tokens: Vec<SpecialTokenEntry>,
    audio: AudioMetadata,
}

#[derive(Debug, Clone)]
pub struct TokenizerAudioConfig {
    pub sampling_rate: usize,
    pub frame_rate: f32,
    pub transcription_delay_ms: f32,
    pub n_left_pad_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct TekkenTokenizer {
    vocab_size: usize,
    n_special: usize,
    vocab_bytes: Vec<Vec<u8>>,
    special_by_id: HashMap<u32, SpecialTokenEntry>,
    special_by_name: HashMap<String, u32>,
    pub audio: TokenizerAudioConfig,
}

impl TekkenTokenizer {
    pub fn from_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        let parsed: TekkenFile = serde_json::from_str(&raw)?;
        let vocab_size = parsed.config.default_vocab_size;
        let n_special = 1000usize;
        let mut vocab_bytes = Vec::with_capacity(parsed.vocab.len());
        for entry in parsed.vocab {
            let bytes = STANDARD
                .decode(entry.token_bytes.as_bytes())
                .with_context(|| format!("failed decoding token {}", entry.rank))?;
            vocab_bytes.push(bytes);
        }
        let mut special_by_id = HashMap::new();
        let mut special_by_name = HashMap::new();
        for token in parsed.special_tokens {
            special_by_name.insert(token.token_str.clone(), token.rank as u32);
            special_by_id.insert(token.rank as u32, token);
        }
        Ok(Self {
            vocab_size,
            n_special,
            vocab_bytes,
            special_by_id,
            special_by_name,
            audio: TokenizerAudioConfig {
                sampling_rate: parsed.audio.sampling_rate,
                frame_rate: parsed.audio.frame_rate,
                transcription_delay_ms: parsed.audio.transcription_delay_ms,
                n_left_pad_tokens: parsed.audio.streaming_n_left_pad_tokens,
            },
        })
    }

    pub fn bos_id(&self) -> u32 {
        1
    }

    pub fn eos_id(&self) -> u32 {
        2
    }

    pub fn special_token_id(&self, token: &str) -> Result<u32> {
        self.special_by_name
            .get(token)
            .copied()
            .with_context(|| format!("missing special token {token}"))
    }

    pub fn prompt_tokens(&self) -> Result<(Vec<u32>, usize)> {
        let streaming_pad = self.special_token_id("[STREAMING_PAD]")?;
        let token_ms = 1000.0 / self.audio.frame_rate.max(1.0);
        let n_delay_tokens = (self.audio.transcription_delay_ms / token_ms).round() as usize;
        let prefix_len = self.audio.n_left_pad_tokens + n_delay_tokens;
        let mut tokens = Vec::with_capacity(prefix_len + 1);
        tokens.push(self.bos_id());
        tokens.extend(std::iter::repeat_n(streaming_pad, prefix_len));
        Ok((tokens, n_delay_tokens))
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            if id as usize <= self.n_special - 1 || self.special_by_id.contains_key(&id) {
                continue;
            }
            let vocab_id = id as usize - self.n_special;
            let Some(token) = self.vocab_bytes.get(vocab_id) else {
                bail!(
                    "token id {id} maps to vocab index {vocab_id}, out of range for vocab {}",
                    self.vocab_size,
                );
            };
            bytes.extend_from_slice(token);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn decode_token(&self, id: u32) -> Result<String> {
        if let Some(special) = self.special_by_id.get(&id) {
            if special.is_control {
                return Ok(String::new());
            }
        }
        self.decode(&[id])
    }
}
