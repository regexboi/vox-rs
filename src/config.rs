use anyhow::Result;
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    pub group_size: usize,
    pub bits: usize,
    pub mode: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub norm_eps: f64,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub tied_embeddings: bool,
    #[serde(default)]
    pub ada_rms_norm_t_cond: bool,
    #[serde(default = "default_cond_dim")]
    pub ada_rms_norm_t_cond_dim: usize,
}

fn default_cond_dim() -> usize {
    32
}

#[derive(Debug, Clone, Deserialize)]
pub struct AudioEncodingArgs {
    pub sampling_rate: usize,
    pub frame_rate: f32,
    pub num_mel_bins: usize,
    pub hop_length: usize,
    pub window_size: usize,
    #[serde(default)]
    pub global_log_mel_max: Option<f32>,
    pub transcription_format: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EncoderConfig {
    pub audio_encoding_args: AudioEncodingArgs,
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub use_biases: bool,
    pub rope_theta: f32,
    pub causal: bool,
    pub norm_eps: f64,
    pub sliding_window: usize,
    pub downsample_factor: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub decoder: DecoderConfig,
    pub encoder_args: EncoderConfig,
    pub quantization: QuantizationConfig,
}

impl ModelConfig {
    pub fn from_path(path: &Path) -> Result<Self> {
        Ok(serde_json::from_str(&fs::read_to_string(path)?)?)
    }
}
