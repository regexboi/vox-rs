pub mod audio;
pub mod config;
mod metal_affine;
mod metal_conv;
pub mod model;
pub mod stream;
pub mod tokenizer;

use anyhow::{Result, bail};
use audio::pad_audio;
use candle_core::{DType, Device, IndexOp, Tensor};
use model::VoxtralRealtime;
use rand::Rng;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizer::TekkenTokenizer;

const N_LEFT_PAD_TOKENS: usize = 32;
const N_RIGHT_PAD_TOKENS: usize = 17;
pub const DEFAULT_MODEL_REPO_ID: &str = "mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit";

#[derive(Debug)]
pub struct Runtime {
    pub model: VoxtralRealtime,
    pub tokenizer: TekkenTokenizer,
}

impl Runtime {
    pub fn load(model_path: impl AsRef<Path>, use_cpu: bool) -> Result<Self> {
        let model_dir = model_path.as_ref();
        let timing = env_flag("VOX_RS_TIMING", "VOXMLX_RS_TIMING");
        let started = Instant::now();
        let device = select_device(use_cpu)?;
        let dtype = if env_flag("VOX_RS_F32", "VOXMLX_RS_F32") {
            DType::F32
        } else {
            DType::F16
        };
        let model = VoxtralRealtime::load(model_dir, &device, dtype)?;
        let tokenizer = TekkenTokenizer::from_path(&model_dir.join("tekken.json"))?;
        if timing {
            eprintln!(
                "timing: runtime_load={:.3}s",
                started.elapsed().as_secs_f64()
            );
        }
        Ok(Self { model, tokenizer })
    }
}

pub fn select_device(use_cpu: bool) -> Result<Device> {
    if use_cpu {
        return Ok(Device::Cpu);
    }
    #[cfg(feature = "metal")]
    {
        return Ok(Device::new_metal(0)?);
    }
    #[allow(unreachable_code)]
    Ok(Device::Cpu)
}

pub(crate) fn sample_token(logits: &Tensor, temperature: f64) -> Result<u32> {
    let last = logits.i((0, logits.dim(1)? - 1))?;
    if temperature <= 0.0 {
        return Ok(last.argmax(0)?.to_scalar::<u32>()?);
    }
    let scaled = (last.to_dtype(DType::F32)? / temperature)?;
    let probs = candle_nn::ops::softmax(&scaled, 0)?;
    let probs = probs.to_vec1::<f32>()?;
    let mut rng = rand::rng();
    let draw = rng.random::<f32>();
    let mut cdf = 0.0;
    for (idx, p) in probs.iter().enumerate() {
        cdf += *p;
        if draw <= cdf {
            return Ok(idx as u32);
        }
    }
    Ok((probs.len() - 1) as u32)
}

pub fn transcribe(
    audio_path: impl AsRef<Path>,
    model_path: impl AsRef<Path>,
    temperature: f64,
    use_cpu: bool,
) -> Result<String> {
    let runtime = Runtime::load(model_path, use_cpu)?;
    transcribe_with_runtime(&runtime, audio_path, temperature)
}

pub fn transcribe_with_runtime(
    runtime: &Runtime,
    audio_path: impl AsRef<Path>,
    temperature: f64,
) -> Result<String> {
    let debug = env_flag("VOX_RS_DEBUG", "VOXMLX_RS_DEBUG");
    let no_cache = env_flag("VOX_RS_NO_CACHE", "VOXMLX_RS_NO_CACHE");
    let timing = env_flag("VOX_RS_TIMING", "VOXMLX_RS_TIMING");
    let started = Instant::now();
    let audio = audio::load_audio(audio_path.as_ref())?;
    let audio = pad_audio(&audio, N_LEFT_PAD_TOKENS, N_RIGHT_PAD_TOKENS);
    let (mel, frames) = audio::log_mel_spectrogram(&audio)?;
    let mel_done = Instant::now();
    if debug {
        let mel_min = mel.iter().copied().fold(f32::INFINITY, f32::min);
        let mel_max = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mel_mean = if mel.is_empty() {
            0.0
        } else {
            mel.iter().copied().sum::<f32>() / mel.len() as f32
        };
        eprintln!("debug: mel_stats min={mel_min} max={mel_max} mean={mel_mean}");
        let head_cols = frames.min(8);
        let mut head = Vec::new();
        for row in 0..2.min(audio::N_MELS) {
            let start = row * frames;
            head.push(mel[start..start + head_cols].to_vec());
        }
        eprintln!("debug: mel_head={head:?}");
    }
    let mel = Tensor::from_vec(
        audio::mel_to_nchw(&mel, frames)?,
        (audio::N_MELS, frames),
        runtime.model.token_embedding_weight().device(),
    )?
    .to_dtype(runtime.model.dtype)?;
    if debug {
        let conv = runtime.model.debug_conv_from_mel(&mel)?;
        let conv_min = conv
            .min(0)?
            .min(0)?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()?;
        let conv_max = conv
            .max(0)?
            .max(0)?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()?;
        let conv_head = conv
            .i((0..2, 0..8))?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        eprintln!(
            "debug: conv_stats min={} max={} head={conv_head:?}",
            conv_min, conv_max,
        );

        let q0 = runtime.model.debug_encoder_q0_from_mel(&mel)?;
        let q0_min = q0
            .min(0)?
            .min(0)?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()?;
        let q0_max = q0
            .max(0)?
            .max(0)?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()?;
        let q0_head = q0.i((0..2, 0..8))?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        eprintln!(
            "debug: q0_stats min={} max={} head={q0_head:?}",
            q0_min, q0_max,
        );
    }
    let audio_embeds = runtime.model.encode_from_mel(&mel)?;
    let encode_done = Instant::now();
    if debug {
        let embed_min = audio_embeds
            .min(0)?
            .min(0)?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()?;
        let embed_max = audio_embeds
            .max(0)?
            .max(0)?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()?;
        let embed_head = audio_embeds
            .i((0..2, 0..8))?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        eprintln!(
            "debug: audio_embed_stats min={} max={} head={embed_head:?}",
            embed_min, embed_max
        );
    }
    let n_audio = audio_embeds.dim(0)?;

    let (prompt_tokens, n_delay_tokens) = runtime.tokenizer.prompt_tokens()?;
    let prefix_len = prompt_tokens.len();
    if debug {
        eprintln!(
            "debug: audio_samples={} mel_frames={} n_audio={} prefix_len={} n_delay={}",
            audio.len(),
            frames,
            n_audio,
            prefix_len,
            n_delay_tokens
        );
    }
    if prefix_len > n_audio {
        bail!("audio produced only {n_audio} tokens, need prefix length {prefix_len}");
    }
    let decoder_cond = runtime.model.prepare_decoder_condition(n_delay_tokens)?;
    let prompt_ids = Tensor::from_slice(
        &prompt_tokens,
        (1, prompt_tokens.len()),
        runtime.model.token_embedding_weight().device(),
    )?;
    let text_embeds = runtime.model.embed_tokens(&prompt_ids)?.i(0)?;
    let prefix_audio = audio_embeds.narrow(0, 0, prefix_len)?;
    let prefix_embeds = (text_embeds + prefix_audio)?.unsqueeze(0)?;

    let mut cache = if no_cache {
        None
    } else {
        Some(runtime.model.decoder_cache())
    };
    let mut full_embeds = if no_cache {
        Some(prefix_embeds.clone())
    } else {
        None
    };
    let logits = runtime
        .model
        .decode_prepared(&prefix_embeds, &decoder_cond, cache.as_mut())?;
    let prefill_done = Instant::now();
    let mut y = sample_token(&logits, temperature)?;
    let eos = runtime.tokenizer.eos_id();
    let mut output = Vec::new();
    let mut debug_tokens = Vec::new();

    for pos in prefix_len..n_audio {
        if y == eos {
            break;
        }
        output.push(y);
        if debug && debug_tokens.len() < 32 {
            debug_tokens.push(y);
        }
        let token = Tensor::from_slice(
            &[y],
            (1, 1),
            runtime.model.token_embedding_weight().device(),
        )?;
        let token_embed = runtime.model.embed_tokens(&token)?.i((0, 0))?;
        let step_embed = (audio_embeds.i(pos)? + token_embed)?.reshape((
            1,
            1,
            runtime.model.config.decoder.dim,
        ))?;
        let logits = if let Some(full_embeds) = full_embeds.as_mut() {
            let prev = full_embeds.clone();
            *full_embeds = Tensor::cat(&[&prev, &step_embed], 1)?;
            runtime
                .model
                .decode_prepared(full_embeds, &decoder_cond, None)?
        } else {
            runtime
                .model
                .decode_prepared(&step_embed, &decoder_cond, cache.as_mut())?
        };
        y = sample_token(&logits, temperature)?;
    }

    if y != eos {
        output.push(y);
        if debug && debug_tokens.len() < 32 {
            debug_tokens.push(y);
        }
    }
    if debug {
        eprintln!("debug: first_tokens={:?}", debug_tokens);
    }
    if timing {
        eprintln!(
            "timing: mel={:.3}s encode={:.3}s prefill={:.3}s decode={:.3}s total={:.3}s tokens={}",
            (mel_done - started).as_secs_f64(),
            (encode_done - mel_done).as_secs_f64(),
            (prefill_done - encode_done).as_secs_f64(),
            Instant::now().duration_since(prefill_done).as_secs_f64(),
            started.elapsed().as_secs_f64(),
            output.len(),
        );
    }
    runtime.tokenizer.decode(&output)
}

fn env_flag(primary: &str, legacy: &str) -> bool {
    std::env::var_os(primary).is_some() || std::env::var_os(legacy).is_some()
}

fn hf_hub_cache_dir() -> PathBuf {
    for key in ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"] {
        if let Some(value) = std::env::var_os(key) {
            return PathBuf::from(value);
        }
    }
    if let Some(value) = std::env::var_os("HF_HOME") {
        return PathBuf::from(value).join("hub");
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache").join("huggingface").join("hub")
}

fn cache_repo_dir(repo_id: &str) -> Result<PathBuf> {
    let mut parts = repo_id.splitn(2, '/');
    let owner = parts
        .next()
        .filter(|part| !part.is_empty())
        .ok_or_else(|| anyhow::anyhow!("invalid repo id {repo_id}"))?;
    let name = parts
        .next()
        .filter(|part| !part.is_empty())
        .ok_or_else(|| anyhow::anyhow!("invalid repo id {repo_id}"))?;
    Ok(hf_hub_cache_dir().join(format!("models--{owner}--{name}")))
}

fn read_main_snapshot(repo_dir: &Path) -> Result<Option<PathBuf>> {
    let ref_path = repo_dir.join("refs").join("main");
    let Ok(revision) = fs::read_to_string(&ref_path) else {
        return Ok(None);
    };
    let revision = revision.trim();
    if revision.is_empty() {
        return Ok(None);
    }
    let snapshot = repo_dir.join("snapshots").join(revision);
    if snapshot.join("config.json").is_file() {
        Ok(Some(snapshot))
    } else {
        Ok(None)
    }
}

fn sole_snapshot(repo_dir: &Path) -> Result<Option<PathBuf>> {
    let snapshots_dir = repo_dir.join("snapshots");
    let Ok(entries) = fs::read_dir(&snapshots_dir) else {
        return Ok(None);
    };
    let entries = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    if entries.len() == 1 && entries[0].join("config.json").is_file() {
        Ok(Some(entries[0].clone()))
    } else {
        Ok(None)
    }
}

fn missing_cache_message(repo_dir: &Path) -> String {
    format!(
        "default model not found in the Hugging Face cache at {}. Download {} first, or pass --model <path>.",
        repo_dir.display(),
        DEFAULT_MODEL_REPO_ID,
    )
}

pub fn default_model_dir() -> Result<PathBuf> {
    let repo_dir = cache_repo_dir(DEFAULT_MODEL_REPO_ID)?;
    if let Some(snapshot) = read_main_snapshot(&repo_dir)? {
        return Ok(snapshot);
    }
    if let Some(snapshot) = sole_snapshot(&repo_dir)? {
        return Ok(snapshot);
    }
    bail!("{}", missing_cache_message(&repo_dir))
}
