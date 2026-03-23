use crate::audio::{MelChunk, SAMPLE_RATE, SAMPLES_PER_TOKEN, log_mel_spectrogram_step};
use crate::{Runtime, sample_token};
use anyhow::{Context, Result, bail};
use candle_core::{IndexOp, Tensor};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossbeam_channel::unbounded;
use std::io::{self, Write};
use std::time::{Duration, Instant};

const N_LEFT_PAD_TOKENS: usize = 32;

struct ResampleState {
    src_rate: usize,
    cursor: f64,
    input: Vec<f32>,
}

impl ResampleState {
    fn new(src_rate: usize) -> Self {
        Self {
            src_rate,
            cursor: 0.0,
            input: Vec::new(),
        }
    }

    fn push(&mut self, samples: &[f32]) {
        self.input.extend_from_slice(samples);
    }

    fn drain_16k(&mut self) -> Vec<f32> {
        if self.src_rate == SAMPLE_RATE {
            let out = std::mem::take(&mut self.input);
            self.cursor = 0.0;
            return out;
        }
        let ratio = self.src_rate as f64 / SAMPLE_RATE as f64;
        let mut out = Vec::new();
        while self.cursor + 1.0 < self.input.len() as f64 {
            let idx = self.cursor.floor() as usize;
            let frac = (self.cursor - idx as f64) as f32;
            let next = (idx + 1).min(self.input.len() - 1);
            out.push(self.input[idx] * (1.0 - frac) + self.input[next] * frac);
            self.cursor += ratio;
        }
        let drop = (self.cursor.floor() as usize).min(self.input.len());
        if drop > 0 {
            self.input.drain(0..drop);
            self.cursor -= drop as f64;
        }
        out
    }
}

fn dominant_frame_sample_f32(frame: &[f32]) -> f32 {
    frame
        .iter()
        .copied()
        .max_by(|a, b| {
            a.abs()
                .partial_cmp(&b.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0.0)
}

fn dominant_frame_sample_i16(frame: &[i16]) -> f32 {
    frame
        .iter()
        .copied()
        .max_by_key(|v| v.abs())
        .map(|v| v as f32 / i16::MAX as f32)
        .unwrap_or(0.0)
}

fn dominant_frame_sample_u16(frame: &[u16]) -> f32 {
    frame
        .iter()
        .copied()
        .max_by_key(|v| v.abs_diff(u16::MAX / 2))
        .map(|v| (v as f32 / u16::MAX as f32) * 2.0 - 1.0)
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::ResampleState;

    #[test]
    fn resampler_does_not_drain_past_buffer_end() {
        let mut state = ResampleState::new(48_000);
        state.push(&vec![0.0; 1025]);
        let out = state.drain_16k();
        assert!(!out.is_empty());
        assert!(state.input.len() <= 1025);
        assert!(state.cursor >= 0.0);
        assert!(state.cursor <= 1.0);
    }
}

fn build_input_stream(tx: crossbeam_channel::Sender<Vec<f32>>) -> Result<(cpal::Stream, usize)> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .context("no input audio device found")?;
    let device_name = device
        .description()
        .map(|desc| desc.name().to_string())
        .unwrap_or_else(|_| String::from("<unknown input device>"));
    let default = device.default_input_config()?;
    let src_rate = default.sample_rate() as usize;
    let channels = default.channels() as usize;
    let err_fn = |err| eprintln!("audio stream error: {err}");
    let config: cpal::StreamConfig = default.clone().into();
    eprintln!(
        "stream: input_device={device_name:?} sample_format={:?} channels={} sample_rate={}",
        default.sample_format(),
        channels,
        src_rate
    );

    let stream = match default.sample_format() {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &config,
            move |data: &[f32], _| {
                let mut mono = Vec::with_capacity(data.len() / channels.max(1));
                for frame in data.chunks(channels) {
                    mono.push(dominant_frame_sample_f32(frame));
                }
                let _ = tx.send(mono);
            },
            err_fn,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_input_stream(
            &config,
            move |data: &[i16], _| {
                let mut mono = Vec::with_capacity(data.len() / channels.max(1));
                for frame in data.chunks(channels) {
                    mono.push(dominant_frame_sample_i16(frame));
                }
                let _ = tx.send(mono);
            },
            err_fn,
            None,
        )?,
        cpal::SampleFormat::U16 => device.build_input_stream(
            &config,
            move |data: &[u16], _| {
                let mut mono = Vec::with_capacity(data.len() / channels.max(1));
                for frame in data.chunks(channels) {
                    mono.push(dominant_frame_sample_u16(frame));
                }
                let _ = tx.send(mono);
            },
            err_fn,
            None,
        )?,
        other => bail!("unsupported input sample format {other:?}"),
    };

    Ok((stream, src_rate))
}

fn mel_chunk_to_tensor(runtime: &Runtime, mel: MelChunk) -> Result<Option<Tensor>> {
    if mel.frames == 0 {
        return Ok(None);
    }
    let device = runtime.model.token_embedding_weight().device();
    let tensor = Tensor::from_vec(mel.mel, (crate::audio::N_MELS, mel.frames), device)?
        .to_dtype(runtime.model.dtype)?;
    Ok(Some(tensor))
}

pub fn stream_transcribe(runtime: &Runtime, temperature: f64) -> Result<()> {
    let debug = std::env::var_os("VOX_RS_STREAM_DEBUG").is_some()
        || std::env::var_os("VOX_RS_DEBUG").is_some()
        || std::env::var_os("VOXMLX_RS_DEBUG").is_some();
    let (prompt_tokens, n_delay_tokens) = runtime.tokenizer.prompt_tokens()?;
    let prefix_len = prompt_tokens.len();
    let eos = runtime.tokenizer.eos_id();
    let device = runtime.model.token_embedding_weight().device();
    let decoder_cond = runtime.model.prepare_decoder_condition(n_delay_tokens)?;
    let prompt_ids = Tensor::from_slice(&prompt_tokens, (1, prefix_len), device)?;
    let text_embeds = runtime.model.embed_tokens(&prompt_ids)?.i(0)?;

    let (tx, rx) = unbounded::<Vec<f32>>();
    let (stream, src_rate) = build_input_stream(tx)?;
    stream.play()?;

    let mut resampler = ResampleState::new(src_rate);
    let mut enc_state = crate::model::IncrementalEncoderState::new();
    let mut pending_audio = Vec::<f32>::new();
    let mut audio_embeds: Option<Tensor> = None;
    let mut n_audio_samples_fed = 0usize;
    let mut n_total_decoded = 0usize;
    let mut first_cycle = true;
    let mut prefilled = false;
    let mut cache: Option<Vec<candle_nn::kv_cache::RotatingKvCache>> = None;
    let mut y: Option<u32> = None;
    let start = Instant::now();
    let mut warned_no_audio = false;
    let mut last_debug = Instant::now();

    fn reset_state(
        enc_state: &mut crate::model::IncrementalEncoderState,
        pending_audio: &mut Vec<f32>,
        audio_embeds: &mut Option<Tensor>,
        n_audio_samples_fed: &mut usize,
        n_total_decoded: &mut usize,
        first_cycle: &mut bool,
        prefilled: &mut bool,
        cache: &mut Option<Vec<candle_nn::kv_cache::RotatingKvCache>>,
        y: &mut Option<u32>,
    ) {
        enc_state.reset();
        pending_audio.clear();
        *audio_embeds = None;
        *n_audio_samples_fed = 0;
        *n_total_decoded = 0;
        *first_cycle = true;
        *prefilled = false;
        *cache = None;
        *y = None;
    }

    println!("Listening... (Ctrl+C to stop)\n");
    loop {
        while let Ok(chunk) = rx.try_recv() {
            resampler.push(&chunk);
        }
        let new_audio = resampler.drain_16k();
        if !new_audio.is_empty() {
            if debug && last_debug.elapsed() >= Duration::from_secs(1) {
                let rms =
                    (new_audio.iter().map(|v| v * v).sum::<f32>() / new_audio.len() as f32).sqrt();
                eprintln!(
                    "stream: src_rate={} new_audio={} rms={:.5} pending={} fed_tokens={} prefilled={}",
                    src_rate,
                    new_audio.len(),
                    rms,
                    pending_audio.len() + new_audio.len(),
                    n_audio_samples_fed / SAMPLES_PER_TOKEN,
                    prefilled,
                );
                last_debug = Instant::now();
            }
            pending_audio.extend_from_slice(&new_audio);
        }

        if first_cycle && pending_audio.len() < SAMPLES_PER_TOKEN {
            if !warned_no_audio && start.elapsed() > Duration::from_secs(2) {
                warned_no_audio = true;
                eprintln!("Warning: no audio received yet from the input stream.");
            }
            std::thread::sleep(Duration::from_millis(20));
            continue;
        }

        if first_cycle && pending_audio.len() >= SAMPLES_PER_TOKEN {
            let left_pad = vec![0.0f32; N_LEFT_PAD_TOKENS * SAMPLES_PER_TOKEN];
            let n_feed = (pending_audio.len() / SAMPLES_PER_TOKEN) * SAMPLES_PER_TOKEN;
            let mut chunk = left_pad;
            chunk.extend_from_slice(&pending_audio[..n_feed]);
            pending_audio.drain(0..n_feed);
            n_audio_samples_fed += n_feed;
            let mel = log_mel_spectrogram_step(&chunk, enc_state.audio_tail.as_deref())?;
            enc_state.audio_tail = Some(mel.tail.clone());
            if let Some(mel) = mel_chunk_to_tensor(runtime, mel)? {
                if let Some(new_embeds) = runtime.model.encode_step(&mel, &mut enc_state)? {
                    audio_embeds = Some(new_embeds);
                }
            }
            first_cycle = false;
        } else if !first_cycle && pending_audio.len() >= SAMPLES_PER_TOKEN {
            let n_feed = (pending_audio.len() / SAMPLES_PER_TOKEN) * SAMPLES_PER_TOKEN;
            let chunk: Vec<f32> = pending_audio.drain(0..n_feed).collect();
            n_audio_samples_fed += n_feed;
            let mel = log_mel_spectrogram_step(&chunk, enc_state.audio_tail.as_deref())?;
            enc_state.audio_tail = Some(mel.tail.clone());
            if let Some(mel) = mel_chunk_to_tensor(runtime, mel)? {
                if let Some(new_embeds) = runtime.model.encode_step(&mel, &mut enc_state)? {
                    audio_embeds = Some(match audio_embeds.take() {
                        Some(existing) => Tensor::cat(&[&existing, &new_embeds], 0)?,
                        None => new_embeds,
                    });
                }
            }
        }

        let Some(current_audio_embeds) = audio_embeds.as_ref() else {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        };

        let safe_total = N_LEFT_PAD_TOKENS + n_audio_samples_fed / SAMPLES_PER_TOKEN;
        let mut n_decodable = current_audio_embeds
            .dim(0)?
            .min(safe_total.saturating_sub(n_total_decoded));
        if n_decodable == 0 {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        }

        if !prefilled {
            if n_total_decoded + current_audio_embeds.dim(0)? < prefix_len {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
            let mut decoder_cache = runtime.model.decoder_cache();
            let prefix_audio = current_audio_embeds.narrow(0, 0, prefix_len)?;
            let prefix_embeds = (text_embeds.clone() + prefix_audio)?.unsqueeze(0)?;
            let logits = runtime.model.decode_prepared(
                &prefix_embeds,
                &decoder_cond,
                Some(&mut decoder_cache),
            )?;
            y = Some(sample_token(&logits, temperature)?);
            if debug {
                eprintln!(
                    "stream: prefilled prefix_len={} embeds={} first_token={:?}",
                    prefix_len,
                    current_audio_embeds.dim(0)?,
                    y
                );
            }
            cache = Some(decoder_cache);
            audio_embeds = if current_audio_embeds.dim(0)? > prefix_len {
                Some(current_audio_embeds.narrow(
                    0,
                    prefix_len,
                    current_audio_embeds.dim(0)? - prefix_len,
                )?)
            } else {
                None
            };
            n_total_decoded = prefix_len;
            prefilled = true;
            n_decodable = audio_embeds
                .as_ref()
                .map(|v| {
                    v.dim(0)
                        .unwrap_or(0)
                        .min(safe_total.saturating_sub(n_total_decoded))
                })
                .unwrap_or(0);
        }

        if n_decodable == 0 {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        }

        let mut consumed = 0usize;
        while consumed < n_decodable {
            let Some(token_id) = y else {
                break;
            };
            if token_id == eos {
                if debug {
                    eprintln!("stream: hit eos, resetting state");
                }
                println!();
                reset_state(
                    &mut enc_state,
                    &mut pending_audio,
                    &mut audio_embeds,
                    &mut n_audio_samples_fed,
                    &mut n_total_decoded,
                    &mut first_cycle,
                    &mut prefilled,
                    &mut cache,
                    &mut y,
                );
                break;
            }
            let text = runtime.tokenizer.decode_token(token_id)?;
            if debug {
                eprintln!("stream: token_id={} text={:?}", token_id, text);
            }
            print!("{text}");
            io::stdout().flush()?;

            let token = Tensor::from_slice(&[token_id], (1, 1), device)?;
            let token_embed = runtime.model.embed_tokens(&token)?.i((0, 0))?;
            let step_audio = audio_embeds
                .as_ref()
                .context("missing audio embeddings during decode")?
                .i(consumed)?;
            let step_embed =
                (step_audio + token_embed)?.reshape((1, 1, runtime.model.config.decoder.dim))?;
            let logits = runtime.model.decode_prepared(
                &step_embed,
                &decoder_cond,
                Some(cache.as_mut().context("decoder cache missing")?),
            )?;
            y = Some(sample_token(&logits, temperature)?);
            consumed += 1;
        }

        n_total_decoded += consumed;
        audio_embeds = match audio_embeds.take() {
            Some(v) if v.dim(0)? > consumed => Some(v.narrow(0, consumed, v.dim(0)? - consumed)?),
            _ => None,
        };

        std::thread::sleep(Duration::from_millis(10));
    }
}
