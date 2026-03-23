use anyhow::{Context, Result, bail};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;
use std::f32::consts::PI;
use std::fs::File;
use std::path::Path;
use symphonia::core::audio::{AudioBuffer, AudioBufferRef, Signal};
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::conv::IntoSample;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 128;
pub const GLOBAL_LOG_MEL_MAX: f32 = 1.5;
pub const SAMPLES_PER_TOKEN: usize = HOP_LENGTH * 2 * 4;

#[derive(Debug, Clone)]
pub struct MelChunk {
    pub mel: Vec<f32>,
    pub frames: usize,
    pub tail: Vec<f32>,
}

pub fn load_audio(path: &Path) -> Result<Vec<f32>> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .context("no default audio track found")?;
    let sample_rate = track
        .codec_params
        .sample_rate
        .context("missing sample rate in audio file")?;
    let channels = track
        .codec_params
        .channels
        .context("missing channel metadata in audio file")?
        .count();
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
    let track_id = track.id;
    let mut samples = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(err) => return Err(err.into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet)? {
            AudioBufferRef::F32(buf) => collect_planar::<f32>(buf.as_ref(), channels, &mut samples),
            AudioBufferRef::U8(buf) => collect_planar::<u8>(buf.as_ref(), channels, &mut samples),
            AudioBufferRef::U16(buf) => collect_planar::<u16>(buf.as_ref(), channels, &mut samples),
            AudioBufferRef::U24(buf) => {
                collect_planar::<symphonia::core::sample::u24>(buf.as_ref(), channels, &mut samples)
            }
            AudioBufferRef::U32(buf) => collect_planar::<u32>(buf.as_ref(), channels, &mut samples),
            AudioBufferRef::S8(buf) => collect_planar::<i8>(buf.as_ref(), channels, &mut samples),
            AudioBufferRef::S16(buf) => collect_planar::<i16>(buf.as_ref(), channels, &mut samples),
            AudioBufferRef::S24(buf) => {
                collect_planar::<symphonia::core::sample::i24>(buf.as_ref(), channels, &mut samples)
            }
            AudioBufferRef::S32(buf) => collect_planar::<i32>(buf.as_ref(), channels, &mut samples),
            AudioBufferRef::F64(buf) => collect_planar::<f64>(buf.as_ref(), channels, &mut samples),
        }
    }

    if sample_rate as usize == SAMPLE_RATE {
        Ok(samples)
    } else {
        Ok(linear_resample(&samples, sample_rate as usize, SAMPLE_RATE))
    }
}

fn collect_planar<S>(buffer: &AudioBuffer<S>, channels: usize, out: &mut Vec<f32>)
where
    S: symphonia::core::sample::Sample + IntoSampleF32,
{
    let frames = buffer.frames();
    let mut planar = vec![vec![0.0f32; frames]; channels];
    for (ch, chan) in planar.iter_mut().enumerate().take(channels) {
        let src = buffer.chan(ch);
        for (dst, sample) in chan.iter_mut().zip(src.iter()) {
            *dst = sample.to_f32_sample();
        }
    }
    for i in 0..frames {
        let mut sum = 0.0;
        for chan in planar.iter().take(channels) {
            sum += chan[i];
        }
        out.push(sum / channels as f32);
    }
}

trait IntoSampleF32 {
    fn to_f32_sample(&self) -> f32;
}

macro_rules! impl_sample_to_f32 {
    ($($ty:ty),* $(,)?) => {
        $(impl IntoSampleF32 for $ty {
            fn to_f32_sample(&self) -> f32 {
                (*self).into_sample()
            }
        })*
    };
}

impl_sample_to_f32!(
    u8,
    u16,
    symphonia::core::sample::u24,
    u32,
    i8,
    i16,
    symphonia::core::sample::i24,
    i32,
    f32,
    f64,
);

pub fn pad_audio(audio: &[f32], n_left_pad_tokens: usize, n_right_pad_tokens: usize) -> Vec<f32> {
    let left_pad = n_left_pad_tokens * SAMPLES_PER_TOKEN;
    let right_align = (SAMPLES_PER_TOKEN - (audio.len() % SAMPLES_PER_TOKEN)) % SAMPLES_PER_TOKEN;
    let right_pad = right_align + n_right_pad_tokens * SAMPLES_PER_TOKEN;
    let mut out = vec![0.0f32; left_pad];
    out.extend_from_slice(audio);
    out.extend(std::iter::repeat_n(0.0f32, right_pad));
    out
}

pub fn linear_resample(input: &[f32], src_rate: usize, dst_rate: usize) -> Vec<f32> {
    if input.is_empty() || src_rate == dst_rate {
        return input.to_vec();
    }
    let duration = input.len() as f64 / src_rate as f64;
    let n_out = (duration * dst_rate as f64).round() as usize;
    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let pos = i as f64 * src_rate as f64 / dst_rate as f64;
        let idx = (pos.floor() as usize).min(input.len().saturating_sub(1));
        let frac = (pos - idx as f64) as f32;
        let next = (idx + 1).min(input.len().saturating_sub(1));
        let sample = input[idx] * (1.0 - frac) + input[next] * frac;
        out.push(sample);
    }
    out
}

fn hann_window() -> Vec<f32> {
    (0..N_FFT)
        .map(|n| 0.5 - 0.5 * ((2.0 * PI * n as f32) / N_FFT as f32).cos())
        .collect()
}

fn reflect_pad_1d(audio: &[f32], pad: usize) -> Vec<f32> {
    if audio.is_empty() || pad == 0 {
        return audio.to_vec();
    }
    let usable = pad.min(audio.len().saturating_sub(1));
    let mut out = Vec::with_capacity(audio.len() + usable * 2);
    for i in 0..usable {
        out.push(audio[usable - i]);
    }
    out.extend_from_slice(audio);
    for i in 0..usable {
        out.push(audio[audio.len() - 2 - i]);
    }
    out
}

pub fn mel_filter_bank() -> Vec<f32> {
    fn hz_to_mel(f: f32) -> f32 {
        let min_log_hz = 1000.0;
        let min_log_mel = 15.0;
        let logstep = 27.0 / (6.4f32).ln();
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() * logstep
        } else {
            3.0 * f / 200.0
        }
    }

    fn mel_to_hz(m: f32) -> f32 {
        let min_log_hz = 1000.0;
        let min_log_mel = 15.0;
        let logstep = (6.4f32).ln() / 27.0;
        if m >= min_log_mel {
            min_log_hz * (logstep * (m - min_log_mel)).exp()
        } else {
            200.0 * m / 3.0
        }
    }

    let n_freqs = N_FFT / 2 + 1;
    let fft_freqs: Vec<f32> = (0..n_freqs)
        .map(|i| i as f32 * SAMPLE_RATE as f32 / N_FFT as f32)
        .collect();
    let mel_min = hz_to_mel(0.0);
    let mel_max = hz_to_mel(8000.0);
    let mel_freqs: Vec<f32> = (0..N_MELS + 2)
        .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (N_MELS + 1) as f32)
        .collect();
    let filter_freqs: Vec<f32> = mel_freqs.into_iter().map(mel_to_hz).collect();
    let filter_diff: Vec<f32> = filter_freqs.windows(2).map(|w| w[1] - w[0]).collect();

    let mut fb = vec![0.0f32; N_MELS * n_freqs];
    for freq_idx in 0..n_freqs {
        let fft_freq = fft_freqs[freq_idx];
        for mel_idx in 0..N_MELS {
            let down = -(filter_freqs[mel_idx] - fft_freq) / filter_diff[mel_idx];
            let up = (filter_freqs[mel_idx + 2] - fft_freq) / filter_diff[mel_idx + 1];
            let val = down.min(up).max(0.0);
            let enorm = 2.0 / (filter_freqs[mel_idx + 2] - filter_freqs[mel_idx]);
            fb[mel_idx * n_freqs + freq_idx] = val * enorm;
        }
    }
    fb
}

fn stft_frames(audio: &[f32], drop_last: bool) -> Result<(Vec<f32>, usize)> {
    if audio.len() < N_FFT {
        return Ok((Vec::new(), 0));
    }
    let window = hann_window();
    let n_freqs = N_FFT / 2 + 1;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let n_frames = 1 + (audio.len() - N_FFT) / HOP_LENGTH;
    let n_use = if drop_last && n_frames > 0 {
        n_frames - 1
    } else {
        n_frames
    };
    let mut out = vec![0.0f32; n_use * n_freqs];
    let mut buffer = vec![Complex32::new(0.0, 0.0); N_FFT];
    for frame_idx in 0..n_use {
        let start = frame_idx * HOP_LENGTH;
        for i in 0..N_FFT {
            buffer[i] = Complex32::new(audio[start + i] * window[i], 0.0);
        }
        fft.process(&mut buffer);
        for k in 0..n_freqs {
            out[frame_idx * n_freqs + k] = buffer[k].norm_sqr();
        }
    }
    Ok((out, n_use))
}

fn power_to_mel(power: &[f32], frames: usize, filters: &[f32]) -> Vec<f32> {
    let n_freqs = N_FFT / 2 + 1;
    let mut mel = vec![0.0f32; N_MELS * frames];
    for t in 0..frames {
        let power_row = &power[t * n_freqs..(t + 1) * n_freqs];
        for m in 0..N_MELS {
            let filter_row = &filters[m * n_freqs..(m + 1) * n_freqs];
            let mut v = 0.0;
            for i in 0..n_freqs {
                v += power_row[i] * filter_row[i];
            }
            let mut log_spec = v.max(1e-10).log10();
            log_spec = log_spec.max(GLOBAL_LOG_MEL_MAX - 8.0);
            mel[m * frames + t] = (log_spec + 4.0) / 4.0;
        }
    }
    mel
}

pub fn log_mel_spectrogram(audio: &[f32]) -> Result<(Vec<f32>, usize)> {
    let padded = reflect_pad_1d(audio, N_FFT / 2);
    let (power, frames) = stft_frames(&padded, true)?;
    let filters = mel_filter_bank();
    Ok((power_to_mel(&power, frames, &filters), frames))
}

pub fn log_mel_spectrogram_step(
    audio_chunk: &[f32],
    audio_tail: Option<&[f32]>,
) -> Result<MelChunk> {
    let tail_len = N_FFT - HOP_LENGTH;
    let mut combined = Vec::new();
    if let Some(tail) = audio_tail {
        combined.extend_from_slice(tail);
    } else {
        combined.extend(std::iter::repeat_n(0.0f32, N_FFT / 2));
    }
    combined.extend_from_slice(audio_chunk);
    if combined.len() < tail_len {
        bail!("not enough samples for incremental mel frame");
    }
    let tail = combined[combined.len() - tail_len..].to_vec();
    let (power, frames) = stft_frames(&combined, false)?;
    let filters = mel_filter_bank();
    Ok(MelChunk {
        mel: power_to_mel(&power, frames, &filters),
        frames,
        tail,
    })
}

pub fn mel_to_nchw(mel: &[f32], frames: usize) -> Result<Vec<f32>> {
    if mel.len() != N_MELS * frames {
        bail!(
            "invalid mel size {}, expected {}",
            mel.len(),
            N_MELS * frames
        );
    }
    Ok(mel.to_vec())
}
