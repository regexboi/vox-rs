use anyhow::{Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig, SupportedStreamConfig, StreamError};
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use std::collections::{HashSet, VecDeque};
use std::io::{self, Stdout};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone)]
struct DeviceEntry {
    name: String,
    device: cpal::Device,
    configs: Vec<ConfigChoice>,
}

#[derive(Debug, Clone)]
struct ConfigChoice {
    label: String,
    config: StreamConfig,
    sample_format: SampleFormat,
}

#[derive(Debug, Clone, Copy)]
enum MonoMode {
    Average,
    Dominant,
    Channel(usize),
}

impl MonoMode {
    fn next(self, channels: usize) -> Self {
        if channels <= 1 {
            return match self {
                MonoMode::Average => MonoMode::Dominant,
                MonoMode::Dominant => MonoMode::Channel(0),
                MonoMode::Channel(_) => MonoMode::Average,
            };
        }
        match self {
            MonoMode::Average => MonoMode::Dominant,
            MonoMode::Dominant => MonoMode::Channel(0),
            MonoMode::Channel(idx) if idx + 1 < channels => MonoMode::Channel(idx + 1),
            MonoMode::Channel(_) => MonoMode::Average,
        }
    }

    fn label(self) -> String {
        match self {
            MonoMode::Average => String::from("average"),
            MonoMode::Dominant => String::from("dominant"),
            MonoMode::Channel(idx) => format!("channel {}", idx + 1),
        }
    }

    fn apply(self, frame: &[f32]) -> f32 {
        match self {
            MonoMode::Average => {
                if frame.is_empty() {
                    0.0
                } else {
                    frame.iter().copied().sum::<f32>() / frame.len() as f32
                }
            }
            MonoMode::Dominant => frame
                .iter()
                .copied()
                .max_by(|a, b| {
                    a.abs()
                        .partial_cmp(&b.abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or(0.0),
            MonoMode::Channel(idx) => frame
                .get(idx)
                .copied()
                .or_else(|| frame.first().copied())
                .unwrap_or(0.0),
        }
    }
}

#[derive(Debug, Clone)]
struct CaptureParams {
    mono_mode: MonoMode,
    gain: f32,
}

#[derive(Debug, Clone, Default)]
struct CaptureStats {
    channels: usize,
    frames: usize,
    channel_rms: Vec<f32>,
    channel_peak: Vec<f32>,
    mono_rms: f32,
    mono_peak: f32,
    clipped: usize,
    last_callback: Option<Instant>,
    callback_count: u64,
    last_error: Option<String>,
}

#[derive(Debug, Clone)]
struct SharedCapture {
    params: CaptureParams,
    stats: CaptureStats,
}

impl SharedCapture {
    fn new() -> Self {
        Self {
            params: CaptureParams {
                mono_mode: MonoMode::Average,
                gain: 1.0,
            },
            stats: CaptureStats::default(),
        }
    }
}

struct App {
    devices: Vec<DeviceEntry>,
    selected_device: usize,
    selected_config: usize,
    shared: Arc<Mutex<SharedCapture>>,
    stream: Option<cpal::Stream>,
    logs: VecDeque<String>,
}

impl App {
    fn new(devices: Vec<DeviceEntry>) -> Result<Self> {
        if devices.is_empty() {
            bail!("no input devices with usable configs found");
        }
        let mut app = Self {
            devices,
            selected_device: 0,
            selected_config: 0,
            shared: Arc::new(Mutex::new(SharedCapture::new())),
            stream: None,
            logs: VecDeque::new(),
        };
        app.restart_stream()?;
        Ok(app)
    }

    fn push_log(&mut self, message: impl Into<String>) {
        self.logs.push_front(message.into());
        while self.logs.len() > 10 {
            self.logs.pop_back();
        }
    }

    fn selected_device(&self) -> &DeviceEntry {
        &self.devices[self.selected_device]
    }

    fn selected_config(&self) -> &ConfigChoice {
        &self.selected_device().configs[self.selected_config]
    }

    fn cycle_mono_mode(&mut self) {
        let mut label = None;
        if let Ok(mut shared) = self.shared.lock() {
            let channels = self
                .selected_config()
                .config
                .channels
                .max(1) as usize;
            shared.params.mono_mode = shared.params.mono_mode.next(channels);
            label = Some(shared.params.mono_mode.label());
        }
        if let Some(label) = label {
            self.push_log(format!("mono mode -> {label}"));
        }
    }

    fn adjust_gain(&mut self, delta: f32) {
        let mut gain = None;
        if let Ok(mut shared) = self.shared.lock() {
            shared.params.gain = (shared.params.gain + delta).clamp(0.25, 8.0);
            gain = Some(shared.params.gain);
        }
        if let Some(gain) = gain {
            self.push_log(format!("gain -> {:.2}x", gain));
        }
    }

    fn select_device_relative(&mut self, delta: isize) -> Result<()> {
        let len = self.devices.len() as isize;
        let next = (self.selected_device as isize + delta).rem_euclid(len) as usize;
        self.selected_device = next;
        self.selected_config = 0;
        self.restart_stream()
    }

    fn select_config_relative(&mut self, delta: isize) -> Result<()> {
        let len = self.selected_device().configs.len() as isize;
        let next = (self.selected_config as isize + delta).rem_euclid(len) as usize;
        self.selected_config = next;
        self.restart_stream()
    }

    fn restart_stream(&mut self) -> Result<()> {
        self.stream = None;
        {
            let mut shared = self.shared.lock().unwrap();
            shared.stats = CaptureStats::default();
        }
        let device = self.selected_device().device.clone();
        let config = self.selected_config().config.clone();
        let sample_format = self.selected_config().sample_format;
        let device_name = self.selected_device().name.clone();
        let config_label = self.selected_config().label.clone();
        let shared = Arc::clone(&self.shared);
        let err_shared = Arc::clone(&self.shared);

        let err_fn = move |err: StreamError| {
            if let Ok(mut shared) = err_shared.lock() {
                shared.stats.last_error = Some(err.to_string());
            }
        };

        let stream = match sample_format {
            SampleFormat::F32 => device.build_input_stream(
                &config,
                move |data: &[f32], _| process_samples(data, config.channels as usize, &shared),
                err_fn,
                None,
            )?,
            SampleFormat::I16 => device.build_input_stream(
                &config,
                move |data: &[i16], _| {
                    let samples = data
                        .iter()
                        .map(|&v| v as f32 / i16::MAX as f32)
                        .collect::<Vec<_>>();
                    process_samples(&samples, config.channels as usize, &shared)
                },
                err_fn,
                None,
            )?,
            SampleFormat::U16 => device.build_input_stream(
                &config,
                move |data: &[u16], _| {
                    let samples = data
                        .iter()
                        .map(|&v| (v as f32 / u16::MAX as f32) * 2.0 - 1.0)
                        .collect::<Vec<_>>();
                    process_samples(&samples, config.channels as usize, &shared)
                },
                err_fn,
                None,
            )?,
            other => bail!("unsupported sample format {other:?}"),
        };
        stream.play()?;
        self.stream = Some(stream);
        self.push_log(format!("stream started: {device_name} / {config_label}"));
        Ok(())
    }
}

fn process_samples(samples: &[f32], channels: usize, shared: &Arc<Mutex<SharedCapture>>) {
    if channels == 0 || samples.is_empty() {
        return;
    }
    let frames = samples.len() / channels;
    if frames == 0 {
        return;
    }
    let mut shared = shared.lock().unwrap();
    let params = shared.params.clone();
    let mut channel_sumsq = vec![0.0f32; channels];
    let mut channel_peak = vec![0.0f32; channels];
    let mut mono_sumsq = 0.0f32;
    let mut mono_peak = 0.0f32;
    let mut clipped = 0usize;

    for frame in samples.chunks(channels) {
        for (idx, &sample) in frame.iter().enumerate() {
            channel_sumsq[idx] += sample * sample;
            channel_peak[idx] = channel_peak[idx].max(sample.abs());
        }
        let mono = params.mono_mode.apply(frame) * params.gain;
        mono_sumsq += mono * mono;
        mono_peak = mono_peak.max(mono.abs());
        if mono.abs() >= 1.0 {
            clipped += 1;
        }
    }

    shared.stats.channels = channels;
    shared.stats.frames = frames;
    shared.stats.channel_rms = channel_sumsq
        .into_iter()
        .map(|sum| (sum / frames as f32).sqrt())
        .collect();
    shared.stats.channel_peak = channel_peak;
    shared.stats.mono_rms = (mono_sumsq / frames as f32).sqrt();
    shared.stats.mono_peak = mono_peak;
    shared.stats.clipped = clipped;
    shared.stats.last_callback = Some(Instant::now());
    shared.stats.callback_count += 1;
}

fn device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|desc| desc.name().to_string())
        .unwrap_or_else(|_| String::from("<unknown input device>"))
}

fn buffer_label(config: &SupportedStreamConfig) -> String {
    format!("{:?}", config.buffer_size())
}

fn config_label(prefix: &str, config: &SupportedStreamConfig) -> String {
    format!(
        "{prefix}: {:?}, {} ch, {} Hz, {}",
        config.sample_format(),
        config.channels(),
        config.sample_rate(),
        buffer_label(config)
    )
}

fn push_config(
    configs: &mut Vec<ConfigChoice>,
    seen: &mut HashSet<String>,
    config: SupportedStreamConfig,
    prefix: &str,
) {
    let label = config_label(prefix, &config);
    let dedupe_key = format!(
        "{:?}-{}-{}-{}",
        config.sample_format(),
        config.channels(),
        config.sample_rate(),
        buffer_label(&config)
    );
    if seen.insert(dedupe_key) {
        configs.push(ConfigChoice {
            label,
            config: config.config(),
            sample_format: config.sample_format(),
        });
    }
}

fn config_choices(device: &cpal::Device) -> Result<Vec<ConfigChoice>> {
    let mut configs = Vec::new();
    let mut seen = HashSet::new();
    if let Ok(default) = device.default_input_config() {
        push_config(&mut configs, &mut seen, default, "default");
    }
    let ranges = device.supported_input_configs()?;
    for range in ranges {
        let rate_candidates = [
            range.min_sample_rate(),
            range.max_sample_rate(),
            16_000,
            24_000,
            48_000,
        ];
        let mut local_rates = HashSet::new();
        for rate in rate_candidates {
            if local_rates.insert(rate)
                && let Some(config) = range.clone().try_with_sample_rate(rate)
            {
                push_config(&mut configs, &mut seen, config, "supported");
            }
        }
        push_config(&mut configs, &mut seen, range.clone().with_max_sample_rate(), "max");
    }
    if configs.is_empty() {
        bail!("device has no supported input configs")
    }
    Ok(configs)
}

fn enumerate_devices() -> Result<Vec<DeviceEntry>> {
    let host = cpal::default_host();
    let default_id = host.default_input_device().and_then(|device| device.id().ok());
    let mut devices = Vec::new();
    for device in host.input_devices()? {
        let Ok(configs) = config_choices(&device) else {
            continue;
        };
        devices.push(DeviceEntry {
            name: device_name(&device),
            device,
            configs,
        });
    }
    if let Some(default_id) = default_id
        && let Some(pos) = devices
            .iter()
            .position(|entry| entry.device.id().ok().as_ref() == Some(&default_id))
    {
        devices.swap(0, pos);
    }
    Ok(devices)
}

fn format_meter(label: &str, value: f32) -> String {
    let width = 24usize;
    let filled = ((value.clamp(0.0, 1.0)) * width as f32).round() as usize;
    let mut bar = String::with_capacity(width);
    for idx in 0..width {
        if idx < filled {
            bar.push('#');
        } else {
            bar.push('-');
        }
    }
    format!("{label:<10} [{bar}] {value:.5}")
}

fn render(frame: &mut ratatui::Frame, app: &App) {
    let shared = app.shared.lock().unwrap().clone();
    let stats = shared.stats;
    let params = shared.params;
    let size = frame.area();
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(14),
            Constraint::Length(8),
        ])
        .split(size);
    let body = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(45), Constraint::Percentage(55)])
        .split(outer[1]);

    let help = Paragraph::new(vec![
        Line::from(vec![
            Span::styled("mic-tui", Style::default().fg(Color::Yellow)),
            Span::raw("  "),
            Span::raw("j/k device  h/l config  m mono mode  [/ ] gain  r restart  q quit"),
        ]),
        Line::from("Use this to find a device/config/downmix combination that produces real signal."),
    ])
    .block(Block::default().borders(Borders::ALL).title("Help"));
    frame.render_widget(help, outer[0]);

    let mut left_lines = vec![
        Line::from(vec![
            Span::raw("Device: "),
            Span::styled(app.selected_device().name.clone(), Style::default().fg(Color::Cyan)),
        ]),
        Line::from(vec![
            Span::raw("Config: "),
            Span::raw(app.selected_config().label.clone()),
        ]),
        Line::from(vec![
            Span::raw("Mono: "),
            Span::styled(params.mono_mode.label(), Style::default().fg(Color::Green)),
            Span::raw("    Gain: "),
            Span::styled(format!("{:.2}x", params.gain), Style::default().fg(Color::Green)),
        ]),
        Line::from(format!(
            "Frames/callback: {}    Callbacks: {}",
            stats.frames, stats.callback_count
        )),
    ];
    if let Some(last_callback) = stats.last_callback {
        left_lines.push(Line::from(format!(
            "Last callback: {:.0} ms ago",
            last_callback.elapsed().as_secs_f64() * 1000.0
        )));
    } else {
        left_lines.push(Line::from("Last callback: never"));
    }
    if let Some(err) = stats.last_error {
        left_lines.push(Line::from(vec![
            Span::raw("Error: "),
            Span::styled(err, Style::default().fg(Color::Red)),
        ]));
    }
    left_lines.push(Line::from(""));
    left_lines.push(Line::from("Devices"));
    for (idx, device) in app.devices.iter().enumerate() {
        let prefix = if idx == app.selected_device { "> " } else { "  " };
        left_lines.push(Line::from(format!("{prefix}{}", device.name)));
    }
    let left = Paragraph::new(left_lines)
        .block(Block::default().borders(Borders::ALL).title("Selection"))
        .wrap(Wrap { trim: true });
    frame.render_widget(left, body[0]);

    let mut right_lines = vec![
        Line::from(format_meter("mono rms", stats.mono_rms)),
        Line::from(format_meter("mono peak", stats.mono_peak)),
        Line::from(format!(
            "clipped mono frames: {} / {}",
            stats.clipped, stats.frames
        )),
        Line::from(""),
        Line::from("Per-channel"),
    ];
    if stats.channel_rms.is_empty() {
        right_lines.push(Line::from("No callbacks yet."));
    } else {
        for (idx, (&rms, &peak)) in stats
            .channel_rms
            .iter()
            .zip(stats.channel_peak.iter())
            .enumerate()
        {
            right_lines.push(Line::from(format_meter(
                &format!("ch{} rms", idx + 1),
                rms,
            )));
            right_lines.push(Line::from(format_meter(
                &format!("ch{} peak", idx + 1),
                peak,
            )));
        }
        if stats.mono_rms < 0.001 {
            right_lines.push(Line::from(vec![Span::styled(
                "Signal is effectively silent after current device/config/downmix.",
                Style::default().fg(Color::Red),
            )]));
        } else {
            right_lines.push(Line::from(vec![Span::styled(
                "Signal is non-zero. This path is usable for further testing.",
                Style::default().fg(Color::Green),
            )]));
        }
    }
    let right = Paragraph::new(right_lines)
        .block(Block::default().borders(Borders::ALL).title("Levels"))
        .wrap(Wrap { trim: true });
    frame.render_widget(right, body[1]);

    let log_lines = if app.logs.is_empty() {
        vec![Line::from("No log events yet.")]
    } else {
        app.logs
            .iter()
            .map(|entry| Line::from(entry.clone()))
            .collect::<Vec<_>>()
    };
    let logs = Paragraph::new(log_lines)
        .block(Block::default().borders(Borders::ALL).title("Log"))
        .wrap(Wrap { trim: true });
    frame.render_widget(logs, outer[2]);
}

fn init_terminal() -> Result<Terminal<CrosstermBackend<Stdout>>> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    Ok(Terminal::new(backend)?)
}

fn restore_terminal(terminal: &mut Terminal<CrosstermBackend<Stdout>>) -> Result<()> {
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    Ok(())
}

fn main() -> Result<()> {
    let devices = enumerate_devices()?;
    let mut app = App::new(devices)?;
    let mut terminal = init_terminal()?;
    let tick = Duration::from_millis(100);

    let result = (|| -> Result<()> {
        loop {
            terminal.draw(|frame| render(frame, &app))?;
            if event::poll(tick)? {
                match event::read()? {
                    Event::Key(key) if key.kind == KeyEventKind::Press => match key.code {
                        KeyCode::Char('q') => break,
                        KeyCode::Char('j') => app.select_device_relative(1)?,
                        KeyCode::Char('k') => app.select_device_relative(-1)?,
                        KeyCode::Char('h') => app.select_config_relative(-1)?,
                        KeyCode::Char('l') => app.select_config_relative(1)?,
                        KeyCode::Char('m') => app.cycle_mono_mode(),
                        KeyCode::Char('[') => app.adjust_gain(-0.25),
                        KeyCode::Char(']') => app.adjust_gain(0.25),
                        KeyCode::Char('r') => app.restart_stream()?,
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
        Ok(())
    })();

    restore_terminal(&mut terminal)?;
    result
}
