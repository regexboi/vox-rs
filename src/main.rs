use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use vox_rs::{Runtime, default_model_dir, stream::stream_transcribe, transcribe};

#[derive(Debug, Parser)]
#[command(name = "vox-rs")]
#[command(about = "Realtime speech-to-text with Voxtral Mini Realtime in Rust")]
struct Args {
    #[arg(long)]
    audio: Option<String>,
    #[arg(
        long,
        help = "Model directory. Defaults to the cached Hugging Face snapshot for mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit."
    )]
    model: Option<PathBuf>,
    #[arg(long, default_value_t = 0.0)]
    temp: f64,
    #[arg(long, default_value_t = false)]
    cpu: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let model = args.model.unwrap_or(default_model_dir()?);
    if let Some(audio) = args.audio {
        let text = transcribe(audio, model, args.temp, args.cpu)?;
        println!("{text}");
        Ok(())
    } else {
        let runtime = Runtime::load(model, args.cpu)?;
        stream_transcribe(&runtime, args.temp)
    }
}
