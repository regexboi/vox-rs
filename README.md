# vox-rs

Rust inference for the MLX-format Voxtral Mini Realtime model.

The repo currently targets the cached Hugging Face snapshot for `mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit`, but you can still pass `--model <path>` to use a different local model directory.

## Current state

- The project has been renamed from `voxmlx-rs` to `vox-rs`.
- The repo now lives at `~/scripts/vox-rs`.
- The default model path resolves from the local HF cache instead of `../models/...`.
- The Rust path is faster than the Python baseline in the checked-in benchmark.
- Long-form correctness is still unresolved: the checked-in benchmark report shows exact transcript mismatches starting at 60 seconds.

See:

- `TODO.md` for the current worklist
- `benchmarks/results/20260322-172601/REPORT.md` for the latest checked-in benchmark summary
- `performance-report.html` for the narrative performance report

## Build

```bash
cargo build --release
```

## Usage

Transcribe a file with the default cached model:

```bash
./target/release/vox-rs --audio path/to/audio.wav
```

Transcribe a file with an explicit model path:

```bash
./target/release/vox-rs --audio path/to/audio.wav --model /path/to/model-dir
```

Run microphone streaming:

```bash
./target/release/vox-rs
```

On macOS, microphone streaming may fail silently until your terminal app has Microphone permission. If the app appears to run but captures silence, check:

- System Settings > Privacy & Security > Microphone
- ensure your terminal app is allowed

If needed, reset the permission so macOS prompts again on the next launch. For `cmux` on this machine, the bundle ID was `com.cmuxterm.app`:

```bash
tccutil reset Microphone com.cmuxterm.app
```

Then fully quit and reopen the terminal app before retrying.

Useful flags:

- `--audio <path>` transcribes a file instead of using the mic
- `--model <path>` overrides the default cached model snapshot
- `--temp <float>` sets decoding temperature
- `--cpu` disables Metal and runs on CPU

Useful env vars:

- `VOX_RS_TIMING=1` prints coarse timing
- `VOX_RS_DEBUG=1` prints debug stats
- `VOX_RS_NO_CACHE=1` disables the decoder KV cache
- `VOX_RS_F32=1` forces `f32`

Legacy `VOXMLX_RS_*` env vars are still accepted for compatibility.

## Model default

By default, `vox-rs` looks for:

- `HF_HUB_CACHE`, then `HUGGINGFACE_HUB_CACHE`
- otherwise `HF_HOME/hub`
- otherwise `~/.cache/huggingface/hub`

and resolves the snapshot for:

- `mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit`

If that snapshot is not present, download it into the HF cache:

```bash
uv run --no-project --with huggingface_hub hf download mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit
```

## Benchmarks

Prepare benchmark audio:

```bash
uv run --no-project python scripts/prepare_benchmark_audio.py
```

Run the Python vs Rust comparison:

```bash
uv run --no-project python scripts/bench_compare.py
```

Run the full benchmark suite:

```bash
uv run --no-project --with matplotlib python scripts/bench_suite.py --runs 3 --warmups 1
```

Regenerate the report and plots from an existing result bundle:

```bash
uv run --no-project --with matplotlib python scripts/bench_suite.py --from-results benchmarks/results/<timestamp>/results.json
```

## Mic diagnostics

There is also a mic diagnostic helper for testing input devices, configs, mono/downmix modes, and gain without involving the model:

```bash
cargo run --release --bin mic-tui
```

Controls:

- `j` / `k` switch input device
- `h` / `l` switch config
- `m` cycles mono/downmix mode
- `[` / `]` adjust gain
- `r` restarts the stream
- `q` quits
