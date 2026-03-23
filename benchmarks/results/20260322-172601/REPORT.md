# Benchmark Report

Source title: On Liberty, Chapter I
Source page: https://pressbooks.library.torontomu.ca/onliberty/back-matter/librivox-audio-book/
Source audio: https://ia800300.us.archive.org/6/items/on_liberty_librivox/on_liberty_1_mill.mp3
License: Public domain

Model: /Users/mishca/.cache/huggingface/hub/models--mlx-community--Voxtral-Mini-4B-Realtime-2602-4bit/snapshots/fdebf7b2af834a1db4b8a3c99ab7480b333adf9e
Rust binary: /Users/mishca/scripts/vox-rs/target/release/vox-rs
Python env: /Users/mishca/scripts/vox-rs/benchmarks/.py-ref
Runs per clip: 3
Warmups per backend/clip: 1

| Clip | Audio | Match | Rust mean | Python mean | Rust RTF | Python RTF | Speedup | Rust RSS | Python RSS |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15s | 0:15 | yes | 6.05s | 8.76s | 0.403 | 0.584 | 1.45x | 6.77 GiB | 3.26 GiB |
| 30s | 0:30 | yes | 11.28s | 14.82s | 0.376 | 0.494 | 1.31x | 6.79 GiB | 3.27 GiB |
| 60s | 1:00 | no | 19.25s | 27.57s | 0.321 | 0.460 | 1.43x | 6.78 GiB | 3.28 GiB |
| 180s | 3:00 | no | 56.98s | 87.79s | 0.317 | 0.488 | 1.54x | 6.78 GiB | 3.31 GiB |
| 300s | 5:00 | no | 93.93s | 183.62s | 0.313 | 0.612 | 1.95x | 6.76 GiB | 3.32 GiB |
