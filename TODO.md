# vox-rs TODO

## Current status

`vox-rs` is the Rust port of the Voxtral realtime transcription path.

What is true today:

- The repo has been split out to its own git repo at `~/scripts/vox-rs`.
- The binary/crate name is `vox-rs` / `vox_rs`.
- The default model is the cached Hugging Face snapshot for `mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit`.
- `--model <path>` still works for overriding the default.
- The current benchmark report is regenerated and checked in under `benchmarks/results/20260322-172601/REPORT.md`.

## Highest-priority work

### 1. Fix long-form decoding correctness

This is the main outstanding problem.

- The checked-in benchmark report shows transcript matches at 15s and 30s, then mismatches at 60s, 180s, and 300s.
- Speed is better than the Python baseline, but quality is not acceptable on longer clips yet.
- Do not treat the current benchmark as a clean win until this is fixed.

Relevant files:

- `src/lib.rs`
- `src/model.rs`
- `src/stream.rs`
- `benchmarks/results/20260322-172601/REPORT.md`
- `performance-report.html`

### 2. Add correctness regression coverage

There are currently no Rust tests.

- Add a small offline regression harness that runs known clips and checks expected text or a stable similarity metric.
- Include at least one short clip that already passes and one longer clip that currently fails.
- Make it easy to run locally without re-downloading assets every time.

### 3. Investigate where long-form drift starts

Likely areas to isolate:

- decoder cache behavior over longer runs
- token/audio alignment across long clips
- EOS / stop behavior
- prompt and delay-token handling
- any divergence between offline and streaming decode paths

The next debugging step should be to compare intermediate outputs against the Python reference on the first clip length where drift appears.

## Secondary work

### 4. Improve runtime load and memory use

- Rust remains much heavier on RSS than the Python reference in the benchmark report.
- Runtime load is better than before, but still worth reducing after correctness is stable.

### 5. Add better reporting

- Keep the benchmark report honest about correctness, not just speed.
- Preserve benchmark settings in result bundles.
- Consider adding WER or another transcript-quality metric instead of exact-match only.

### 6. Revisit streaming validation

- The repo has a streaming path, but the strongest validation so far is still offline.
- After long-form offline correctness is fixed, validate the mic/streaming path with the same model defaults and similar regression checks.
