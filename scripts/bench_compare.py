from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

from model_paths import default_model_dir


SCRIPT_DIR = Path(__file__).resolve().parent
VOX_RS_DIR = SCRIPT_DIR.parent
REPO_ROOT = VOX_RS_DIR
DEFAULT_MODEL = default_model_dir()
DEFAULT_AUDIO = Path("/tmp/voxmlx-test/male.wav")
DEFAULT_RUST_BIN = VOX_RS_DIR / "target" / "release" / "vox-rs"
PYTHON_SCRIPT = SCRIPT_DIR / "bench_voxmlx_py.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Rust and Python Voxtral benchmark runs."
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--rust-bin", type=Path, default=DEFAULT_RUST_BIN)
    return parser.parse_args()


def build_commands(args: argparse.Namespace) -> dict[str, list[str]]:
    model_path = args.model.expanduser().resolve()
    audio_path = args.audio.expanduser().resolve()
    rust_bin = args.rust_bin.expanduser().resolve()

    if not rust_bin.exists():
        raise SystemExit(
            f"Rust benchmark binary not found at {rust_bin}. Build it first with "
            f"'cargo build --release' from {VOX_RS_DIR}."
        )

    return {
        "rust": [
            "/usr/bin/time",
            "-l",
            str(rust_bin),
            "--audio",
            str(audio_path),
            "--model",
            str(model_path),
        ],
        "python": [
            "/usr/bin/time",
            "-l",
            "uv",
            "run",
            "--no-project",
            "--with",
            "mlx-audio[stt]",
            "python",
            str(PYTHON_SCRIPT),
            "--model",
            str(model_path),
            "--audio",
            str(audio_path),
        ],
    }


def main() -> None:
    args = parse_args()
    cmds = build_commands(args)

    results: dict[str, dict[str, object]] = {}
    for name, cmd in cmds.items():
        runs = []
        for i in range(args.runs):
            proc = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            if proc.returncode:
                raise SystemExit(
                    f"{name} run {i + 1} failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
                )
            m_time = re.search(r"\s*([0-9]+\.[0-9]+) real", proc.stderr)
            m_rss = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
            if (m_time is None) or (m_rss is None):
                raise SystemExit(
                    f"failed to parse time output for {name} run {i + 1}\n{proc.stderr}"
                )
            runs.append(
                {
                    "real_s": float(m_time.group(1)),
                    "max_rss_bytes": int(m_rss.group(1)),
                    "stdout": proc.stdout.strip(),
                }
            )

        results[name] = {
            "runs": runs,
            "mean_real_s": statistics.mean(r["real_s"] for r in runs),
            "min_real_s": min(r["real_s"] for r in runs),
            "mean_rss_gib": statistics.mean(r["max_rss_bytes"] for r in runs)
            / (1024**3),
            "min_rss_gib": min(r["max_rss_bytes"] for r in runs) / (1024**3),
        }

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
