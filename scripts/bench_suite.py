from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

from model_paths import default_model_dir


SCRIPT_DIR = Path(__file__).resolve().parent
VOX_RS_DIR = SCRIPT_DIR.parent
REPO_ROOT = VOX_RS_DIR
BENCH_ROOT = VOX_RS_DIR / "benchmarks"
MANIFEST_PATH = BENCH_ROOT / "audio_manifest.json"
DEFAULT_MODEL = default_model_dir()
DEFAULT_RUST_BIN = VOX_RS_DIR / "target" / "release" / "vox-rs"
DEFAULT_PY_ENV = BENCH_ROOT / ".py-ref"
PYTHON_SCRIPT = SCRIPT_DIR / "bench_voxmlx_py.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Rust vs Python across multiple speech clips."
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--rust-bin", type=Path, default=DEFAULT_RUST_BIN)
    parser.add_argument("--python-env", type=Path, default=DEFAULT_PY_ENV)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BENCH_ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S"),
    )
    parser.add_argument(
        "--from-results",
        type=Path,
        default=None,
        help="Reuse an existing results.json to regenerate the report and plots only.",
    )
    return parser.parse_args()


def ensure_python_env(env_dir: Path) -> Path:
    python_bin = env_dir / "bin" / "python"
    if python_bin.exists():
        return python_bin
    env_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["uv", "venv", str(env_dir)], cwd=REPO_ROOT, check=True)
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python_bin), "mlx-audio[stt]"],
        cwd=REPO_ROOT,
        check=True,
    )
    return python_bin


def parse_time_output(stderr: str) -> tuple[float, int]:
    m_time = re.search(r"\s*([0-9]+\.[0-9]+) real", stderr)
    m_rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
    if (m_time is None) or (m_rss is None):
        raise SystemExit(f"failed to parse /usr/bin/time output\n{stderr}")
    return float(m_time.group(1)), int(m_rss.group(1))


def run_timed_command(cmd: list[str], cwd: Path) -> dict[str, object]:
    proc = subprocess.run(
        ["/usr/bin/time", "-l", *cmd],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if proc.returncode:
        raise SystemExit(
            f"command failed\ncmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    real_s, max_rss_bytes = parse_time_output(proc.stderr)
    return {
        "real_s": real_s,
        "max_rss_bytes": max_rss_bytes,
        "stdout": proc.stdout.strip(),
    }


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else math.nan


def stdev(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) >= 2 else 0.0


def fmt_duration(seconds: float) -> str:
    total = int(round(seconds))
    minutes, secs = divmod(total, 60)
    return f"{minutes}:{secs:02d}"


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(summary_rows: list[dict[str, object]], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "matplotlib is required to plot benchmark results. Run this script with "
            "'uv run --with matplotlib python ...'."
        ) from exc

    durations = [float(row["duration_s"]) for row in summary_rows]
    labels = [row["clip_id"] for row in summary_rows]
    rust_wall = [float(row["rust_mean_real_s"]) for row in summary_rows]
    py_wall = [float(row["python_mean_real_s"]) for row in summary_rows]
    rust_rtf = [float(row["rust_mean_rtf"]) for row in summary_rows]
    py_rtf = [float(row["python_mean_rtf"]) for row in summary_rows]
    rust_rss = [float(row["rust_mean_rss_gib"]) for row in summary_rows]
    py_rss = [float(row["python_mean_rss_gib"]) for row in summary_rows]
    speedup = [float(row["python_vs_rust_speedup"]) for row in summary_rows]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0][0]
    ax.plot(durations, rust_wall, marker="o", label="Rust")
    ax.plot(durations, py_wall, marker="o", label="Python/MLX")
    ax.set_title("Mean Wall Time vs Audio Duration")
    ax.set_xlabel("Audio duration (s)")
    ax.set_ylabel("Wall time (s)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[0][1]
    ax.plot(durations, rust_rtf, marker="o", label="Rust")
    ax.plot(durations, py_rtf, marker="o", label="Python/MLX")
    ax.set_title("Real-Time Factor")
    ax.set_xlabel("Audio duration (s)")
    ax.set_ylabel("Wall time / audio duration")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1][0]
    ax.plot(durations, rust_rss, marker="o", label="Rust")
    ax.plot(durations, py_rss, marker="o", label="Python/MLX")
    ax.set_title("Mean Peak RSS")
    ax.set_xlabel("Audio duration (s)")
    ax.set_ylabel("Peak RSS (GiB)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1][1]
    ax.bar(labels, speedup)
    ax.axhline(1.0, color="black", linewidth=1, linestyle="--")
    ax.set_title("Python / Rust Speedup")
    ax.set_xlabel("Clip")
    ax.set_ylabel("Speedup (>1 means Rust faster)")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "benchmark_summary.png", dpi=180)
    plt.close(fig)


def write_report(
    path: Path,
    manifest: dict[str, object],
    settings: dict[str, object],
    summary_rows: list[dict[str, object]],
) -> None:
    source = manifest["source"]
    lines = [
        "# Benchmark Report",
        "",
        f"Source title: {source['title']}",
        f"Source page: {source['page_url']}",
        f"Source audio: {source['audio_url']}",
        f"License: {source['license']}",
        "",
        f"Model: {settings['model']}",
        f"Rust binary: {settings['rust_bin']}",
        f"Python env: {settings['python_env']}",
        f"Runs per clip: {settings['runs']}",
        f"Warmups per backend/clip: {settings['warmups']}",
        "",
        "| Clip | Audio | Match | Rust mean | Python mean | Rust RTF | Python RTF | Speedup | Rust RSS | Python RSS |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        exact_match = row.get("exact_match")
        if exact_match is None:
            exact_match = (
                "yes" if row.get("rust_stdout") == row.get("python_stdout") else "no"
            )
        lines.append(
            f"| {row['clip_id']} | {fmt_duration(float(row['duration_s']))} | {exact_match} | "
            f"{float(row['rust_mean_real_s']):.2f}s | {float(row['python_mean_real_s']):.2f}s | "
            f"{float(row['rust_mean_rtf']):.3f} | {float(row['python_mean_rtf']):.3f} | "
            f"{float(row['python_vs_rust_speedup']):.2f}x | "
            f"{float(row['rust_mean_rss_gib']):.2f} GiB | {float(row['python_mean_rss_gib']):.2f} GiB |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    if args.from_results is not None:
        results_path = args.from_results.expanduser().resolve()
        payload = json.loads(results_path.read_text())
        summary_rows = sorted(payload["summary"], key=lambda row: float(row["duration_s"]))
        output_dir = results_path.parent
        settings = payload.get("settings") or {
            "model": str(args.model.expanduser().resolve()),
            "rust_bin": str(args.rust_bin.expanduser().resolve()),
            "python_env": str(args.python_env.expanduser().resolve()),
            "runs": args.runs,
            "warmups": args.warmups,
        }
        write_report(output_dir / "REPORT.md", payload["manifest"], settings, summary_rows)
        plot_results(summary_rows, output_dir)
        print(output_dir)
        return

    manifest = json.loads(args.manifest.expanduser().resolve().read_text())
    model_path = args.model.expanduser().resolve()
    rust_bin = args.rust_bin.expanduser().resolve()
    python_env = args.python_env.expanduser().resolve()
    python_bin = ensure_python_env(python_env)

    if not rust_bin.exists():
        raise SystemExit(
            f"Rust benchmark binary not found at {rust_bin}. Build it first with "
            f"'cargo build --release' from {VOX_RS_DIR}."
        )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for clip in manifest["clips"]:
        clip_path = Path(clip["path"]).expanduser().resolve()
        duration_s = float(clip["duration_s"])
        commands = {
            "rust": [
                str(rust_bin),
                "--audio",
                str(clip_path),
                "--model",
                str(model_path),
            ],
            "python": [
                str(python_bin),
                str(PYTHON_SCRIPT),
                "--model",
                str(model_path),
                "--audio",
                str(clip_path),
            ],
        }

        per_backend: dict[str, list[dict[str, object]]] = {}
        for backend, cmd in commands.items():
            for _ in range(args.warmups):
                run_timed_command(cmd, cwd=REPO_ROOT)

            runs = []
            for run_index in range(args.runs):
                run = run_timed_command(cmd, cwd=REPO_ROOT)
                run["backend"] = backend
                run["clip_id"] = clip["id"]
                run["audio_path"] = str(clip_path)
                run["duration_s"] = duration_s
                run["run_index"] = run_index + 1
                run["rtf"] = float(run["real_s"]) / duration_s
                runs.append(run)
                raw_rows.append(run)
            per_backend[backend] = runs

        rust_runs = per_backend["rust"]
        python_runs = per_backend["python"]
        rust_mean_real = mean([float(run["real_s"]) for run in rust_runs])
        py_mean_real = mean([float(run["real_s"]) for run in python_runs])
        summary_rows.append(
            {
                "clip_id": clip["id"],
                "audio_path": str(clip_path),
                "duration_s": duration_s,
                "rust_mean_real_s": rust_mean_real,
                "rust_std_real_s": stdev([float(run["real_s"]) for run in rust_runs]),
                "python_mean_real_s": py_mean_real,
                "python_std_real_s": stdev([float(run["real_s"]) for run in python_runs]),
                "rust_mean_rtf": mean([float(run["rtf"]) for run in rust_runs]),
                "python_mean_rtf": mean([float(run["rtf"]) for run in python_runs]),
                "rust_mean_rss_gib": mean(
                    [float(run["max_rss_bytes"]) / (1024**3) for run in rust_runs]
                ),
                "python_mean_rss_gib": mean(
                    [float(run["max_rss_bytes"]) / (1024**3) for run in python_runs]
                ),
                "python_vs_rust_speedup": py_mean_real / rust_mean_real,
                "exact_match": "yes"
                if rust_runs[0]["stdout"] == python_runs[0]["stdout"]
                else "no",
                "rust_stdout": rust_runs[0]["stdout"],
                "python_stdout": python_runs[0]["stdout"],
            }
        )

    summary_rows.sort(key=lambda row: float(row["duration_s"]))
    settings = {
        "model": str(model_path),
        "rust_bin": str(rust_bin),
        "python_env": str(python_env),
        "runs": args.runs,
        "warmups": args.warmups,
    }
    write_json(
        output_dir / "results.json",
        {
            "manifest": manifest,
            "settings": settings,
            "summary": summary_rows,
            "runs": raw_rows,
        },
    )
    write_csv(output_dir / "summary.csv", summary_rows)
    write_csv(output_dir / "runs.csv", raw_rows)
    write_report(output_dir / "REPORT.md", manifest, settings, summary_rows)
    plot_results(summary_rows, output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()
