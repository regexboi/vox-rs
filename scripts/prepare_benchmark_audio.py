from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
VOX_RS_DIR = SCRIPT_DIR.parent
REPO_ROOT = VOX_RS_DIR
BENCH_ROOT = VOX_RS_DIR / "benchmarks"
DOWNLOAD_DIR = BENCH_ROOT / "downloads"
AUDIO_DIR = BENCH_ROOT / "audio"
MANIFEST_PATH = BENCH_ROOT / "audio_manifest.json"

SOURCE = {
    "id": "on_liberty_ch1",
    "title": "On Liberty, Chapter I",
    "page_url": "https://pressbooks.library.torontomu.ca/onliberty/back-matter/librivox-audio-book/",
    "audio_url": "https://ia800300.us.archive.org/6/items/on_liberty_librivox/on_liberty_1_mill.mp3",
    "license": "Public domain",
}

CLIPS = [
    {"id": "15s", "offset_s": 30, "duration_s": 15},
    {"id": "30s", "offset_s": 30, "duration_s": 30},
    {"id": "60s", "offset_s": 30, "duration_s": 60},
    {"id": "180s", "offset_s": 30, "duration_s": 180},
    {"id": "300s", "offset_s": 30, "duration_s": 300},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a public speech source and derive benchmark WAV clips."
    )
    parser.add_argument(
        "--bench-root",
        type=Path,
        default=BENCH_ROOT,
        help="Benchmark workspace root.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload the source and rebuild clips even if they already exist.",
    )
    return parser.parse_args()


def require_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise SystemExit(f"Required tool '{name}' was not found in PATH.")


def download_file(url: str, dst: Path, force: bool) -> None:
    if dst.exists() and not force:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, dst.open("wb") as fh:
        shutil.copyfileobj(response, fh)


def ffprobe_duration(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(proc.stdout.strip())


def build_clip(src: Path, dst: Path, offset_s: int, duration_s: int, force: bool) -> None:
    if dst.exists() and not force:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            str(offset_s),
            "-t",
            str(duration_s),
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    require_tool("ffmpeg")
    require_tool("ffprobe")

    bench_root = args.bench_root.expanduser().resolve()
    download_dir = bench_root / "downloads"
    audio_dir = bench_root / "audio"
    manifest_path = bench_root / "audio_manifest.json"

    source_path = download_dir / f"{SOURCE['id']}.mp3"
    download_file(SOURCE["audio_url"], source_path, args.force)

    clips = []
    for clip in CLIPS:
        clip_path = audio_dir / f"{SOURCE['id']}_{clip['id']}.wav"
        build_clip(
            source_path,
            clip_path,
            offset_s=clip["offset_s"],
            duration_s=clip["duration_s"],
            force=args.force,
        )
        clips.append(
            {
                "id": clip["id"],
                "path": str(clip_path),
                "offset_s": clip["offset_s"],
                "target_duration_s": clip["duration_s"],
                "duration_s": ffprobe_duration(clip_path),
                "bytes": clip_path.stat().st_size,
            }
        )

    manifest = {
        "repo_root": str(REPO_ROOT),
        "bench_root": str(bench_root),
        "source": {
            **SOURCE,
            "download_path": str(source_path),
            "duration_s": ffprobe_duration(source_path),
            "bytes": source_path.stat().st_size,
        },
        "clips": clips,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
