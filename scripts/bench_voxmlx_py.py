from __future__ import annotations

import argparse
from pathlib import Path

from mlx_audio.stt import load
from model_paths import default_model_dir


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_MODEL = default_model_dir()
DEFAULT_AUDIO = Path("/tmp/voxmlx-test/male.wav")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Python/MLX reference transcription for the local Voxtral model."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    audio_path = args.audio.expanduser().resolve()

    model = load(str(model_path))
    print(model.generate(str(audio_path)).text)


if __name__ == "__main__":
    main()
