from __future__ import annotations

import os
from pathlib import Path


DEFAULT_MODEL_REPO_ID = "mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit"


def hf_hub_cache_dir() -> Path:
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        value = os.environ.get(key)
        if value:
            return Path(value).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def cache_repo_dir(repo_id: str = DEFAULT_MODEL_REPO_ID) -> Path:
    owner, name = repo_id.split("/", 1)
    return hf_hub_cache_dir() / f"models--{owner}--{name}"


def default_model_dir(repo_id: str = DEFAULT_MODEL_REPO_ID) -> Path:
    repo_dir = cache_repo_dir(repo_id)
    ref_path = repo_dir / "refs" / "main"
    if ref_path.exists():
        revision = ref_path.read_text().strip()
        if revision:
            snapshot = repo_dir / "snapshots" / revision
            if (snapshot / "config.json").exists():
                return snapshot.resolve()

    snapshots_dir = repo_dir / "snapshots"
    if snapshots_dir.exists():
        snapshots = sorted(path for path in snapshots_dir.iterdir() if path.is_dir())
        if len(snapshots) == 1 and (snapshots[0] / "config.json").exists():
            return snapshots[0].resolve()

    return repo_dir.resolve()
