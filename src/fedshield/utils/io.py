"""Run IDs and run-metadata capture, so every result traces to code + config."""
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .config import REPO_ROOT


def git_commit() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def make_run_id(name: str, seed: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{name}_s{seed}_{stamp}"


def gpu_info() -> dict:
    try:
        import torch

        if torch.cuda.is_available():
            return {"cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
        return {"cuda": None, "gpu": None}
    except ImportError:
        return {"cuda": None, "gpu": None, "note": "torch not installed"}


def save_run_metadata(run_dir, config: dict, seed: int, extra: dict | None = None) -> Path:
    """Write config.yaml and meta.json (commit, seed, environment) into run_dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    meta = {
        "git_commit": git_commit(),
        "seed": seed,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        **gpu_info(),
        **(extra or {}),
    }
    with open(run_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return run_dir
