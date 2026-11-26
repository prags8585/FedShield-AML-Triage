"""YAML config loading with inheritance, overrides and path resolution."""
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path, overrides: dict | None = None) -> dict:
    """Load a YAML config. A `_base_` key names a parent config (relative to
    the repo root) that is loaded first and deep-merged underneath."""
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    cfg = load_yaml(path)
    base = cfg.pop("_base_", None)
    if base:
        cfg = _deep_merge(load_config(base), cfg)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


def get_paths(paths_config: str = "configs/paths.yaml") -> dict[str, Path]:
    """Resolve data/result directories to absolute paths.
    FEDSHIELD_RAW_DIR overrides the raw data location."""
    cfg = load_config(paths_config)
    paths = {}
    for key, val in cfg.items():
        p = Path(val)
        paths[key] = p if p.is_absolute() else (REPO_ROOT / p).resolve()
    env_raw = os.environ.get("FEDSHIELD_RAW_DIR")
    if env_raw:
        paths["raw_dir"] = Path(env_raw).expanduser().resolve()
    return paths
