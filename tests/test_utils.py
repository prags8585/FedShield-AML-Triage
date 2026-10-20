import json
import random

import numpy as np

from fedshield.utils.config import _deep_merge, get_paths, load_config
from fedshield.utils.io import make_run_id, save_run_metadata
from fedshield.utils.seed import set_seed


def test_seed_reproducible():
    set_seed(7)
    a = (random.random(), np.random.rand())
    set_seed(7)
    b = (random.random(), np.random.rand())
    assert a == b


def test_deep_merge():
    out = _deep_merge({"a": {"x": 1, "y": 2}, "b": 1}, {"a": {"y": 3}})
    assert out == {"a": {"x": 1, "y": 3}, "b": 1}


def test_load_config_and_overrides():
    cfg = load_config("configs/base.yaml", overrides={"seed": 1})
    assert cfg["seed"] == 1
    assert cfg["eval"]["budget_pct"][0] == 1.0


def test_paths_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("FEDSHIELD_RAW_DIR", str(tmp_path))
    assert get_paths()["raw_dir"] == tmp_path.resolve()


def test_run_id_and_metadata(tmp_path):
    rid = make_run_id("gin", 3)
    assert rid.startswith("gin_s3_")
    save_run_metadata(tmp_path / rid, {"seed": 3}, seed=3)
    meta = json.loads((tmp_path / rid / "meta.json").read_text())
    assert meta["seed"] == 3 and "git_commit" in meta
