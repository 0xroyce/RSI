from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rsi.config import ConfigError, load_config

ROOT = Path(__file__).parents[1]


def test_load_all_presets():
    for name in (
        "rsi.yaml",
        "rsi-4090.yaml",
        "rsi-10x.yaml",
        "unguarded-qwen.yaml",
        "qwen3.8-27b.yaml",
        "qwen4.yaml",
    ):
        cfg = load_config(ROOT / "configs" / name)
        assert cfg.base_model
        assert cfg.generate.num_samples >= cfg.select.top_k


def test_unknown_key_raises(tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / "rsi.yaml").read_text())
    raw["generate"]["typo_knob"] = 1
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="typo_knob"):
        load_config(path)


def test_invalid_top_k_raises(tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / "rsi.yaml").read_text())
    raw["select"]["top_k"] = raw["generate"]["num_samples"] + 1
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="top_k"):
        load_config(path)


def test_negative_judge_weight_and_inverted_propose_bounds_raise(tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / "rsi.yaml").read_text())
    raw["judge"]["weights"]["directness"] = -0.5
    raw["propose"]["min_mean_score"] = 9.0
    raw["propose"]["max_mean_score"] = 3.0
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError) as exc_info:
        load_config(path)
    msg = str(exc_info.value)
    assert "weights" in msg
    assert "min_mean_score" in msg
