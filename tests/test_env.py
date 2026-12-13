from __future__ import annotations

import os
from pathlib import Path

import pytest

from rsi.cli import build_parser, cmd_iterate
from rsi.config import ConfigError, config_dict, load_config, save_config
from rsi.env import apply_env_overrides, load_dotenv, parse_dotenv


def test_parse_dotenv_handles_quotes_exports_comments_and_blanks():
    text = """
    # top comment
    HF_TOKEN=hf_abc123 # inline comment
    export RSI_RUN_NAME="my-run"
    RSI_SYSTEM_PROMPT="Line 1\\nLine 2"
    RSI_DATA_SEED='data/custom #1.jsonl'
    RSI_HUB_MODEL_REPO=
    INVALID-KEY=ignored
    """
    parsed = parse_dotenv(text)
    assert parsed["HF_TOKEN"] == "hf_abc123"
    assert parsed["RSI_RUN_NAME"] == "my-run"
    assert parsed["RSI_SYSTEM_PROMPT"] == "Line 1\nLine 2"
    assert parsed["RSI_DATA_SEED"] == "data/custom #1.jsonl"
    assert parsed["RSI_HUB_MODEL_REPO"] == ""
    assert "INVALID-KEY" not in parsed


def test_dotenv_auto_discovery_and_shell_precedence(
    tmp_path, monkeypatch, enable_dotenv_discovery
):
    (tmp_path / ".env").write_text(
        "HF_TOKEN=hf_from_dotenv\n"
        "RSI_RUN_NAME=from-dotenv\n"
        "RSI_HUB_DATASET_REPO=alice/data\n"
        "RSI_HUB_MODEL_REPO=alice/model\n"
        "RSI_HUB_PUSH=true\n"
        "RSI_BASE_MODEL=\n"
    )
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    cfg_copy = cfg_dir / "rsi.yaml"
    cfg_copy.write_text(Path("configs/rsi.yaml").read_text())

    # Shell env var overrides .env
    monkeypatch.setenv("RSI_RUN_NAME", "from-shell")
    monkeypatch.chdir(tmp_path)

    cfg = load_config(cfg_copy)
    assert os.environ["HF_TOKEN"] == "hf_from_dotenv"
    assert cfg.run_name == "from-shell"  # shell beats .env
    assert cfg.hub.push is True
    assert cfg.hub.dataset_repo == "alice/data"
    assert cfg.hub.model_repo == "alice/model"
    assert cfg.base_model == "unsloth/Qwen3.5-4B"  # blank in .env keeps YAML value

    # HF_TOKEN must never leak into saved config.yaml / config_dict
    saved = tmp_path / "saved.yaml"
    save_config(cfg, saved)
    assert "hf_from_dotenv" not in saved.read_text()
    assert "hf_from_dotenv" not in str(config_dict(cfg))


def test_env_overrides_hub_and_local_paths(tmp_path):
    env_file = tmp_path / "custom.env"
    env_file.write_text(
        "RSI_HUB_PUSH=true\n"
        "RSI_HUB_PRIVATE=false\n"
        "RSI_HUB_DATASET_REPO=alice/ds\n"
        "RSI_HUB_MODEL_REPO=none\n"
        "RSI_WORKDIR=/tmp/rsi-runs\n"
        "RSI_RUN_NAME=exp-1\n"
        "RSI_BASE_MODEL=Qwen/Qwen2.5-7B-Instruct\n"
        "RSI_DATA_SEED=data/custom_seed.jsonl\n"
        "RSI_DATA_EVAL=data/custom_eval.jsonl\n"
    )
    cfg = load_config("configs/rsi.yaml", env_file=env_file)
    assert cfg.hub.push is True
    assert cfg.hub.private is False
    assert cfg.hub.dataset_repo == "alice/ds"
    assert cfg.hub.model_repo is None
    assert cfg.workdir == "/tmp/rsi-runs"
    assert cfg.run_name == "exp-1"
    assert cfg.base_model == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg.data.seed == "data/custom_seed.jsonl"
    assert cfg.data.eval == "data/custom_eval.jsonl"


def test_invalid_env_values_and_missing_env_file_raise(tmp_path):
    cfg = load_config("configs/rsi.yaml", use_env=False)
    with pytest.raises(ConfigError, match="RSI_HUB_PUSH"):
        apply_env_overrides(cfg, {"RSI_HUB_PUSH": "maybe"})
    with pytest.raises(ConfigError, match="RSI_HUB_PRIVATE"):
        apply_env_overrides(cfg, {"RSI_HUB_PRIVATE": "nope"})
    with pytest.raises(ConfigError, match="Env file not found"):
        load_dotenv(tmp_path / "does-not-exist.env")


def test_cli_env_file_supplies_hub_repos_for_push(tmp_path, monkeypatch):
    env_file = tmp_path / "prod.env"
    env_file.write_text(
        "HF_TOKEN=hf_cli_token\n"
        "RSI_HUB_DATASET_REPO=bob/rsi-data\n"
        "RSI_HUB_MODEL_REPO=bob/rsi-model\n"
    )

    captured: dict[str, object] = {}

    def fake_run_loop(cfg, *, iterations=None, push=None, resume=False):
        captured["dataset_repo"] = cfg.hub.dataset_repo
        captured["model_repo"] = cfg.hub.model_repo
        captured["push"] = push
        captured["resume"] = resume
        out = tmp_path / "run"
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text("[]")
        return out

    monkeypatch.setattr("rsi.loop.run_loop", fake_run_loop)
    parser = build_parser()
    args = parser.parse_args(
        [
            "--env-file",
            str(env_file),
            "iterate",
            "--config",
            "configs/rsi.yaml",
            "--setup-only",
            "--push",
        ]
    )
    assert cmd_iterate(args) == 0
    assert captured == {
        "dataset_repo": "bob/rsi-data",
        "model_repo": "bob/rsi-model",
        "push": True,
        "resume": False,
    }
    assert os.environ["HF_TOKEN"] == "hf_cli_token"


def test_start_sh_roundtrip_unescapes_and_preserves_custom_keys(tmp_path):
    import subprocess

    env_path = tmp_path / "wizard.env"
    env_path.write_text(
        'HF_TOKEN=hf_existing # trailing comment\n'
        'RSI_RUN_NAME="exp \\"alpha\\""\n'
        'MY_CUSTOM_KEY=keep_me\n'
    )
    # Feed Enter for every prompt (defaults keep existing values and skip optional sections).
    script = Path(__file__).parents[1] / "start.sh"
    proc = subprocess.run(
        ["bash", str(script), "--env-only", "--env-file", str(env_path)],
        input="\n" * 12,
        text=True,
        capture_output=True,
        check=True,
    )
    assert proc.returncode == 0
    parsed = parse_dotenv(env_path.read_text())
    assert parsed["HF_TOKEN"] == "hf_existing"
    assert parsed["RSI_RUN_NAME"] == 'exp "alpha"'
    assert parsed["MY_CUSTOM_KEY"] == "keep_me"
    # Blank unset keys must not overwrite YAML defaults
    assert parsed["RSI_WORKDIR"] == ""
    assert parsed["RSI_HUB_PUSH"] == ""
