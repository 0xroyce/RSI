from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import ConfigError, RSIConfig

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TRUE_VALUES = {"1", "true", "yes", "y", "on"}
_FALSE_VALUES = {"0", "false", "no", "n", "off"}
_NULL_VALUES = {"null", "none", "~"}

_DOUBLE_QUOTE_ESCAPES = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    '"': '"',
    "\\": "\\",
}


def _unescape_double_quoted(raw: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == "\\" and i + 1 < len(raw) and raw[i + 1] in _DOUBLE_QUOTE_ESCAPES:
            out.append(_DOUBLE_QUOTE_ESCAPES[raw[i + 1]])
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_value(raw: str) -> str:
    value = raw.strip()
    if not value:
        return ""
    if value[0] in {"'", '"'}:
        quote = value[0]
        escaped = False
        for idx in range(1, len(value)):
            ch = value[idx]
            if quote == '"' and escaped:
                escaped = False
                continue
            if quote == '"' and ch == "\\":
                escaped = True
                continue
            if ch == quote:
                inner = value[1:idx]
                return _unescape_double_quoted(inner) if quote == '"' else inner
        return value[1:]
    for idx, ch in enumerate(value):
        if ch == "#" and idx > 0 and value[idx - 1].isspace():
            return value[:idx].rstrip()
    return value


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse standard .env key=value lines without third-party dependencies."""
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") and len(line) > 7:
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not _KEY_RE.match(key):
            continue
        values[key] = _parse_value(raw_value)
    return values


def find_env_file(
    env_file: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
) -> Path | None:
    """Resolve an explicit .env path or auto-discover .env near CWD / config."""
    explicit = env_file or os.environ.get("RSI_ENV_FILE")
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise ConfigError(f"Env file not found: {path}")
        return path

    candidates: list[Path] = [Path.cwd() / ".env"]
    if config_path is not None:
        resolved = Path(config_path).resolve()
        candidates.append(resolved.parent / ".env")
        candidates.append(resolved.parent.parent / ".env")
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate
    return None


def load_dotenv(
    env_file: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
    override: bool = False,
) -> Path | None:
    """Load variables from .env into os.environ (shell env wins unless override=True)."""
    path = find_env_file(env_file, config_path=config_path)
    if path is None:
        return None
    parsed = parse_dotenv(path.read_text(encoding="utf-8"))
    for key, value in parsed.items():
        if value == "":
            continue
        if override or key not in os.environ or os.environ[key] == "":
            os.environ[key] = value
    return path


def _parse_bool(key: str, raw: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    raise ConfigError(f"Invalid boolean for {key}: {raw!r} (expected true/false)")


def _parse_int(key: str, raw: str) -> int:
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Invalid integer for {key}: {raw!r}") from exc


def _parse_float(key: str, raw: str) -> float:
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Invalid float for {key}: {raw!r}") from exc


def _parse_opt_str(raw: str) -> str | None:
    stripped = raw.strip()
    if not stripped or stripped.lower() in _NULL_VALUES:
        return None
    return stripped


def _parse_opt_bool(key: str, raw: str) -> bool | None:
    stripped = raw.strip()
    if not stripped or stripped.lower() in _NULL_VALUES:
        return None
    return _parse_bool(key, raw)


# Each entry maps ENV_VAR -> (dot_path_in_RSIConfig, type_kind).
ENV_MAP: dict[str, tuple[str, str]] = {
    # Hugging Face Hub & publishing
    "RSI_HUB_PUSH": ("hub.push", "bool"),
    "RSI_HUB_PRIVATE": ("hub.private", "bool"),
    "RSI_HUB_DATASET_REPO": ("hub.dataset_repo", "opt_str"),
    "RSI_HUB_MODEL_REPO": ("hub.model_repo", "opt_str"),
    "RSI_HUB_TOKEN_ENV": ("hub.token_env", "str"),
    # Run & top-level
    "RSI_RUN_NAME": ("run_name", "str"),
    "RSI_WORKDIR": ("workdir", "str"),
    "RSI_BASE_MODEL": ("base_model", "str"),
    "RSI_ITERATIONS": ("iterations", "int"),
    "RSI_TASKS_PER_ITERATION": ("tasks_per_iteration", "int"),
    "RSI_SEED": ("seed", "int"),
    # Chat template / thinking mode
    "RSI_SYSTEM_PROMPT": ("chat.system_prompt", "opt_raw_str"),
    "RSI_ENABLE_THINKING": ("chat.enable_thinking", "opt_bool"),
    "RSI_REASONING_EFFORT": ("chat.reasoning_effort", "opt_str"),
    # Datasets
    "RSI_DATA_SEED": ("data.seed", "str"),
    "RSI_DATA_EVAL": ("data.eval", "str"),
    "RSI_DATA_TEST": ("data.test", "opt_str"),
    "RSI_DATA_PROBES": ("data.probes", "opt_str"),
    "RSI_DATA_GENERAL": ("data.general", "opt_str"),
    "RSI_DATA_SEED_SPLIT": ("data.seed_split", "str"),
    "RSI_DATA_EVAL_SPLIT": ("data.eval_split", "str"),
    "RSI_DATA_TEST_SPLIT": ("data.test_split", "str"),
    "RSI_DATA_PROBES_SPLIT": ("data.probes_split", "opt_str"),
    "RSI_DATA_PROMPT_FIELD": ("data.prompt_field", "str"),
    "RSI_DATA_REFERENCE_FIELD": ("data.reference_field", "str"),
    "RSI_EVAL_PASS_K": ("data.eval_pass_k", "int"),
    # Judge
    "RSI_JUDGE_MODEL": ("judge.model", "str"),
    "RSI_JUDGE_EVAL_MODEL": ("judge.eval_model", "opt_str"),
    "RSI_JUDGE_EVAL_SHOW_REFERENCE": ("judge.eval_show_reference", "bool"),
    # Generation / hardware
    "RSI_GENERATE_BACKEND": ("generate.backend", "str"),
    "RSI_GENERATE_NUM_SAMPLES": ("generate.num_samples", "int"),
    "RSI_GENERATE_BATCH_SIZE": ("generate.batch_size", "int"),
    "RSI_GENERATE_DTYPE": ("generate.dtype", "str"),
    "RSI_TRUST_REMOTE_CODE": ("generate.trust_remote_code", "bool"),
    # Training / hardware
    "RSI_TRAIN_BACKEND": ("train.backend", "str"),
    "RSI_TRAIN_RESUME_FROM": ("train.resume_from", "str"),
    "RSI_TRAIN_CUMULATIVE": ("train.cumulative", "bool"),
    "RSI_TRAIN_LOAD_IN_4BIT": ("train.load_in_4bit", "bool"),
    "RSI_TRAIN_MAX_SEQ_LENGTH": ("train.max_seq_length", "int"),
    "RSI_TRAIN_BATCH_SIZE": ("train.batch_size", "int"),
    "RSI_TRAIN_GRAD_ACCUM": ("train.grad_accum", "int"),
    "RSI_TRAIN_EPOCHS": ("train.epochs", "float"),
    "RSI_TRAIN_MAX_STEPS": ("train.max_steps", "int"),
    "RSI_TRAIN_LR": ("train.lr", "float"),
    "RSI_TRAIN_R": ("train.r", "int"),
    "RSI_TRAIN_SEED": ("train.seed", "int"),
    "RSI_TRAIN_WARMUP_RATIO": ("train.warmup_ratio", "float"),
    "RSI_TRAIN_MERGE": ("train.merge", "bool"),
    "RSI_TRAIN_MIN_DISTINCT_2": ("train.min_distinct_2", "float"),
    "RSI_TRAIN_MIN_JUDGE_PARSE_RATE": ("train.min_judge_parse_rate", "float"),
    "RSI_TRAIN_PREFERENCE_ENABLED": ("train.preference.enabled", "bool"),
    "RSI_TRAIN_PREFERENCE_METHOD": ("train.preference.method", "str"),
    "RSI_TRAIN_PREFERENCE_ON_POLICY": ("train.preference.on_policy", "bool"),
    "RSI_TRAIN_PREFERENCE_NLL_ALPHA": ("train.preference.nll_alpha", "float"),
}


def _set_nested(obj: Any, dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    target = obj
    for part in parts[:-1]:
        target = getattr(target, part)
    setattr(target, parts[-1], value)


def apply_env_overrides(
    cfg: RSIConfig,
    environ: Mapping[str, str] | None = None,
) -> RSIConfig:
    """Apply non-empty RSI_* environment variables onto a loaded RSIConfig."""
    env = os.environ if environ is None else environ
    for key, (attr_path, kind) in ENV_MAP.items():
        raw = env.get(key)
        if raw is None or raw == "":
            continue
        if kind == "bool":
            value: Any = _parse_bool(key, raw)
        elif kind == "int":
            value = _parse_int(key, raw)
        elif kind == "float":
            value = _parse_float(key, raw)
        elif kind == "opt_str":
            value = _parse_opt_str(raw)
        elif kind == "opt_raw_str":
            stripped = raw.strip()
            value = None if (not stripped or stripped.lower() in _NULL_VALUES) else raw
        elif kind == "opt_bool":
            value = _parse_opt_bool(key, raw)
        else:
            value = raw.strip()
        _set_nested(cfg, attr_path, value)
        if key == "RSI_SEED" and not env.get("RSI_TRAIN_SEED"):
            cfg.train.seed = value
    return cfg
