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


def _parse_opt_str(raw: str) -> str | None:
    stripped = raw.strip()
    if not stripped or stripped.lower() in _NULL_VALUES:
        return None
    return stripped


# Focused .env / shell overrides: credentials/Hub targets plus common local path/model swaps.
# All training, LoRA, judge, and DPO hyperparameters live in configs/*.yaml.
ENV_MAP: dict[str, tuple[str, str]] = {
    # Hugging Face Hub & publishing
    "RSI_HUB_PUSH": ("hub.push", "bool"),
    "RSI_HUB_PRIVATE": ("hub.private", "bool"),
    "RSI_HUB_DATASET_REPO": ("hub.dataset_repo", "opt_str"),
    "RSI_HUB_MODEL_REPO": ("hub.model_repo", "opt_str"),
    # Optional local overrides
    "RSI_WORKDIR": ("workdir", "str"),
    "RSI_RUN_NAME": ("run_name", "str"),
    "RSI_BASE_MODEL": ("base_model", "str"),
    "RSI_DATA_SEED": ("data.seed", "str"),
    "RSI_DATA_EVAL": ("data.eval", "str"),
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
        elif kind == "opt_str":
            value = _parse_opt_str(raw)
        else:
            value = raw.strip()
        _set_nested(cfg, attr_path, value)
    return cfg
