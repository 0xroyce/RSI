from __future__ import annotations

import os

import pytest

import rsi.env as rsi_env

_ORIG_FIND_ENV_FILE = rsi_env.find_env_file


_SECRET_ENV_KEYS = frozenset(
    {
        "HF_TOKEN",
        "GITHUB_TOKEN",
        "SERPAPI_API_KEY",
        "TAVILY_API_KEY",
        "BRAVE_API_KEY",
        "EXA_API_KEY",
        "SERPER_API_KEY",
        "SEARXNG_URL",
    }
)


@pytest.fixture(autouse=True)
def _isolate_user_dotenv(monkeypatch):
    """Prevent a user's local .env or shell RSI_* / API key vars from affecting unit tests."""
    for key in list(os.environ):
        if key.startswith("RSI_") or key in _SECRET_ENV_KEYS:
            monkeypatch.delenv(key, raising=False)

    def _explicit_only(env_file=None, *, config_path=None):
        if env_file is None and not os.environ.get("RSI_ENV_FILE"):
            return None
        return _ORIG_FIND_ENV_FILE(env_file, config_path=config_path)

    monkeypatch.setattr(rsi_env, "find_env_file", _explicit_only)


@pytest.fixture
def enable_dotenv_discovery(monkeypatch):
    """Re-enable .env auto-discovery inside tests that exercise it in tmp_path."""
    monkeypatch.setattr(rsi_env, "find_env_file", _ORIG_FIND_ENV_FILE)
