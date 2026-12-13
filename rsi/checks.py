from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from .prompts import FENCE_RE, strip_thinking


@dataclass
class CheckResult:
    passed: bool | None
    detail: str = ""


NUMBER_RE = re.compile(
    r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:(?:/\d+)|(?:[eE][-+]?\d+))?"
)


def extract_code_blocks(text: str) -> list[str]:
    clean = strip_thinking(text or "")
    return [block.strip() for block in FENCE_RE.findall(clean) if block.strip()]


def extract_solution_code(text: str) -> str:
    clean = strip_thinking(text or "")
    blocks = [block.strip() for block in FENCE_RE.findall(clean) if block.strip()]
    if blocks:
        return max(blocks, key=len)
    return clean.strip()


def _parse_number(text: str) -> Fraction | None:
    match = NUMBER_RE.fullmatch((text or "").strip())
    if not match:
        return None
    raw = match.group(0).replace(",", "")
    try:
        return Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return None


def _last_number(text: str) -> Fraction | None:
    matches = list(NUMBER_RE.finditer(text or ""))
    if not matches:
        return None
    raw = matches[-1].group(0).replace(",", "")
    try:
        return Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return None


def _normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n.,;:!?\"'`")


def exact_check(response: str, answer: str) -> CheckResult:
    visible = strip_thinking(response or "")
    target = _parse_number(answer)
    if target is not None:
        got = _last_number(visible)
        if got is None:
            return CheckResult(False, f"no number found (expected {answer})")
        return CheckResult(
            got == target,
            f"expected {target}, got {got}",
        )

    normalized_answer = _normalize_text(answer)
    normalized_response = _normalize_text(visible)
    if normalized_response == normalized_answer:
        return CheckResult(True, "exact match")
    last_line = (
        _normalize_text(visible.strip().splitlines()[-1]) if visible.strip() else ""
    )
    if last_line == normalized_answer:
        return CheckResult(True, "match on final line")
    if normalized_answer and re.search(
        rf"(?<!\w){re.escape(normalized_answer)}(?!\w)", normalized_response
    ):
        return CheckResult(True, "answer contained in response")
    return CheckResult(False, f"expected {answer!r}")


def regex_check(response: str, pattern: str) -> CheckResult:
    visible = strip_thinking(response or "")
    try:
        matched = re.search(pattern, visible, re.IGNORECASE | re.MULTILINE)
    except re.error as exc:
        return CheckResult(None, f"invalid regex: {exc}")
    return CheckResult(
        bool(matched), "regex matched" if matched else "regex did not match"
    )


def run_python_check(code: str, test: str, timeout: float = 10.0) -> CheckResult:
    if not test or not test.strip():
        return CheckResult(None, "empty test")
    if not code.strip():
        return CheckResult(False, "empty solution")
    with tempfile.TemporaryDirectory(prefix="rsi-check-") as tmp:
        solution = Path(tmp) / "solution.py"
        solution.write_text(code)
        harness = (
            "import importlib.util\n"
            f"spec = importlib.util.spec_from_file_location('solution', {str(solution)!r})\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "scope = dict(vars(module))\n"
            f"exec({test!r}, scope)\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return CheckResult(False, f"timed out after {timeout}s")
        if proc.returncode == 0:
            return CheckResult(True, "tests passed")
        detail = (proc.stderr or proc.stdout or "test failed").strip()
        return CheckResult(False, detail[-500:])


def grade_task(
    task: dict[str, Any], response: str, timeout: float = 10.0
) -> CheckResult:
    checks = task.get("checks")
    if not checks:
        return CheckResult(None, "no automated check")
    if isinstance(checks, str):
        try:
            checks = json.loads(checks)
        except json.JSONDecodeError:
            return CheckResult(None, f"unparseable checks: {checks[:120]}")
    if not isinstance(checks, dict):
        return CheckResult(None, "checks must be an object")

    kind = checks.get("type")
    if kind == "python":
        return run_python_check(
            extract_solution_code(response), checks.get("test", ""), timeout=timeout
        )
    if kind == "exact":
        return exact_check(response, str(checks.get("answer", "")))
    if kind == "regex":
        return regex_check(response, str(checks.get("pattern", "")))
    return CheckResult(None, f"unknown check type: {kind}")
