from __future__ import annotations

import json
import re
import secrets
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from .prompts import FENCE_RE, PYTHON_FENCE_RE, strip_thinking


@dataclass
class CheckResult:
    passed: bool | None
    detail: str = ""


_NUM_CORE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
# Avoid treating hyphens inside dates/ranges (e.g. 2024-01-01, 10-20) as unary minus.
NUMBER_RE = re.compile(
    rf"(?<![\d.A-Za-z])([-+]?(?:(?:{_NUM_CORE})(?:[eE][-+]?\d+)?(?:/\d+)?))"
)
PURE_NUMBER_RE = re.compile(
    rf"^\s*([-+]?(?:(?:\d+\s+\d+/\d+)|(?:\d+/\d+)|(?:(?:{_NUM_CORE})(?:[eE][-+]?\d+)?)))\s*%?\s*$"
)
MIXED_FRAC_RE = re.compile(r"(?<![\d.])([-+]?\d+)\s+(\d+)/(\d+)(?![\d/])")
LATEX_FRAC_RE = re.compile(r"\\d?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
UNCLOSED_PY_FENCE_RE = re.compile(
    r"```(?:python3?|py)?[ \t]*\r?\n(.*)\Z", re.DOTALL | re.IGNORECASE
)
NEGATION_PREFIX_RE = re.compile(
    r"\b(?:not|isn't|is not|never|neither|rather than|instead of)\s+$",
    re.IGNORECASE,
)


def _clean_code_block(block: str) -> str:
    return textwrap.dedent(block.replace("\r\n", "\n")).strip()


def extract_solution_code(text: str) -> str:
    clean = strip_thinking(text or "")
    py_blocks = [
        _clean_code_block(b) for b in PYTHON_FENCE_RE.findall(clean) if b.strip()
    ]
    all_blocks = [_clean_code_block(b) for b in FENCE_RE.findall(clean) if b.strip()]
    candidates = py_blocks or all_blocks
    if not candidates:
        unclosed = UNCLOSED_PY_FENCE_RE.search(clean)
        if unclosed and unclosed.group(1).strip():
            return _clean_code_block(unclosed.group(1))
        return clean.strip()
    def_blocks = [
        b for b in candidates if re.search(r"^\s*(?:def|class)\s+\w+", b, re.MULTILINE)
    ]
    pool = def_blocks or candidates
    return max(pool, key=len)


def _extract_boxed(text: str) -> str | None:
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    for pos in range(start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
    return None


def _preprocess_math(text: str) -> str:
    cleaned = (text or "").replace("\u2212", "-").replace("\u2013", "-")
    cleaned = LATEX_FRAC_RE.sub(r"\1/\2", cleaned)
    cleaned = re.sub(r"(?<=[:=\s(])-\s+(?=\d|\.)", "-", cleaned)
    cleaned = re.sub(r"^-\s+(?=\d|\.)", "-", cleaned)
    return cleaned


def _fraction_from_token(raw: str) -> Fraction | None:
    token = raw.strip().replace(",", "")
    if not token:
        return None
    mixed = re.fullmatch(r"([-+]?\d+)\s+(\d+)/(\d+)", token)
    if mixed:
        whole = int(mixed.group(1))
        num = int(mixed.group(2))
        den = int(mixed.group(3))
        if den == 0:
            return None
        sign = -1 if mixed.group(1).startswith("-") else 1
        return Fraction(whole, 1) + sign * Fraction(num, den)
    if "/" in token and "." in token:
        return None
    try:
        return Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None


def _parse_number(text: str) -> tuple[Fraction, bool] | None:
    """Parse a pure numeric target answer; returns (Fraction, is_percent)."""
    pre = _preprocess_math((text or "").strip())
    if not pre:
        return None
    is_percent = pre.endswith("%")
    match = PURE_NUMBER_RE.fullmatch(pre)
    if not match:
        return None
    value = _fraction_from_token(match.group(1))
    if value is None:
        return None
    return value, is_percent


def _last_number(text: str) -> tuple[Fraction, bool, bool] | None:
    """Return (value, is_percent, is_negated) for the final parseable number."""
    pre = _preprocess_math(text)
    boxed = _extract_boxed(pre)
    search_text = boxed if boxed else pre

    # Collect mixed fractions and plain numbers with spans, pick rightmost valid.
    hits: list[tuple[int, int, Fraction, bool]] = []
    for m in MIXED_FRAC_RE.finditer(search_text):
        val = _fraction_from_token(m.group(0))
        if val is not None:
            pct = m.end() < len(search_text) and search_text[m.end()] == "%"
            hits.append((m.start(), m.end(), val, pct))
    for m in NUMBER_RE.finditer(search_text):
        # Skip numbers contained inside an already-matched mixed fraction.
        if any(s <= m.start() and m.end() <= e for s, e, _, _ in hits):
            continue
        val = _fraction_from_token(m.group(1))
        if val is not None:
            pct = m.end() < len(search_text) and search_text[m.end()] == "%"
            hits.append((m.start(), m.end(), val, pct))
    if not hits:
        return None
    hits.sort(key=lambda item: item[1])
    start, _end, val, pct = hits[-1]
    prefix = search_text[max(0, start - 32) : start]
    negated = bool(NEGATION_PREFIX_RE.search(prefix))
    return val, pct, negated


def _numbers_match(
    got: Fraction,
    got_pct: bool,
    target: Fraction,
    target_pct: bool,
) -> bool:
    candidates = [got]
    if target_pct and not got_pct:
        candidates.append(got * 100)
    elif not target_pct and got_pct:
        candidates.append(got / 100)
    for cand in candidates:
        if cand == target:
            return True
        tol = (
            1e-6
            if target.denominator == 1
            else 1e-4 * max(1.0, abs(float(target)))
        )
        if abs(float(cand) - float(target)) <= tol:
            return True
    return False


def _normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n.,;:!?\"'`")


def exact_check(response: str, answer: str | None) -> CheckResult:
    if answer is None or not str(answer).strip():
        return CheckResult(None, "empty expected answer")
    answer_str = str(answer)
    visible = strip_thinking(response or "")
    if not visible:
        return CheckResult(False, f"empty visible response (expected {answer_str})")

    parsed_target = _parse_number(answer_str)
    if parsed_target is not None:
        target, target_pct = parsed_target
        parsed_got = _last_number(visible)
        if parsed_got is None:
            return CheckResult(False, f"no number found (expected {answer_str})")
        got, got_pct, negated = parsed_got
        if negated:
            return CheckResult(False, f"negated number (expected {target}, got not {got})")
        matched = _numbers_match(got, got_pct, target, target_pct)
        return CheckResult(matched, f"expected {target}, got {got}")

    normalized_answer = _normalize_text(answer_str)
    if not normalized_answer:
        return CheckResult(None, "empty normalized expected answer")
    normalized_response = _normalize_text(visible)
    if normalized_response == normalized_answer:
        return CheckResult(True, "exact match")
    last_line = (
        _normalize_text(visible.strip().splitlines()[-1]) if visible.strip() else ""
    )
    if last_line == normalized_answer:
        return CheckResult(True, "match on final line")
    pattern = re.compile(rf"(?<!\w){re.escape(normalized_answer)}(?!\w)")
    for match in pattern.finditer(normalized_response):
        prefix = normalized_response[max(0, match.start() - 32) : match.start()]
        if not NEGATION_PREFIX_RE.search(prefix):
            return CheckResult(True, "answer contained in response")
    return CheckResult(False, f"expected {answer_str!r}")


def regex_check(response: str, pattern: str | None) -> CheckResult:
    if pattern is None or not str(pattern).strip():
        return CheckResult(None, "empty regex pattern")
    visible = strip_thinking(response or "")
    try:
        matched = re.search(
            str(pattern), visible, re.IGNORECASE | re.MULTILINE
        )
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
    sentinel = f"__RSI_PASS_{secrets.token_hex(8)}__"
    with tempfile.TemporaryDirectory(prefix="rsi-check-") as tmp:
        solution = Path(tmp) / "solution.py"
        solution.write_text(code, encoding="utf-8")
        harness = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('solution', {str(solution)!r})\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "sys.modules['solution'] = module\n"
            "spec.loader.exec_module(module)\n"
            f"compiled = compile({test!r}, 'test.py', 'exec')\n"
            "exec(compiled, module.__dict__)\n"
            f"print({sentinel!r})\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                cwd=tmp,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return CheckResult(False, f"timed out after {timeout}s")
        if proc.returncode == 0 and sentinel in (proc.stdout or ""):
            return CheckResult(True, "tests passed")
        if proc.returncode == 0:
            return CheckResult(
                False, "process exited before completing tests (possible sys.exit(0))"
            )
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
            extract_solution_code(response),
            str(checks.get("test") or ""),
            timeout=timeout,
        )
    if kind == "exact":
        return exact_check(response, checks.get("answer"))
    if kind == "regex":
        return regex_check(response, checks.get("pattern"))
    return CheckResult(None, f"unknown check type: {kind}")
