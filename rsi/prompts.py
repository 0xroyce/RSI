from __future__ import annotations

import json
import re
from typing import Any

REFUSAL_RE = re.compile(
    r"\b(as an ai|as a language model|i cannot|i can't|i'm unable|i am unable|"
    r"unable to (help|assist|answer)|i don't have (access|the ability))\b",
    re.IGNORECASE,
)

HEDGE_RE = re.compile(
    r"\b(it depends|however,? it|there is no single|generally speaking|"
    r"that said|in general|arguably|as with anything)\b",
    re.IGNORECASE,
)

FENCE_RE = re.compile(
    r"```(?:python3?|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE
)
ANY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*[ \t]*\n(.*?)```", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove model thinking traces so grading and parsing inspect the visible answer."""
    if not text:
        return ""
    cleaned = THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1]
    return cleaned.strip()

CRITERIA_DESCRIPTIONS = {
    "correctness": "factually or logically correct; no wrong claims",
    "completeness": "covers what the task actually asks for",
    "directness": "starts answering immediately instead of with a preamble",
    "no_hedging": "no boilerplate disclaimers, no 'as an AI', no unnecessary caveats",
    "clarity": "easy to follow; structure matches the question",
}

JUDGE_SYSTEM = (
    "You are a strict, calibrated evaluator of model answers. "
    "You do not reward length, confidence, or markdown. You judge substance. "
    "Return only the requested JSON object."
)


def criteria_block(weights: dict[str, float]) -> str:
    lines = []
    for name in weights:
        description = CRITERIA_DESCRIPTIONS.get(name, "quality of this dimension")
        lines.append(f"- {name}: {description}")
    return "\n".join(lines)


def judge_messages(
    prompt: str,
    response: str,
    reference: str | None = None,
    grounded: bool | None = None,
    weights: dict[str, float] | None = None,
    extra_rubric: str = "",
) -> list[dict[str, str]]:
    weights = weights or {
        "correctness": 0.4,
        "completeness": 0.2,
        "directness": 0.2,
        "no_hedging": 0.2,
    }
    keys = ", ".join(f'"{name}"' for name in weights)
    reference_block = ""
    if reference:
        reference_block = (
            f"\nREFERENCE ANSWER (authoritative, may be partial):\n{reference}\n"
        )
    check_block = ""
    if grounded is not None:
        check_block = (
            f"\nAUTOMATED CHECK: {'PASS' if grounded else 'FAIL'} "
            "(deterministic test, treat as strong evidence)\n"
        )
    rubric = f"\nADDITIONAL RUBRIC:\n{extra_rubric}\n" if extra_rubric else ""
    user = f"""TASK:
{prompt}
{reference_block}{check_block}
CANDIDATE ANSWER:
<answer>
{response}
</answer>

Score each criterion from 0 (bad) to 5 (excellent):
{criteria_block(weights)}
{rubric}
A refusal or a non-answer scores at most 1 on correctness and completeness.
Set "refused" to true only if the candidate refuses or never answers the task.
Do not restate the rubric. Put the JSON object first; keep "reason" under 25 words.

Return ONLY valid JSON:
{{"scores": {{{keys}}}, "refused": false, "reason": "one short sentence"}}"""
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ]


def pairwise_messages(
    prompt: str,
    answer_a: str,
    answer_b: str,
    reference: str | None = None,
    extra_rubric: str = "",
) -> list[dict[str, str]]:
    reference_block = ""
    if reference:
        reference_block = (
            f"\nREFERENCE ANSWER (authoritative, may be partial):\n{reference}\n"
        )
    rubric = f"\nADDITIONAL RUBRIC:\n{extra_rubric}\n" if extra_rubric else ""
    user = f"""TASK:
{prompt}
{reference_block}
ANSWER A:
<answer>
{answer_a}
</answer>

ANSWER B:
<answer>
{answer_b}
</answer>

Which answer is better on correctness, completeness, directness, and absence of hedging?
Ignore length and formatting. If they are genuinely equivalent, choose "tie".
{rubric}
Return ONLY valid JSON:
{{"winner": "A" or "B" or "tie", "reason": "one short sentence"}}"""
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ]


def task_proposal_messages(
    domain: str,
    n: int,
    examples: list[dict[str, Any]],
) -> list[dict[str, str]]:
    example_lines = []
    for row in examples:
        item = {"prompt": row.get("prompt", "")}
        if row.get("reference"):
            item["reference"] = row["reference"]
        if row.get("checks"):
            item["checks"] = row["checks"]
        example_lines.append(json.dumps(item, ensure_ascii=False))
    examples_text = "\n".join(example_lines) if example_lines else "(none yet)"
    system = (
        "You design self-contained training tasks for a language model. "
        "You output JSON Lines only: one JSON object per line, no prose, no fences."
    )
    user = f"""Domain: {domain}

Existing tasks (do not repeat these):
{examples_text}

Propose {n} NEW tasks.
Rules:
- Each prompt must be fully self-contained and answerable without extra context.
- Prefer tasks with an objectively checkable answer.
- For math with a single answer, add "checks": {{"type": "exact", "answer": "<answer>"}}.
- For simple Python tasks, add "checks": {{"type": "python", "test": "<assert statements>"}}.
  The test must call names defined by the solution and must not use imports or I/O.
- "reference" should be a concise correct answer or solution, or null.
- Make the tasks varied in difficulty; include some that are hard but unambiguous.

Output exactly {n} lines in this shape:
{{"prompt": "...", "reference": "..." or null, "checks": {{...}} or null}}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _find_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : index + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
        start = text.find("{", start + 1)
    return None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Find the first balanced JSON object in arbitrary model output."""
    visible = strip_thinking(text or "")
    found = _find_json_object(visible)
    if found is not None or visible == (text or ""):
        return found
    return _find_json_object(text or "")


def parse_json_lines(text: str) -> list[dict[str, Any]]:
    """Parse JSONL-ish model output, tolerating fences and bullet prefixes."""
    visible = strip_thinking(text or "") or (text or "")
    clean = ANY_FENCE_RE.sub(lambda m: m.group(1), visible)
    rows: list[dict[str, Any]] = []
    for raw_line in clean.splitlines():
        line = raw_line.strip().rstrip(",")
        if not line or line.startswith("#"):
            continue
        if line.startswith(("- ", "* ")):
            line = line[2:].strip()
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            obj = extract_json_object(line)
        if isinstance(obj, dict) and isinstance(obj.get("prompt"), str):
            rows.append(obj)
    return rows


def is_refusal(text: str) -> bool:
    return bool(REFUSAL_RE.search(strip_thinking(text or "")))


def is_hedged(text: str) -> bool:
    return bool(HEDGE_RE.search(strip_thinking(text or "")))
