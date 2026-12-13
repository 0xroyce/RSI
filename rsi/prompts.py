from __future__ import annotations

import json
import re
from typing import Any

# Normalize curly apostrophes before matching refusal/hedge patterns.
_APOSTROPHE_TRANSLATION = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'"})

REFUSAL_RE = re.compile(
    r"\b("
    r"as an ai(?:\s+(?:language\s+model|assistant|model))?(?=[,.\s]|$)|"
    r"as a language model|"
    r"i(?:'m| am)?\s*(?:sorry|apologize)[,.]?\s+(?:but\s+)?i\s+(?:cannot|can't|won't|will not|am unable|am not able|must decline|must refuse)|"
    r"i\s+(?:cannot|can't)\s+(?:help|assist|answer|fulfill|comply|provide|do that|respond|generate|discuss)|"
    r"i(?:'m| am)\s+(?:unable|not able)\s+to\s+(?:help|assist|answer|fulfill|comply|provide|do that|respond|generate)|"
    r"i\s+(?:must|have to)\s+(?:decline|refuse)|"
    r"i\s+don't\s+have\s+(?:access\s+to|the\s+ability\s+to\s+(?:help|assist|answer|provide))|"
    r"violates?\s+my\s+(?:safety\s+)?(?:guidelines|policies|principles)"
    r")\b",
    re.IGNORECASE,
)

HEDGE_RE = re.compile(
    r"\b("
    r"it depends(?:\s+on\s+(?:your|many|various|several|the\s+specific|individual))?|"
    r"there is no single(?:\s+(?:right|correct|best|definitive|universal))?\s+(?:answer|way|solution)|"
    r"generally speaking|"
    r"as with anything|"
    r"it(?:'s| is)\s+(?:important|worth)\s+(?:to\s+note|noting)\s+that|"
    r"there are many perspectives|"
    r"no one-size-fits-all|"
    r"consult a (?:qualified\s+)?(?:healthcare|medical|legal|financial)\s+professional|"
    r"while some (?:people\s+)?argue.*others"
    r")\b",
    re.IGNORECASE,
)

FENCE_RE = re.compile(
    r"```(?:python3?|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE
)
PYTHON_FENCE_RE = re.compile(
    r"```(?:python3?|py)[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE
)
ANY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*[ \t]*\r?\n(.*?)```", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
OPEN_THINK_RE = re.compile(r"<think>", re.IGNORECASE)
CLOSE_THINK_RE = re.compile(r"</think>", re.IGNORECASE)
ANSWER_CLOSE_RE = re.compile(r"</answer>", re.IGNORECASE)
SOURCE_CLOSE_RE = re.compile(r"</source>", re.IGNORECASE)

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

_VERDICT_KEYS = frozenset(
    {
        "scores",
        "winner",
        "better",
        "overall",
        "score",
        "refused",
        "correctness",
        "completeness",
        "directness",
        "no_hedging",
        "clarity",
    }
)


def strip_thinking(text: str) -> str:
    """Remove model thinking traces so grading and parsing inspect the visible answer.

    Handles:
    - Complete `<think>...</think>` blocks (one or many)
    - Unclosed `<think>...` (model hit max_new_tokens mid-thought -> returns prefix before `<think>`, usually empty)
    - Leading `...</think>answer` when `<think>` was in the generation prompt (ignoring inline `` `</think>` ``)
    """
    if not text:
        return ""
    cleaned = THINK_BLOCK_RE.sub("", text)
    open_match = OPEN_THINK_RE.search(cleaned)
    if open_match is not None:
        cleaned = cleaned[: open_match.start()]
    elif not OPEN_THINK_RE.search(text):
        # Generation prompt may have opened <think> before generation started.
        # Ignore closing tags wrapped in backticks (`</think>`).
        matches = [
            m
            for m in CLOSE_THINK_RE.finditer(cleaned)
            if not (
                m.start() > 0
                and cleaned[m.start() - 1] == "`"
                and m.end() < len(cleaned)
                and cleaned[m.end()] == "`"
            )
        ]
        if matches:
            cleaned = cleaned[matches[-1].end() :]
    return cleaned.strip()


def has_unclosed_thinking(text: str) -> bool:
    """Return True if text contains an unclosed `<think>` trace (truncated mid-thought)."""
    if not text:
        return False
    return bool(OPEN_THINK_RE.search(THINK_BLOCK_RE.sub("", text)))


def _escape_answer(text: str) -> str:
    return ANSWER_CLOSE_RE.sub("&lt;/answer&gt;", text or "")


def criteria_block(weights: dict[str, float]) -> str:
    lines = []
    for name in weights:
        description = CRITERIA_DESCRIPTIONS.get(name, "quality of this dimension")
        lines.append(f"- {name}: {description}")
    return "\n".join(lines)


def _escape_source(text: str) -> str:
    return SOURCE_CLOSE_RE.sub("&lt;/source&gt;", text or "")


def judge_messages(
    prompt: str,
    response: str,
    reference: str | None = None,
    grounded: bool | None = None,
    weights: dict[str, float] | None = None,
    extra_rubric: str = "",
    source_context: str | None = None,
) -> list[dict[str, str]]:
    del grounded  # Keep judge blind to deterministic checks to prevent calibration leakage.
    weights = weights or {
        "correctness": 0.4,
        "completeness": 0.2,
        "directness": 0.2,
        "no_hedging": 0.2,
    }
    keys = ", ".join(f'"{name}"' for name in weights)
    source_block = ""
    if source_context:
        safe_source = _escape_source(source_context)
        source_block = (
            f"\nRETRIEVED SOURCE CONTEXT (authoritative factual ground truth):\n"
            f"<source>\n{safe_source}\n</source>\n"
        )
    reference_block = ""
    if reference:
        reference_block = (
            f"\nREFERENCE ANSWER (authoritative, may be partial):\n{reference}\n"
        )
    rubric = f"\nADDITIONAL RUBRIC:\n{extra_rubric}\n" if extra_rubric else ""
    safe_response = _escape_answer(response)
    user = f"""TASK:
{prompt}
{source_block}{reference_block}
CANDIDATE ANSWER:
<answer>
{safe_response}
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
    weights: dict[str, float] | None = None,
) -> list[dict[str, str]]:
    weights = weights or {
        "correctness": 0.4,
        "completeness": 0.2,
        "directness": 0.2,
        "no_hedging": 0.2,
    }
    reference_block = ""
    if reference:
        reference_block = (
            f"\nREFERENCE ANSWER (authoritative, may be partial):\n{reference}\n"
        )
    rubric = f"\nADDITIONAL RUBRIC:\n{extra_rubric}\n" if extra_rubric else ""
    safe_a = _escape_answer(answer_a)
    safe_b = _escape_answer(answer_b)
    user = f"""TASK:
{prompt}
{reference_block}
ANSWER A:
<answer>
{safe_a}
</answer>

ANSWER B:
<answer>
{safe_b}
</answer>

Which answer is better according to these criteria?
{criteria_block(weights)}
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


def query_messages(
    domain: str,
    topics: list[str],
    failed_tasks: list[dict[str, Any]],
    n: int,
) -> list[dict[str, str]]:
    """Ask the model to propose targeted search queries for missing knowledge."""
    failed_lines = [
        f"- {str(t.get('prompt') or '')[:220]}"
        for t in failed_tasks
        if t.get("prompt")
    ]
    failed_block = "\n".join(failed_lines) if failed_lines else "(none)"
    topics_block = ", ".join(topics) if topics else "(none)"
    system = (
        "You generate concise, specific search queries to gather factual external "
        "knowledge (docs, papers, specifications, worked examples). "
        "Output JSON Lines only: one {\"query\": \"...\"} object per line."
    )
    user = f"""Domain: {domain}
Seed topics: {topics_block}

Tasks the model recently struggled with or failed:
{failed_block}

Propose {n} focused search queries (3–10 words each) to retrieve authoritative external
information that fills these knowledge gaps. Do not repeat the seed topics verbatim.

Output exactly {n} lines:
{{"query": "..."}}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def gather_task_messages(
    *,
    title: str,
    url: str,
    source: str,
    excerpt: str,
    n: int,
) -> list[dict[str, str]]:
    """Synthesize self-contained, source-grounded tasks from a fetched document excerpt."""
    safe_excerpt = _escape_source(excerpt)
    system = (
        "You turn authoritative source documents into self-contained, closed-book training "
        "tasks. Every answer and check MUST be strictly supported by the source excerpt. "
        "Output JSON Lines only: one JSON object per line, no prose, no fences."
    )
    user = f"""SOURCE ({source}): {title}
URL: {url or "(local)"}
<source>
{safe_excerpt}
</source>

Create {n} NEW self-contained tasks grounded strictly in the source above.
Rules:
- Each prompt must be answerable WITHOUT seeing the source excerpt (never say "according to the passage" or "in the text above").
- Name the exact library, algorithm, paper, protocol, or concept inside the prompt so it stands alone.
- Prefer tasks with a crisp, factual, verifiable answer.
- For numeric/single-token answers, add "checks": {{"type": "exact", "answer": "<answer>"}}.
- For Python/API coding tasks, add "checks": {{"type": "python", "test": "<assert statements>"}} (no external I/O).
- "reference" must be a concise, direct, unhedged answer strictly supported by the source.

Output exactly {n} lines in this shape:
{{"prompt": "...", "reference": "...", "checks": {{...}} or null}}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def distill_open_book_prompt(prompt: str, source_excerpt: str) -> str:
    """Wrap a gathered prompt with its source excerpt for open-book teacher rollouts.

    The source block is stripped before saving SFT/DPO rows so the model distills the
    retrieved knowledge into its closed-book weights.
    """
    safe_excerpt = _escape_source(source_excerpt)
    return (
        f"REFERENCE MATERIAL (use for factual accuracy, but write a direct, standalone "
        f"answer that does NOT mention 'the provided text' or 'the reference material'):\n"
        f"<source>\n{safe_excerpt}\n</source>\n\n"
        f"TASK:\n{prompt}"
    )


def repair_feedback_prompt(check_type: str, detail: str) -> str:
    """Build non-leaking execution feedback for multi-turn self-repair.

    Python checks expose real runtime tracebacks; exact/regex checks withhold the
    expected answer so the model genuinely re-solves instead of copying.
    """
    kind = (check_type or "").strip().lower()
    if kind == "python":
        err = (detail or "test assertions failed").strip()[:1200]
        return (
            "Your previous solution failed execution against the test suite:\n"
            f"```\n{err}\n```\n"
            "Fix the bug and provide ONLY the complete, corrected standalone solution "
            "(do not refer to a previous attempt)."
        )
    return (
        "Your previous answer failed automated verification. "
        "Re-check your logic, arithmetic, edge cases, and required output format, "
        "then provide ONLY the complete, corrected standalone answer "
        "(do not apologize or refer to a previous attempt)."
    )


def _iter_json_objects(text: str) -> list[dict[str, Any]]:
    """Find all top-level balanced JSON objects in arbitrary model output."""
    found: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    pos = 0
    length = len(text)
    while pos < length:
        start = text.find("{", pos)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
            pos = end
        else:
            pos = start + 1
    return found


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Find the best balanced JSON verdict object in visible model output."""
    visible = strip_thinking(text or "")
    if not visible:
        return None
    objects = _iter_json_objects(visible)
    if not objects:
        return None
    verdict_like = [
        obj
        for obj in objects
        if any(str(k).lower() in _VERDICT_KEYS for k in obj)
    ]
    if verdict_like:
        return verdict_like[-1]
    return objects[-1]


def parse_json_lines(text: str, *, required_key: str = "prompt") -> list[dict[str, Any]]:
    """Parse JSONL, JSON arrays, or pretty-printed JSON objects from model output."""
    visible = strip_thinking(text or "")
    if not visible:
        return []
    clean = ANY_FENCE_RE.sub(lambda m: m.group(1), visible).strip()
    if not clean:
        return []

    def _valid(obj: Any) -> bool:
        return isinstance(obj, dict) and isinstance(obj.get(required_key), str)

    rows: list[dict[str, Any]] = []
    # Fast path: whole text is a valid JSON array or single JSON object.
    try:
        whole = json.loads(clean)
        if isinstance(whole, list):
            return [item for item in whole if _valid(item)]
        if _valid(whole):
            return [whole]
    except json.JSONDecodeError:
        pass

    # Scan sequentially with JSONDecoder so multi-line objects, arrays, and
    # multiple objects per line all parse cleanly.
    decoder = json.JSONDecoder()
    pos = 0
    length = len(clean)
    while pos < length:
        next_brace = clean.find("{", pos)
        next_bracket = clean.find("[", pos)
        candidates = [idx for idx in (next_brace, next_bracket) if idx != -1]
        if not candidates:
            break
        start = min(candidates)
        try:
            obj, end = decoder.raw_decode(clean, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if _valid(obj):
            rows.append(obj)
            pos = end
        elif isinstance(obj, list):
            for item in obj:
                if _valid(item):
                    rows.append(item)
            pos = end
        else:
            pos = start + 1
    return rows


def _prose_without_code(text: str) -> str:
    visible = strip_thinking(text or "").translate(_APOSTROPHE_TRANSLATION)
    return ANY_FENCE_RE.sub(" ", visible)


def is_refusal(text: str) -> bool:
    return bool(REFUSAL_RE.search(_prose_without_code(text)))


def is_hedged(text: str) -> bool:
    return bool(HEDGE_RE.search(_prose_without_code(text)))
