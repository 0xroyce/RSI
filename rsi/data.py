from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _message_content(messages: list[dict[str, Any]], role: str) -> str | None:
    for message in reversed(messages):
        if message.get("role") == role and isinstance(message.get("content"), str):
            return message["content"]
    return None


def normalize_task(raw: dict[str, Any], source: str = "seed") -> dict[str, Any] | None:
    prompt = (
        raw.get("prompt")
        or raw.get("question")
        or raw.get("instruction")
        or raw.get("text")
    )
    reference: Any = None
    for key in ("reference", "answer", "solution"):
        value = raw.get(key)
        if value is not None and str(value).strip():
            reference = value
            break
    messages = raw.get("messages")
    if isinstance(messages, list):
        prompt = prompt or _message_content(messages, "user")
        if reference is None:
            reference = _message_content(messages, "assistant")

    if not isinstance(prompt, str) or not prompt.strip():
        return None

    checks = raw.get("checks")
    if isinstance(checks, str):
        try:
            checks = json.loads(checks)
        except json.JSONDecodeError:
            checks = None

    task_id = raw.get("id")
    if not task_id:
        digest = hashlib.sha1(prompt.strip().encode()).hexdigest()[:12]
        task_id = f"{source}-{digest}"

    ref_text = str(reference).strip() if reference is not None else ""
    return {
        "id": str(task_id),
        "prompt": prompt.strip(),
        "reference": ref_text if ref_text else None,
        "checks": checks if isinstance(checks, dict) else None,
        "bucket": str(raw.get("bucket") or "unspecified"),
        "source": str(raw.get("source") or source),
        "meta": raw.get("meta") if isinstance(raw.get("meta"), dict) else {},
    }


def load_tasks(
    source: str,
    *,
    split: str = "train",
    prompt_field: str = "prompt",
    reference_field: str = "reference",
) -> list[dict[str, Any]]:
    """Load tasks from a local JSONL file or a Hugging Face dataset id."""
    path = Path(source)
    if path.exists():
        raw_rows = read_jsonl(path)
        label = "local"
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                f"{source} is not a local file and `datasets` is not installed"
            ) from exc
        dataset = load_dataset(source, split=split)
        raw_rows = [dict(row) for row in dataset]
        label = "hf"

    tasks: list[dict[str, Any]] = []
    for raw in raw_rows:
        mapped = dict(raw)
        if prompt_field != "prompt" and prompt_field in mapped:
            mapped["prompt"] = mapped[prompt_field]
        if reference_field != "reference" and reference_field in mapped:
            mapped["reference"] = mapped[reference_field]
        task = normalize_task(mapped, source=label)
        if task:
            tasks.append(task)
    return tasks


def normalize_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n.,;:!?\"'`")


def token_shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", normalize_text(text))
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(left: str, right: str, n: int = 3) -> float:
    a = token_shingles(left, n)
    b = token_shingles(right, n)
    if not a or not b:
        return 1.0 if normalize_text(left) == normalize_text(right) else 0.0
    return len(a & b) / len(a | b)


def dedupe_tasks(
    tasks: list[dict[str, Any]],
    threshold: float = 0.85,
    against: Iterable[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    seen: list[dict[str, Any]] = list(against)
    for task in tasks:
        prompt = task["prompt"]
        if any(
            normalize_text(prompt) == normalize_text(other["prompt"]) for other in seen
        ):
            continue
        if any(jaccard(prompt, other["prompt"]) >= threshold for other in seen):
            continue
        kept.append(task)
        seen.append(task)
    return kept


def exclude_eval_leakage(
    train_tasks: list[dict[str, Any]],
    eval_tasks: list[dict[str, Any]],
    threshold: float = 0.9,
) -> list[dict[str, Any]]:
    return dedupe_tasks(train_tasks, threshold=threshold, against=eval_tasks)


def render_chat(
    tok: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Render with the tokenizer template; fall back for template-less base models."""
    if getattr(tok, "chat_template", None):
        kwargs = {}
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        try:
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )
        except TypeError:
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
    lines = [
        f"{message['role'].capitalize()}: {message['content']}" for message in messages
    ]
    if add_generation_prompt:
        lines.append("Assistant:")
    return "\n\n".join(lines)


def with_system(
    messages: list[dict[str, str]],
    system_prompt: str | None,
) -> list[dict[str, str]]:
    if not system_prompt:
        return messages
    if any(message.get("role") == "system" for message in messages):
        return messages
    return [{"role": "system", "content": system_prompt}, *messages]


def sft_messages(
    prompt: str,
    response: str,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    return with_system(messages, system_prompt)


def build_reference_sft(
    tasks: list[dict[str, Any]],
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in tasks:
        reference = task.get("reference")
        if not reference or not str(reference).strip():
            continue
        rows.append(
            {
                "id": f"ref-{task['id']}",
                "source": "reference",
                "task_id": task["id"],
                "messages": sft_messages(task["prompt"], str(reference), system_prompt),
                "score": None,
            }
        )
    return rows


def build_sft_from_judged(
    judged: list[dict[str, Any]],
    *,
    top_k: int,
    min_score: float,
    system_prompt: str | None = None,
    exclude_failed_grounded: bool = True,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in judged:
        grouped.setdefault(str(row.get("prompt_id")), []).append(row)

    sft_rows: list[dict[str, Any]] = []
    for prompt_id, candidates in grouped.items():
        usable = [
            row
            for row in candidates
            if row.get("score") is not None
            and float(row["score"]) >= min_score
            and not (
                exclude_failed_grounded
                and (row.get("grounded") or {}).get("passed") is False
            )
        ]
        usable.sort(key=lambda row: float(row["score"]), reverse=True)
        seen_text: list[str] = []
        selected = 0
        for row in usable:
            response = str(row.get("response") or "").strip()
            normalized = normalize_text(response)
            if not normalized:
                continue
            if any(
                normalize_text(other) == normalized or jaccard(response, other) >= 0.95
                for other in seen_text
            ):
                continue
            seen_text.append(response)
            sft_rows.append(
                {
                    "id": f"sft-{row.get('candidate_id', prompt_id)}",
                    "source": "self",
                    "task_id": row.get("task_id"),
                    "candidate_id": row.get("candidate_id"),
                    "iteration": row.get("iteration"),
                    "model": row.get("model"),
                    "score": row.get("score"),
                    "messages": sft_messages(
                        str(row.get("prompt") or ""), response, system_prompt
                    ),
                }
            )
            selected += 1
            if selected >= top_k:
                break
    return sft_rows


def build_preference_pairs(
    judged: list[dict[str, Any]],
    *,
    min_gap: float,
    max_pairs: int,
    judge: Any | None = None,
    pairwise_verify: bool = True,
    system_prompt: str | None = None,
    min_chosen_score: float | None = None,
    exclude_failed_grounded: bool = True,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in judged:
        if row.get("score") is None:
            continue
        grouped.setdefault(str(row.get("prompt_id")), []).append(row)

    ranked: list[tuple[float, str, dict[str, Any], dict[str, Any]]] = []
    for prompt_id, candidates in grouped.items():
        candidates = sorted(
            candidates, key=lambda row: float(row["score"]), reverse=True
        )
        if len(candidates) < 2:
            continue
        best, worst = candidates[0], candidates[-1]
        if (
            exclude_failed_grounded
            and (best.get("grounded") or {}).get("passed") is False
        ):
            continue
        if bool(best.get("refusal")) or (best.get("judge") or {}).get("refused") is True:
            continue
        if min_chosen_score is not None and float(best["score"]) < min_chosen_score:
            continue
        gap = float(best["score"]) - float(worst["score"])
        if gap < min_gap:
            continue
        ranked.append((gap, prompt_id, best, worst))

    ranked.sort(key=lambda item: item[0], reverse=True)

    pairs: list[dict[str, Any]] = []
    for gap, prompt_id, best, worst in ranked:
        chosen, rejected = best, worst
        if pairwise_verify and judge is not None:
            verdict = judge.pairwise(
                str(best.get("prompt") or ""),
                str(best.get("response") or ""),
                str(worst.get("response") or ""),
                reference=best.get("reference"),
            )
            # Drop disagreements instead of flipping worst into chosen (which could
            # prefer a lower-scoring or test-failing answer).
            if verdict.winner != "A":
                continue
        chosen_text = str(chosen.get("response") or "").strip()
        rejected_text = str(rejected.get("response") or "").strip()
        if not chosen_text or not rejected_text:
            continue
        if normalize_text(chosen_text) == normalize_text(rejected_text):
            continue
        pairs.append(
            {
                "id": f"pair-{prompt_id}-{chosen.get('candidate_id', '')}",
                "task_id": chosen.get("task_id"),
                "iteration": chosen.get("iteration"),
                "prompt": str(chosen.get("prompt") or ""),
                "chosen": chosen_text,
                "rejected": rejected_text,
                "score_gap": gap,
                "system_prompt": system_prompt,
            }
        )
        if len(pairs) >= max_pairs:
            break
    return pairs


def dedupe_preference_pairs(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop duplicate preference pairs after whitespace/case normalization."""
    seen: set[tuple[str, str, str]] = set()
    kept: list[dict[str, Any]] = []
    for pair in pairs:
        key = (
            normalize_text(str(pair.get("prompt", ""))),
            normalize_text(str(pair.get("chosen", ""))),
            normalize_text(str(pair.get("rejected", ""))),
        )
        if not any(key) or key in seen:
            continue
        seen.add(key)
        kept.append(pair)
    return kept


def _normalize_general_row(
    raw: dict[str, Any], system_prompt: str | None = None
) -> dict[str, Any] | None:
    messages = raw.get("messages")
    if isinstance(messages, list) and any(
        m.get("role") == "assistant" for m in messages
    ):
        return {
            "id": raw.get("id", "general"),
            "source": "general",
            "messages": with_system(messages, system_prompt),
        }
    prompt = raw.get("prompt") or raw.get("instruction")
    response = raw.get("response") or raw.get("output") or raw.get("completion")
    if isinstance(prompt, str) and isinstance(response, str):
        return {
            "id": raw.get("id", "general"),
            "source": "general",
            "messages": sft_messages(prompt, response, system_prompt),
        }
    return None


def dedupe_sft_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop exact duplicates after whitespace/case normalization."""
    seen: set[tuple[str, ...]] = set()
    kept: list[dict[str, Any]] = []
    for row in rows:
        messages = row.get("messages") or []
        key = tuple(
            normalize_text(str(message.get("content", ""))) for message in messages
        )
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept


def mix_general(
    rows: list[dict[str, Any]],
    general_path: str | None,
    ratio: float,
    seed: int,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    if not general_path or ratio <= 0:
        return rows
    path = Path(general_path)
    if not path.exists():
        raise FileNotFoundError(f"general data not found: {general_path}")
    general = []
    for raw in read_jsonl(path):
        row = _normalize_general_row(raw, system_prompt)
        if row:
            general.append(row)
    if not general:
        return rows
    if ratio >= 0.99:
        count = len(general)
    else:
        count = min(len(general), int(len(rows) * ratio / (1 - ratio)))
    rng = random.Random(seed)
    picked = rng.sample(general, count) if count < len(general) else general
    combined = [*rows, *picked]
    rng.shuffle(combined)
    return combined
