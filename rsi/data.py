from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"\w+|[+\-*/^=<>%]+")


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
    # Preserve math operators (+ - * / ^ = < > %) so distinct problems like
    # "19 * 21" and "19 + 21" never collide as identical shingles.
    words = _TOKEN_RE.findall(normalize_text(text))
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _jaccard_sets(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def jaccard(left: str, right: str, n: int = 3) -> float:
    a = token_shingles(left, n)
    b = token_shingles(right, n)
    if not a or not b:
        return 1.0 if normalize_text(left) == normalize_text(right) else 0.0
    return len(a & b) / len(a | b)


def _prompt_signature(
    text: str,
) -> tuple[str, set[tuple[str, ...]], set[tuple[str, ...]]]:
    norm = normalize_text(text)
    return norm, token_shingles(text, 2), token_shingles(text, 3)


def prompt_similarity(left: str, right: str) -> float:
    """Composite similarity catching short paraphrases while keeping operators distinct."""
    ln, l2, l3 = _prompt_signature(left)
    rn, r2, r3 = _prompt_signature(right)
    if ln == rn:
        return 1.0
    return max(_jaccard_sets(l2, r2), _jaccard_sets(l3, r3))


def dedupe_tasks(
    tasks: list[dict[str, Any]],
    threshold: float = 0.85,
    against: Iterable[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    seen_sigs = [_prompt_signature(str(other.get("prompt", ""))) for other in against]
    seen_norms = {sig[0] for sig in seen_sigs}
    for task in tasks:
        prompt = str(task.get("prompt", ""))
        norm, s2, s3 = _prompt_signature(prompt)
        if norm in seen_norms:
            continue
        if any(
            max(_jaccard_sets(s2, o2), _jaccard_sets(s3, o3)) >= threshold
            for _, o2, o3 in seen_sigs
        ):
            continue
        kept.append(task)
        seen_norms.add(norm)
        seen_sigs.append((norm, s2, s3))
    return kept


def exclude_eval_leakage(
    train_tasks: list[dict[str, Any]],
    eval_tasks: list[dict[str, Any]],
    threshold: float = 0.70,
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
    """Render with the tokenizer template; fall back gracefully on unsupported kwargs."""
    if getattr(tok, "chat_template", None):
        kwargs: dict[str, Any] = {}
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
            # Retry individual kwargs before dropping all of them.
            accepted: dict[str, Any] = {}
            for key, val in kwargs.items():
                try:
                    tok.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=add_generation_prompt,
                        **{key: val},
                    )
                    accepted[key] = val
                except TypeError:
                    continue
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **accepted,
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
        if reference is None or not str(reference).strip():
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


def _has_unclosed_think(text: str) -> bool:
    lowered = (text or "").lower()
    return "<think>" in lowered and "</think>" not in lowered


def _is_row_refused(row: dict[str, Any]) -> bool:
    return bool(row.get("refusal")) or (row.get("judge") or {}).get("refused") is True


def _candidate_sort_key(row: dict[str, Any]) -> tuple[float, float, int]:
    score = float(row.get("score") or 0.0)
    judge = row.get("judge") or {}
    raw_judge = (
        float(judge["weighted"]) if judge.get("weighted") is not None else -1.0
    )
    parse_ok = 1 if judge.get("parse_ok") else 0
    return (score, raw_judge, parse_ok)


def build_sft_from_judged(
    judged: list[dict[str, Any]],
    *,
    top_k: int,
    min_score: float,
    system_prompt: str | None = None,
    exclude_failed_grounded: bool = True,
    exclude_refusals: bool = True,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in judged:
        key = row.get("prompt_id") or row.get("task_id") or row.get("prompt")
        grouped.setdefault(str(key), []).append(row)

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
            and not (exclude_refusals and _is_row_refused(row))
            and not _has_unclosed_think(str(row.get("response") or ""))
        ]
        usable.sort(key=_candidate_sort_key, reverse=True)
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
                    "task_id": row.get("task_id") or prompt_id,
                    "candidate_id": row.get("candidate_id"),
                    "iteration": row.get("iteration"),
                    "model": row.get("model"),
                    "score": row.get("score"),
                    "judge_score": (row.get("judge") or {}).get("weighted"),
                    "messages": sft_messages(
                        str(row.get("prompt") or ""), response, system_prompt
                    ),
                }
            )
            selected += 1
            if selected >= top_k:
                break
    return sft_rows


def _user_prompt_of_sft(row: dict[str, Any]) -> str:
    messages = row.get("messages") or []
    return normalize_text(_message_content(messages, "user") or "")


def _assistant_text_of_sft(row: dict[str, Any]) -> str:
    messages = row.get("messages") or []
    return _message_content(messages, "assistant") or ""


def update_sft_buffer(
    existing: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    """Per-prompt top-k replacement buffer: better/newer solutions evict stale ones."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in [*existing, *new_rows]:
        key = _user_prompt_of_sft(row) or str(row.get("task_id") or row.get("id"))
        grouped.setdefault(key, []).append(row)

    kept: list[dict[str, Any]] = []
    for rows in grouped.values():
        rows.sort(
            key=lambda r: (
                float(r.get("score") or 0.0),
                float(r.get("judge_score") or -1.0),
                int(r.get("iteration") or 0),
            ),
            reverse=True,
        )
        seen_responses: list[str] = []
        count = 0
        for row in rows:
            ans = _assistant_text_of_sft(row)
            norm_ans = normalize_text(ans)
            if not norm_ans:
                continue
            if any(
                normalize_text(other) == norm_ans or jaccard(ans, other) >= 0.95
                for other in seen_responses
            ):
                continue
            seen_responses.append(ans)
            kept.append(row)
            count += 1
            if count >= max(1, top_k):
                break
    return kept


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
        key = row.get("prompt_id") or row.get("task_id") or row.get("prompt")
        grouped.setdefault(str(key), []).append(row)

    ranked: list[tuple[float, str, dict[str, Any], dict[str, Any]]] = []
    for prompt_id, candidates in grouped.items():
        if len(candidates) < 2:
            continue
        candidates = sorted(candidates, key=_candidate_sort_key, reverse=True)
        eligible_chosen = [
            row
            for row in candidates
            if not (
                exclude_failed_grounded
                and (row.get("grounded") or {}).get("passed") is False
            )
            and not _is_row_refused(row)
            and not _has_unclosed_think(str(row.get("response") or ""))
            and (min_chosen_score is None or float(row["score"]) >= min_chosen_score)
        ]
        if not eligible_chosen:
            continue
        best = eligible_chosen[0]
        worst = next(
            (row for row in reversed(candidates) if row is not best),
            None,
        )
        if worst is None:
            continue
        gap = float(best["score"]) - float(worst["score"])
        if gap < min_gap:
            continue
        chosen_text = str(best.get("response") or "").strip()
        rejected_text = str(worst.get("response") or "").strip()
        if not chosen_text or not rejected_text:
            continue
        if normalize_text(chosen_text) == normalize_text(rejected_text):
            continue
        ranked.append((gap, prompt_id, best, worst))

    ranked.sort(key=lambda item: item[0], reverse=True)

    # Batch pairwise verification only where deterministic checks don't already
    # strictly separate best (PASS) > worst (FAIL).
    verify_indices: list[int] = []
    verify_items: list[dict[str, Any]] = []
    if pairwise_verify and judge is not None:
        for idx, (_gap, _pid, best, worst) in enumerate(ranked):
            best_grounded = (best.get("grounded") or {}).get("passed")
            worst_grounded = (worst.get("grounded") or {}).get("passed")
            if best_grounded is True and worst_grounded is False:
                continue  # Ground-truth verifier is authoritative; do not let judge veto.
            verify_indices.append(idx)
            verify_items.append(
                {
                    "prompt": str(best.get("prompt") or ""),
                    "answer_a": str(best.get("response") or ""),
                    "answer_b": str(worst.get("response") or ""),
                    "reference": best.get("reference"),
                }
            )

    verdicts_by_idx: dict[int, Any] = {}
    if verify_items and judge is not None:
        if hasattr(judge, "pairwise_batch"):
            verdicts = judge.pairwise_batch(verify_items)
        else:
            verdicts = [
                judge.pairwise(
                    item["prompt"],
                    item["answer_a"],
                    item["answer_b"],
                    reference=item["reference"],
                )
                for item in verify_items
            ]
        verdicts_by_idx = dict(zip(verify_indices, verdicts))

    pairs: list[dict[str, Any]] = []
    for idx, (gap, prompt_id, best, worst) in enumerate(ranked):
        if idx in verdicts_by_idx and verdicts_by_idx[idx].winner != "A":
            continue
        chosen_text = str(best.get("response") or "").strip()
        rejected_text = str(worst.get("response") or "").strip()
        pairs.append(
            {
                "id": f"pair-{prompt_id}-{best.get('candidate_id', '')}",
                "task_id": best.get("task_id") or prompt_id,
                "iteration": best.get("iteration"),
                "prompt": str(best.get("prompt") or ""),
                "chosen": chosen_text,
                "rejected": rejected_text,
                "score_gap": round(gap, 4),
                "system_prompt": system_prompt,
            }
        )
        if len(pairs) >= max_pairs:
            break
    return pairs


def dedupe_preference_pairs(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop duplicate AND contradictory (A>B vs B>A) preference pairs."""
    # Process highest-iteration / largest-gap pairs first so newer/stronger signal wins.
    ordered = sorted(
        pairs,
        key=lambda p: (
            int(p.get("iteration") or 0),
            float(p.get("score_gap") or p.get("gap") or 0.0),
            1 if p.get("source") == "repair-surgical" else 0,
        ),
        reverse=True,
    )
    seen_unordered: set[tuple[str, str, str]] = set()
    kept: list[dict[str, Any]] = []
    for pair in ordered:
        p_norm = normalize_text(str(pair.get("prompt", "")))
        c_norm = normalize_text(str(pair.get("chosen", "")))
        r_norm = normalize_text(str(pair.get("rejected", "")))
        if not p_norm or not c_norm or not r_norm or c_norm == r_norm:
            continue
        pair_key = (p_norm, min(c_norm, r_norm), max(c_norm, r_norm))
        if pair_key in seen_unordered:
            continue
        seen_unordered.add(pair_key)
        kept.append(pair)
    return kept


def _normalize_general_row(
    raw: dict[str, Any], system_prompt: str | None = None, idx: int = 0
) -> dict[str, Any] | None:
    row_id = str(raw.get("id") or f"general-{idx:05d}")
    messages = raw.get("messages")
    if isinstance(messages, list) and any(
        m.get("role") == "assistant" for m in messages
    ):
        return {
            "id": row_id,
            "source": "general",
            "messages": with_system(messages, system_prompt),
        }
    prompt = raw.get("prompt") or raw.get("instruction") or raw.get("question")
    response = (
        raw.get("response")
        or raw.get("output")
        or raw.get("completion")
        or raw.get("reference")
    )
    if isinstance(prompt, str) and response is not None and str(response).strip():
        return {
            "id": row_id,
            "source": "general",
            "messages": sft_messages(prompt.strip(), str(response).strip(), system_prompt),
        }
    return None


def normalize_sft_rows(
    raw_rows: list[dict[str, Any]],
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Normalize arbitrary JSONL rows (messages, prompt/response, or seed prompt/reference) to SFT rows."""
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_rows):
        messages = raw.get("messages")
        if isinstance(messages, list) and any(
            m.get("role") == "assistant" for m in messages
        ):
            row = dict(raw)
            row["messages"] = with_system(messages, system_prompt)
            out.append(row)
            continue
        prompt = raw.get("prompt") or raw.get("instruction") or raw.get("question")
        response = (
            raw.get("response")
            or raw.get("reference")
            or raw.get("output")
            or raw.get("completion")
        )
        if isinstance(prompt, str) and prompt.strip() and response is not None and str(response).strip():
            out.append(
                {
                    "id": str(raw.get("id") or f"sft-{idx:05d}"),
                    "source": str(raw.get("source") or "manual"),
                    "messages": sft_messages(
                        prompt.strip(), str(response).strip(), system_prompt
                    ),
                }
            )
    return out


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
    *,
    max_total: int | None = None,
    against_eval: Iterable[dict[str, Any]] = (),
    leakage_threshold: float = 0.70,
) -> list[dict[str, Any]]:
    if not general_path or ratio <= 0:
        return rows
    path = Path(general_path)
    if not path.exists():
        raise FileNotFoundError(f"general data not found: {general_path}")
    eval_list = list(against_eval)
    general = []
    for idx, raw in enumerate(read_jsonl(path)):
        row = _normalize_general_row(raw, system_prompt, idx=idx)
        if not row:
            continue
        if eval_list:
            user_prompt = _message_content(row["messages"], "user") or ""
            if user_prompt and any(
                prompt_similarity(user_prompt, str(e.get("prompt", "")))
                >= leakage_threshold
                for e in eval_list
            ):
                continue
        general.append(row)
    general = dedupe_sft_rows(general)
    if not general:
        return rows

    rng = random.Random(seed)
    base_rows = list(rows)
    if max_total is not None and max_total > 0:
        target_general = min(len(general), max(1, round(max_total * ratio))) if base_rows else min(len(general), max_total)
        target_base = max(0, max_total - target_general)
        if len(base_rows) > target_base:
            base_rows = rng.sample(base_rows, target_base)
        count = min(
            len(general),
            max(1, round(len(base_rows) * ratio / (1 - ratio)))
            if ratio < 0.99 and base_rows
            else target_general,
            max_total - len(base_rows),
        )
    else:
        if ratio >= 0.99:
            count = len(general)
        elif not base_rows:
            count = 0
        else:
            count = min(len(general), max(1, int(len(base_rows) * ratio / (1 - ratio))))

    picked = rng.sample(general, count) if count < len(general) else list(general)
    combined = dedupe_sft_rows([*base_rows, *picked])
    rng.shuffle(combined)
    return combined
