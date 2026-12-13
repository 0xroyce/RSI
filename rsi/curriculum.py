from __future__ import annotations

import ast
import hashlib
import logging
import random
import re
from collections.abc import Iterable
from typing import Any

from .checks import grade_task
from .config import RSIConfig
from .data import dedupe_tasks, exclude_eval_leakage
from .judge import Judge
from .prompts import parse_json_lines, task_proposal_messages
from .scoring import combine_scores

log = logging.getLogger(__name__)

_TRIVIAL_REGEXES = frozenset({".*", ".+", "^.*$", "^.+$", r"\s*", r".*?"})


def _valid_python_test(test: str) -> bool:
    try:
        tree = ast.parse(test, mode="exec")
    except SyntaxError:
        return False
    if not tree.body:
        return False
    # Reject no-op tests like `pass` or `...`; require at least one assertion.
    return any(isinstance(node, ast.Assert) for node in ast.walk(tree))


def _clean_checks(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    kind = value.get("type")
    if (
        kind == "python"
        and isinstance(value.get("test"), str)
        and value["test"].strip()
    ):
        test = value["test"].strip()
        if not _valid_python_test(test):
            return None
        return {"type": "python", "test": test}
    if kind == "exact" and value.get("answer") is not None:
        answer = str(value["answer"]).strip()
        if not answer:
            return None
        return {"type": "exact", "answer": answer}
    if (
        kind == "regex"
        and isinstance(value.get("pattern"), str)
        and value["pattern"].strip()
    ):
        pattern = value["pattern"].strip()
        if pattern in _TRIVIAL_REGEXES:
            return None
        try:
            re.compile(pattern)
        except re.error:
            return None
        return {"type": "regex", "pattern": pattern}
    return None


def _verify_proposal(task: dict[str, Any]) -> dict[str, Any]:
    """Validate proposed checks and strip unverified model references."""
    checks = task.get("checks")
    reference = task.get("reference")
    if checks and reference:
        verdict = grade_task(task, reference)
        if verdict.passed is not True:
            task["checks"] = None
            task["meta"]["proposal_check_rejected"] = verdict.detail
        else:
            task["meta"]["proposed_reference"] = reference
    elif reference:
        task["meta"]["proposed_reference"] = reference
    # Never feed model-proposed references to the judge as "authoritative"
    # references (a model can invent a wrong reference consistent with a wrong check).
    task["reference"] = None
    return task


def _from_model(raw: dict[str, Any], iteration: int) -> dict[str, Any] | None:
    prompt = raw.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    if len(prompt.split()) < 3:
        return None
    reference = raw.get("reference")
    if reference is not None and not isinstance(reference, str):
        reference = str(reference)
    digest = hashlib.sha1(prompt.strip().encode()).hexdigest()[:10]
    return {
        "id": f"gen-{iteration:02d}-{digest}",
        "prompt": prompt.strip(),
        "reference": reference.strip() if reference and reference.strip() else None,
        "checks": _clean_checks(raw.get("checks")),
        "bucket": "self",
        "source": "model-proposal",
        "meta": {"proposal_iteration": iteration},
    }


def _difficulty_scores(
    engine: Any,
    judge: Judge,
    tasks: list[dict[str, Any]],
    cfg: RSIConfig,
) -> list[float | None]:
    samples = max(1, int(cfg.propose.difficulty_samples))
    batch = []
    for task in tasks:
        for _ in range(samples):
            batch.append([{"role": "user", "content": task["prompt"]}])
    temp = cfg.generate.temperature if cfg.generate.temperature > 0 else 0.7
    responses = engine.generate_messages(
        batch,
        max_new_tokens=cfg.generate.max_new_tokens,
        temperature=temp,
        top_p=cfg.generate.top_p,
    )
    items = []
    checks = []
    for index, response in enumerate(responses):
        task = tasks[index // samples]
        check = grade_task(task, response)
        checks.append(check)
        items.append(
            {
                "prompt": task["prompt"],
                "response": response,
                "reference": None,
            }
        )
    results = judge.score_batch(items)
    scores: list[float | None] = []
    bonus = float(getattr(cfg.select, "grounded_bonus", 2.0))
    for task_idx, task in enumerate(tasks):
        start = task_idx * samples
        end = start + samples
        chunk_results = results[start:end]
        chunk_checks = checks[start:end]
        valid: list[float] = []
        grounded_outcomes: list[bool] = []
        for res, chk in zip(chunk_results, chunk_checks):
            if chk.passed is not None:
                grounded_outcomes.append(bool(chk.passed))
            if res.weighted is not None:
                combined = combine_scores(res.weighted, chk.passed, grounded_bonus=bonus)
                if combined is not None:
                    valid.append(combined)
            elif chk.passed is not None:
                valid.append(10.0 if chk.passed else 0.0)
        if grounded_outcomes:
            task.setdefault("meta", {})["difficulty_pass_rate"] = round(
                sum(grounded_outcomes) / len(grounded_outcomes), 3
            )
        scores.append(sum(valid) / len(valid) if valid else None)
    return scores


def _sample_proposal_examples(
    existing: list[dict[str, Any]], rng: random.Random, k: int = 8
) -> list[dict[str, Any]]:
    """Prefer grounded/seed examples so few-shot proposals stay structured and checkable."""
    if not existing:
        return []
    checked = [t for t in existing if t.get("checks")]
    unchecked = [t for t in existing if not t.get("checks")]
    picked: list[dict[str, Any]] = []
    if checked:
        n_checked = min(len(checked), max(1, (k * 3) // 4))
        picked.extend(rng.sample(checked, n_checked))
    rem = k - len(picked)
    if rem > 0 and unchecked:
        picked.extend(rng.sample(unchecked, min(rem, len(unchecked))))
    rem = k - len(picked)
    if rem > 0:
        leftover = [t for t in checked if t not in picked]
        if leftover:
            picked.extend(rng.sample(leftover, min(rem, len(leftover))))
    return picked


def propose_tasks(
    engine: Any,
    judge: Judge,
    cfg: RSIConfig,
    existing: list[dict[str, Any]],
    iteration: int,
    rng: random.Random,
    *,
    against_eval: Iterable[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    target = max(1, int(cfg.propose.num_tasks))
    chunk_size = 12
    parsed: list[dict[str, Any]] = []
    remaining = target
    while remaining > 0:
        ask = min(chunk_size, remaining)
        examples = _sample_proposal_examples(existing, rng, k=8)
        messages = task_proposal_messages(
            domain=cfg.propose.domain,
            n=ask,
            examples=examples,
        )
        raw = engine.generate_messages(
            [messages],
            max_new_tokens=cfg.propose.max_new_tokens,
            temperature=cfg.propose.temperature,
            top_p=cfg.propose.top_p,
        )[0]
        batch_parsed = parse_json_lines(raw)
        parsed.extend(batch_parsed)
        remaining -= ask
        if not batch_parsed:
            break

    candidates = [
        _verify_proposal(task)
        for task in (_from_model(item, iteration) for item in parsed)
        if task
    ]
    # Apply stricter leakage threshold against eval/probes, and similarity_threshold against pool.
    eval_list = list(against_eval)
    if eval_list:
        leak_thresh = float(getattr(cfg.data, "leakage_threshold", 0.70))
        candidates = exclude_eval_leakage(candidates, eval_list, threshold=leak_thresh)
    candidates = dedupe_tasks(
        candidates,
        threshold=cfg.propose.similarity_threshold,
        against=existing,
    )
    log.info("proposed %d parsed, %d unique new tasks", len(parsed), len(candidates))
    if not candidates:
        return []

    if cfg.propose.difficulty_filter and judge is not None:
        scores = _difficulty_scores(engine, judge, candidates, cfg)
        filtered: list[dict[str, Any]] = []
        for task, score in zip(candidates, scores):
            if score is None:
                continue
            if cfg.propose.min_mean_score <= score <= cfg.propose.max_mean_score:
                task["meta"]["difficulty_score"] = round(score, 3)
                filtered.append(task)
        if not filtered:
            log.warning(
                "difficulty filter removed every proposed task; falling back to existing pool"
            )
            return []
        candidates = filtered
    return candidates[:target]
