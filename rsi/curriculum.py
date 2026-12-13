from __future__ import annotations

import hashlib
import logging
import random
import re
from collections.abc import Iterable
from typing import Any

from .checks import grade_task
from .config import RSIConfig
from .data import dedupe_tasks
from .judge import Judge
from .prompts import parse_json_lines, task_proposal_messages

log = logging.getLogger(__name__)


def _clean_checks(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    kind = value.get("type")
    if (
        kind == "python"
        and isinstance(value.get("test"), str)
        and value["test"].strip()
    ):
        return {"type": "python", "test": value["test"].strip()}
    if kind == "exact" and value.get("answer") is not None:
        return {"type": "exact", "answer": str(value["answer"])}
    if (
        kind == "regex"
        and isinstance(value.get("pattern"), str)
        and value["pattern"].strip()
    ):
        pattern = value["pattern"].strip()
        try:
            re.compile(pattern)
        except re.error:
            return None
        return {"type": "regex", "pattern": pattern}
    return None


def _verify_proposal(task: dict[str, Any]) -> dict[str, Any]:
    """Ensure model-proposed checks and references are self-consistent."""
    checks = task.get("checks")
    reference = task.get("reference")
    if checks and reference:
        verdict = grade_task(task, reference)
        if verdict.passed is not True:
            task["checks"] = None
            task["reference"] = None
            task["meta"]["proposal_check_rejected"] = verdict.detail
    elif not checks and reference:
        # Do not pass unverified model-hallucinated references to the judge as authoritative.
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
    responses = engine.generate_messages(
        batch,
        max_new_tokens=cfg.generate.max_new_tokens,
        temperature=max(0.7, cfg.generate.temperature),
        top_p=cfg.generate.top_p,
    )
    items = []
    for index, response in enumerate(responses):
        task = tasks[index // samples]
        items.append(
            {
                "prompt": task["prompt"],
                "response": response,
                "reference": task.get("reference"),
                "grounded": None,
            }
        )
    results = judge.score_batch(items)
    scores: list[float | None] = []
    for task_idx in range(len(tasks)):
        chunk = results[task_idx * samples : (task_idx + 1) * samples]
        valid = [r.weighted for r in chunk if r.weighted is not None]
        scores.append(sum(valid) / len(valid) if valid else None)
    return scores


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
    examples = rng.sample(existing, min(8, len(existing))) if existing else []
    messages = task_proposal_messages(
        domain=cfg.propose.domain,
        n=cfg.propose.num_tasks,
        examples=examples,
    )
    raw = engine.generate_messages(
        [messages],
        max_new_tokens=cfg.propose.max_new_tokens,
        temperature=cfg.propose.temperature,
        top_p=cfg.propose.top_p,
    )[0]
    parsed = parse_json_lines(raw)
    candidates = [
        _verify_proposal(task)
        for task in (_from_model(item, iteration) for item in parsed)
        if task
    ]
    candidates = dedupe_tasks(
        candidates,
        threshold=cfg.propose.similarity_threshold,
        against=[*existing, *against_eval],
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
    return candidates[: cfg.propose.num_tasks]
