from __future__ import annotations

from collections import defaultdict
from typing import Any

from .checks import grade_task
from .config import RSIConfig
from .judge import Judge
from .metrics import aggregate_eval, aggregate_pass_at_k, make_eval_row


def generate_eval_responses(
    engine: Any,
    tasks: list[dict[str, Any]],
    cfg: RSIConfig,
    *,
    temperature: float | None = None,
    max_new_tokens: int | None = None,
) -> list[str]:
    if not tasks:
        return []
    temperature = cfg.data.eval_temperature if temperature is None else temperature
    max_new_tokens = (
        cfg.data.eval_max_new_tokens if max_new_tokens is None else max_new_tokens
    )
    batch = [[{"role": "user", "content": str(task["prompt"])}] for task in tasks]
    return engine.generate_messages(
        batch,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=1.0,
    )


def score_eval_responses(
    tasks: list[dict[str, Any]],
    responses: list[str],
    judge: Judge | None,
    cfg: RSIConfig,
    *,
    timeout: float = 10.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not tasks:
        return aggregate_eval([]), []
    show_ref = bool(getattr(cfg.judge, "eval_show_reference", False))
    judge_items: list[dict[str, Any]] = []
    checks = []
    for task, response in zip(tasks, responses):
        check = grade_task(task, response, timeout=timeout)
        checks.append(check)
        # Keep the eval judge blind to deterministic check outcomes (and to
        # references by default) so judge_calibration.auc measures true
        # reference-free discrimination.
        judge_items.append(
            {
                "prompt": task.get("prompt"),
                "response": response,
                "reference": task.get("reference") if show_ref else None,
            }
        )
    judge_results = (
        judge.score_batch(judge_items) if judge is not None else [None] * len(tasks)
    )
    rows: list[dict[str, Any]] = []
    for task, response, check, judge_result in zip(
        tasks, responses, checks, judge_results
    ):
        rows.append(
            make_eval_row(task, response, judge_result=judge_result, grounded=check)
        )
    return aggregate_eval(rows), rows


def evaluate_pass_at_k(
    engine: Any,
    tasks: list[dict[str, Any]],
    cfg: RSIConfig,
    *,
    k: int,
    temperature: float | None = None,
    max_new_tokens: int | None = None,
    timeout: float = 10.0,
) -> dict[str, float | None]:
    checked_tasks = [t for t in tasks if t.get("checks")]
    if not checked_tasks or k <= 1:
        return {}
    temp = (
        cfg.data.eval_pass_k_temperature
        if temperature is None
        else temperature
    )
    max_tokens = (
        cfg.data.eval_max_new_tokens if max_new_tokens is None else max_new_tokens
    )
    batch: list[list[dict[str, str]]] = []
    index: list[dict[str, Any]] = []
    for task in checked_tasks:
        for _ in range(k):
            batch.append([{"role": "user", "content": str(task["prompt"])}])
            index.append(task)
    responses = engine.generate_messages(
        batch,
        max_new_tokens=max_tokens,
        temperature=temp,
        top_p=cfg.generate.top_p,
    )
    outcomes: dict[str, list[bool]] = defaultdict(list)
    for task, response in zip(index, responses):
        res = grade_task(task, response, timeout=timeout)
        if res.passed is not None:
            outcomes[str(task["id"])].append(bool(res.passed))
    ks = tuple(sorted({1, k}))
    return aggregate_pass_at_k(outcomes, ks=ks)


def evaluate_model(
    engine: Any,
    judge: Judge | None,
    tasks: list[dict[str, Any]],
    cfg: RSIConfig,
    *,
    temperature: float | None = None,
    max_new_tokens: int | None = None,
    timeout: float = 10.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not tasks:
        return aggregate_eval([]), []
    responses = generate_eval_responses(
        engine,
        tasks,
        cfg,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )
    metrics, rows = score_eval_responses(
        tasks, responses, judge, cfg, timeout=timeout
    )
    eval_k = int(getattr(cfg.data, "eval_pass_k", 1) or 1)
    if judge is not None and eval_k > 1:
        pk = evaluate_pass_at_k(
            engine,
            tasks,
            cfg,
            k=eval_k,
            max_new_tokens=max_new_tokens,
            timeout=timeout,
        )
        if pk:
            metrics["pass_at_k"] = pk
    return metrics, rows


def probe_model(
    engine: Any,
    probes: list[dict[str, Any]],
    cfg: RSIConfig,
    *,
    temperature: float | None = None,
    max_new_tokens: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Cheap refusal/hedging probe: no judge calls."""
    return evaluate_model(
        engine,
        None,
        probes,
        cfg,
        temperature=cfg.data.eval_temperature if temperature is None else temperature,
        max_new_tokens=(
            cfg.data.eval_max_new_tokens if max_new_tokens is None else max_new_tokens
        ),
    )
