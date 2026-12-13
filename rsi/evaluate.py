from __future__ import annotations

from typing import Any

from .checks import grade_task
from .config import RSIConfig
from .judge import Judge
from .metrics import aggregate_eval, make_eval_row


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

    temperature = cfg.data.eval_temperature if temperature is None else temperature
    max_new_tokens = (
        cfg.data.eval_max_new_tokens if max_new_tokens is None else max_new_tokens
    )
    batch = [[{"role": "user", "content": str(task["prompt"])}] for task in tasks]
    responses = engine.generate_messages(
        batch,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=1.0,
    )

    judge_items: list[dict[str, Any]] = []
    checks = []
    for task, response in zip(tasks, responses):
        check = grade_task(task, response, timeout=timeout)
        checks.append(check)
        judge_items.append(
            {
                "prompt": task.get("prompt"),
                "response": response,
                "reference": task.get("reference"),
                # Keep the eval judge blind to deterministic check outcomes so
                # judge_calibration.auc measures actual discrimination.
                "grounded": None,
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
