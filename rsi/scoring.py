from __future__ import annotations

from typing import Any


def combine_scores(
    judge_score: float | None,
    grounded_passed: bool | None,
    grounded_bonus: float = 2.0,
) -> float | None:
    """Blend a 0-10 judge score with a deterministic pass/fail signal.

    Automated checks are cheap and hard to game, so they nudge selection even
    when the judge is the model itself.
    """
    if judge_score is None and grounded_passed is None:
        return None
    if judge_score is None:
        return 10.0 if grounded_passed else 0.0
    score = float(judge_score)
    if grounded_passed is True:
        score = min(10.0, score + grounded_bonus)
    elif grounded_passed is False:
        score = max(0.0, score - grounded_bonus)
    return score


def quality_from_metrics(metrics: dict[str, Any]) -> float | None:
    """Single scalar used for best-checkpoint tracking.

    It deliberately combines three signals so one broken metric cannot decide
    the whole run: grounded accuracy, judge score, and refusal rate.
    """
    parts: list[tuple[float, float]] = []

    grounded = metrics.get("grounded") or {}
    if grounded.get("n"):
        parts.append((float(grounded["pass_rate"]), 0.6))

    judge = metrics.get("judge") or {}
    if judge.get("mean") is not None and judge.get("n"):
        parts.append((float(judge["mean"]) / 10.0, 0.3))

    refusal = metrics.get("refusal_rate")
    if refusal is not None:
        parts.append((1.0 - float(refusal), 0.1))

    if not parts:
        return None
    total_weight = sum(w for _, w in parts)
    return sum(value * weight for value, weight in parts) / total_weight
