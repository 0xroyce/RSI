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

    Combines grounded accuracy (0.6), judge score penalized by parse rate (0.3),
    and non-refusal rate (0.1). Importantly:
    - If the judge ran and failed on some/all rows, the judge component is scaled
      by parse_rate (0.0 on 100% failure) instead of dropping its weight and
      artificially inflating quality.
    - If neither grounded checks nor a judge ran, returns None rather than
      scoring arbitrary non-refusing output at 1.0.
    """
    parts: list[tuple[float, float]] = []
    has_signal = False

    grounded = metrics.get("grounded") or {}
    if grounded.get("n") and grounded.get("pass_rate") is not None:
        parts.append((float(grounded["pass_rate"]), 0.6))
        has_signal = True

    judge = metrics.get("judge") or {}
    judge_n = int(judge.get("n") or 0)
    parse_failures = int(judge.get("parse_failures") or 0)
    judge_attempted = judge_n + parse_failures
    if judge_attempted > 0:
        parse_rate = judge_n / judge_attempted
        judge_val = (
            (float(judge["mean"]) / 10.0) * parse_rate
            if judge.get("mean") is not None and judge_n > 0
            else 0.0
        )
        parts.append((judge_val, 0.3))
        has_signal = True

    if not has_signal:
        return None

    refusal = metrics.get("refusal_rate")
    if refusal is not None:
        parts.append((1.0 - float(refusal), 0.1))

    total_weight = sum(w for _, w in parts)
    return sum(value * weight for value, weight in parts) / total_weight
