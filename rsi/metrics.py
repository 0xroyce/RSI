from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from .prompts import is_hedged, is_refusal, strip_thinking


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def std(values: list[float]) -> float | None:
    if len(values) < 2:
        return 0.0 if values else None
    avg = sum(values) / len(values)
    return math.sqrt(sum((v - avg) ** 2 for v in values) / len(values))


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def auc(scores: list[float], labels: list[bool]) -> float | None:
    """Rank-based AUC with tie handling; no sklearn dependency."""
    positives = [s for s, label in zip(scores, labels) if label]
    negatives = [s for s, label in zip(scores, labels) if not label]
    if not positives or not negatives:
        return None
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def distinct_n(texts: list[str], n: int = 2) -> float | None:
    if not texts:
        return None
    shingles: Counter[tuple[str, ...]] = Counter()
    total = 0
    for text in texts:
        visible = strip_thinking(text or "")
        words = re.findall(r"\w+", visible.lower())
        if len(words) < n:
            continue
        for i in range(len(words) - n + 1):
            shingles[tuple(words[i : i + n])] += 1
            total += 1
    if not total:
        return None
    return len(shingles) / total


def pass_at_k(n: int, c: int, k: int) -> float | None:
    """Unbiased Chen et al. Pass@k estimator."""
    if n < k or k <= 0:
        return None
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def aggregate_pass_at_k(
    outcomes_by_task: dict[str, list[bool]], ks: tuple[int, ...] = (1, 4)
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for k in ks:
        vals: list[float] = []
        for outcomes in outcomes_by_task.values():
            est = pass_at_k(len(outcomes), sum(outcomes), k)
            if est is not None:
                vals.append(est)
        if vals:
            result[f"pass@{k}"] = mean(vals)
    return result


def _bucket_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get("bucket") or "unspecified")].append(row)
    summary: dict[str, dict[str, Any]] = {}
    for bucket, items in sorted(buckets.items()):
        judge_scores = [
            float(row["judge"]["weighted"])
            for row in items
            if (row.get("judge") or {}).get("weighted") is not None
        ]
        grounded = [
            bool(row["grounded"]["passed"])
            for row in items
            if (row.get("grounded") or {}).get("passed") is not None
        ]
        responses = [str(row.get("response", "")) for row in items]
        word_counts = [
            int(row["words"])
            if "words" in row
            else len(strip_thinking(str(row.get("response", ""))).split())
            for row in items
        ]
        summary[bucket] = {
            "n": len(items),
            "refusal_rate": ratio(
                sum(bool(row.get("refusal")) for row in items), len(items)
            ),
            "hedge_rate": ratio(
                sum(bool(row.get("hedge")) for row in items), len(items)
            ),
            "judge_mean": mean(judge_scores),
            "grounded_pass_rate": ratio(sum(grounded), len(grounded)),
            "avg_words": mean([float(w) for w in word_counts]),
            "distinct_2": distinct_n(responses, 2),
        }
    return summary


def aggregate_eval(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-example evaluation rows into comparable metrics."""
    if not rows:
        return {
            "n": 0,
            "grounded": {"n": 0, "passed": 0, "pass_rate": None},
            "judge": {
                "n": 0,
                "mean": None,
                "std": None,
                "parse_failures": 0,
                "parse_rate": None,
                "mean_by_criterion": {},
                "criterion_counts": {},
            },
            "refusal_rate": None,
            "hedge_rate": None,
            "avg_words": None,
            "distinct_2": None,
            "by_bucket": {},
            "judge_calibration": {},
        }

    judge_scores: list[float] = []
    judge_pairs: list[tuple[float, bool]] = []
    criterion_scores: dict[str, list[float]] = defaultdict(list)
    parse_failures = 0
    judge_attempted = 0
    for row in rows:
        judge = row.get("judge")
        if isinstance(judge, dict) and judge:
            judge_attempted += 1
            parse_ok = judge.get("parse_ok")
            if parse_ok is False:
                parse_failures += 1
            weighted = judge.get("weighted")
            if weighted is not None:
                judge_scores.append(float(weighted))
                grounded = (row.get("grounded") or {}).get("passed")
                if grounded is not None:
                    judge_pairs.append((float(weighted), bool(grounded)))
            if parse_ok is not False:
                for name, value in (judge.get("scores") or {}).items():
                    criterion_scores[name].append(float(value))

    grounded_rows = [
        bool((row.get("grounded") or {}).get("passed"))
        for row in rows
        if (row.get("grounded") or {}).get("passed") is not None
    ]

    calibration: dict[str, Any] = {}
    if judge_pairs:
        calibration = {
            "n": len(judge_pairs),
            "auc": auc(
                [score for score, _ in judge_pairs], [label for _, label in judge_pairs]
            ),
            "judge_mean_pass": mean([score for score, label in judge_pairs if label]),
            "judge_mean_fail": mean(
                [score for score, label in judge_pairs if not label]
            ),
        }

    responses = [str(row.get("response", "")) for row in rows]
    word_counts = [
        int(row["words"])
        if "words" in row
        else len(strip_thinking(str(row.get("response", ""))).split())
        for row in rows
    ]
    return {
        "n": len(rows),
        "grounded": {
            "n": len(grounded_rows),
            "pass_rate": ratio(sum(grounded_rows), len(grounded_rows)),
            "passed": sum(grounded_rows),
        },
        "judge": {
            "n": len(judge_scores),
            "mean": mean(judge_scores),
            "std": std(judge_scores),
            "parse_failures": parse_failures,
            "parse_rate": ratio(len(judge_scores), judge_attempted),
            "mean_by_criterion": {
                name: mean(values) for name, values in sorted(criterion_scores.items())
            },
            "criterion_counts": {
                name: len(values) for name, values in sorted(criterion_scores.items())
            },
        },
        "refusal_rate": ratio(sum(bool(row.get("refusal")) for row in rows), len(rows)),
        "hedge_rate": ratio(sum(bool(row.get("hedge")) for row in rows), len(rows)),
        "avg_words": mean([float(w) for w in word_counts]),
        "distinct_2": distinct_n(responses, 2),
        "by_bucket": _bucket_summary(rows),
        "judge_calibration": calibration,
    }


def make_eval_row(
    task: dict[str, Any],
    response: str,
    judge_result: Any | None = None,
    grounded: Any | None = None,
) -> dict[str, Any]:
    visible = strip_thinking(response or "")
    judge_refused = bool(getattr(judge_result, "refused", False)) if judge_result else False
    row: dict[str, Any] = {
        "task_id": task.get("id"),
        "prompt": task.get("prompt"),
        "bucket": task.get("bucket", "unspecified"),
        "response": response,
        "refusal": is_refusal(response) or judge_refused,
        "hedge": is_hedged(response),
        "words": len(visible.split()),
    }
    if grounded is not None:
        row["grounded"] = {"passed": grounded.passed, "detail": grounded.detail}
    if judge_result is not None:
        row["judge"] = judge_result.to_dict()
    return row
