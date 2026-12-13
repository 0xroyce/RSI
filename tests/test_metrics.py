from __future__ import annotations

from rsi.metrics import aggregate_eval, auc, distinct_n
from rsi.scoring import combine_scores, quality_from_metrics


def test_auc_perfect_and_tied():
    assert auc([1, 2, 3, 4], [False, False, True, True]) == 1.0
    assert auc([1, 1], [False, True]) == 0.5
    assert auc([1], [True]) is None


def test_distinct_n():
    assert distinct_n(["a b c"], 2) == 1.0
    assert distinct_n(["a b a b"], 2) == 2 / 3
    assert distinct_n([], 2) is None


def _row(score, grounded, bucket="in_domain"):
    return {
        "bucket": bucket,
        "response": "some answer",
        "refusal": False,
        "hedge": False,
        "grounded": {"passed": grounded},
        "judge": {"weighted": score, "parse_ok": True, "scores": {"correctness": 4}},
    }


def test_aggregate_eval_and_calibration():
    rows = [
        _row(9.0, True),
        _row(8.0, True),
        _row(3.0, False),
        {"bucket": "out_of_domain", "response": "x", "refusal": True, "hedge": True},
    ]
    metrics = aggregate_eval(rows)
    assert metrics["n"] == 4
    assert metrics["grounded"]["pass_rate"] == 2 / 3
    assert metrics["judge"]["mean"] == 20 / 3
    assert metrics["judge_calibration"]["n"] == 3
    assert metrics["judge_calibration"]["auc"] == 1.0
    assert metrics["by_bucket"]["out_of_domain"]["refusal_rate"] == 1.0


def test_combine_scores_and_quality():
    assert combine_scores(7.0, True) == 9.0
    assert combine_scores(7.0, False) == 5.0
    assert combine_scores(None, True) == 10.0
    metrics = {
        "grounded": {"n": 2, "pass_rate": 0.5},
        "judge": {"n": 2, "mean": 6.0},
        "refusal_rate": 0.0,
    }
    quality = quality_from_metrics(metrics)
    assert quality is not None
    assert 0 < quality < 1
