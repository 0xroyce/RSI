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


def test_quality_penalizes_judge_parse_failures_and_returns_none_when_empty():
    # Healthy judge vs 100% parse failure must NEVER reward broken judge
    healthy = {
        "grounded": {"n": 2, "pass_rate": 0.5},
        "judge": {"n": 2, "parse_failures": 0, "mean": 6.0},
        "refusal_rate": 0.0,
    }
    broken_judge = {
        "grounded": {"n": 2, "pass_rate": 0.5},
        "judge": {"n": 0, "parse_failures": 2, "mean": None},
        "refusal_rate": 0.0,
    }
    half_broken = {
        "grounded": {"n": 2, "pass_rate": 0.5},
        "judge": {"n": 1, "parse_failures": 1, "mean": 6.0},
        "refusal_rate": 0.0,
    }
    q_healthy = quality_from_metrics(healthy)
    q_half = quality_from_metrics(half_broken)
    q_broken = quality_from_metrics(broken_judge)
    assert q_healthy is not None and q_half is not None and q_broken is not None
    assert q_broken < q_half < q_healthy

    # No grounded checks and no judge -> None
    assert quality_from_metrics({"grounded": {"n": 0}, "judge": {"n": 0}}) is None


def test_aggregate_eval_empty_schema_thinking_strip_and_pass_at_k():
    from types import SimpleNamespace
    from rsi.metrics import aggregate_pass_at_k, make_eval_row, pass_at_k

    empty = aggregate_eval([])
    assert empty["grounded"]["passed"] == 0
    assert empty["judge"]["parse_rate"] is None
    assert empty["judge"]["mean_by_criterion"] == {}
    assert empty["judge"]["criterion_counts"] == {}

    # Thinking traces excluded from words and distinct_2; judge_result.refused merged
    row = make_eval_row(
        {"id": "t1", "prompt": "p", "bucket": "in_domain"},
        "<think>very long verbose chain of thought words here</think>\nfour two",
        judge_result=SimpleNamespace(
            weighted=8.0,
            parse_ok=True,
            refused=True,
            scores={"correctness": 4.0},
            to_dict=lambda: {
                "weighted": 8.0,
                "parse_ok": True,
                "refused": True,
                "scores": {"correctness": 4.0},
            },
        ),
        grounded=SimpleNamespace(passed=True, detail="ok"),
    )
    assert row["words"] == 2
    assert row["refusal"] is True

    # Unbiased pass@k
    assert pass_at_k(4, 0, 1) == 0.0
    assert pass_at_k(4, 4, 4) == 1.0
    assert abs(pass_at_k(4, 2, 2) - (5 / 6)) < 1e-9
    agg = aggregate_pass_at_k(
        {"t1": [True, True, False, False], "t2": [True, True, True, True]},
        ks=(1, 2, 4),
    )
    assert agg["pass@1"] == 0.75
    assert agg["pass@4"] == 1.0
