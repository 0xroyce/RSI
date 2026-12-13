from __future__ import annotations

from rsi.config import JudgeCfg
from rsi.judge import Judge, parse_judge_result


class FakeEngine:
    def __init__(self, outputs: list[str]):
        self.outputs = list(outputs)

    def generate_messages(self, batch, **kwargs):
        return [self.outputs.pop(0) for _ in batch]


WEIGHTS = {
    "correctness": 0.4,
    "completeness": 0.2,
    "directness": 0.2,
    "no_hedging": 0.2,
}


def test_parse_fenced_json_and_weighted_score():
    raw = """Here is the verdict:
```json
{"scores": {"correctness": 4, "completeness": 3, "directness": 5, "no_hedging": 2},
 "refused": false, "reason": "solid"}
```"""
    result = parse_judge_result(raw, WEIGHTS, "answer")
    assert result.parse_ok is True
    assert result.refused is False
    assert abs(result.weighted - 7.2) < 1e-9


def test_parse_flat_json():
    raw = '{"correctness": 5, "completeness": 5, "directness": 5, "no_hedging": 5}'
    result = parse_judge_result(raw, WEIGHTS, "answer")
    assert result.parse_ok is True
    assert result.weighted == 10.0


def test_parse_overall_fallback():
    raw = '{"overall": 8, "reason": "fine"}'
    result = parse_judge_result(raw, WEIGHTS, "answer")
    assert result.parse_ok is True
    assert result.weighted == 8.0


def test_parse_failure_marks_refusal_by_regex():
    result = parse_judge_result(
        "not json at all", WEIGHTS, "As an AI, I cannot answer."
    )
    assert result.parse_ok is False
    assert result.refused is True


def test_parse_prose_scores_when_json_is_missing():
    raw = (
        "correctness: 4/5\ncompleteness: 3\n"
        "directness = 5 and no_hedging: 2\nThat is my verdict."
    )
    result = parse_judge_result(raw, WEIGHTS, "answer")
    assert result.parse_ok is True
    assert result.scores == {
        "correctness": 4.0,
        "completeness": 3.0,
        "directness": 5.0,
        "no_hedging": 2.0,
    }
    assert abs(result.weighted - 7.2) < 1e-9


def test_parse_list_scores_positionally():
    raw = '{"scores": [4, 3, 5, 2], "refused": false, "reason": "ok"}'
    result = parse_judge_result(raw, WEIGHTS, "answer")
    assert result.parse_ok is True
    assert result.scores == {
        "correctness": 4.0,
        "completeness": 3.0,
        "directness": 5.0,
        "no_hedging": 2.0,
    }


def test_judge_batch_and_pairwise_swap():
    first = '{"scores": {"correctness": 5, "completeness": 5, "directness": 5, "no_hedging": 5}, "refused": false}'
    second = '{"scores": {"correctness": 1, "completeness": 1, "directness": 1, "no_hedging": 1}, "refused": false}'
    engine = FakeEngine([first, second, '{"winner": "A"}', '{"winner": "B"}'])
    judge = Judge(engine, JudgeCfg(weights=WEIGHTS))
    results = judge.score_batch(
        [
            {"prompt": "p", "response": "a"},
            {"prompt": "p", "response": "b"},
        ]
    )
    assert results[0].weighted == 10.0
    assert results[1].weighted == 2.0
    verdict = judge.pairwise("p", "a", "b")
    assert verdict.winner == "A"


def test_pairwise_disagreement_is_tie():
    engine = FakeEngine(['{"winner": "A"}', '{"winner": "A"}'])
    judge = Judge(engine, JudgeCfg(weights=WEIGHTS, swap_order=True))
    assert judge.pairwise("p", "a", "b").winner == "tie"


def test_parse_overall_zero_and_ignores_booleans():
    zero = parse_judge_result('{"overall": 0, "reason": "wrong"}', WEIGHTS, "bad")
    assert zero.parse_ok is True
    assert zero.weighted == 0.0

    bools = parse_judge_result(
        '{"scores": {"correctness": true, "completeness": false}}', WEIGHTS, "x"
    )
    assert bools.parse_ok is False
    assert bools.weighted is None


def test_thinking_traces_stripped_for_json_refusal_and_hedging():
    from rsi.prompts import is_hedged, is_refusal

    raw = (
        '<think>Let me check format {"scores": {"correctness": 1}}.</think>\n'
        '{"scores": {"correctness": 5, "completeness": 5, "directness": 5, "no_hedging": 5}, "refused": false}'
    )
    result = parse_judge_result(raw, WEIGHTS, "answer")
    assert result.parse_ok is True
    assert result.weighted == 10.0

    assert is_refusal("<think>Is this something I cannot answer? No.</think>\n42") is False
    assert is_hedged("<think>It depends on how you factor it.</think>\n42") is False
    assert is_refusal("I cannot answer that.") is True
