from __future__ import annotations

from pathlib import Path

from types import SimpleNamespace

from rsi.data import (
    build_preference_pairs,
    build_sft_from_judged,
    dedupe_preference_pairs,
    dedupe_sft_rows,
    dedupe_tasks,
    jaccard,
    load_tasks,
    mix_general,
    normalize_task,
    sft_messages,
)


def test_load_seed_tasks():
    tasks = load_tasks(Path(__file__).parents[1] / "data" / "seed.jsonl")
    assert len(tasks) == 24
    assert all(task["prompt"] for task in tasks)
    assert any(task["checks"] for task in tasks)


def test_normalize_task_from_messages():
    task = normalize_task(
        {
            "messages": [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "4"},
            ]
        }
    )
    assert task["prompt"] == "What is 2+2?"
    assert task["reference"] == "4"


def test_dedupe_tasks():
    base = [{"id": "a", "prompt": "Explain how a hash table handles collisions."}]
    new = [
        {"id": "b", "prompt": "Explain how a hash table handles collisions."},
        {"id": "c", "prompt": "What causes tides?"},
    ]
    deduped = dedupe_tasks(new, threshold=0.85, against=base)
    assert [task["id"] for task in deduped] == ["c"]
    assert jaccard(base[0]["prompt"], new[0]["prompt"]) == 1.0


def _judged_row(prompt_id: str, candidate_id: str, score: float, response: str):
    return {
        "candidate_id": candidate_id,
        "prompt_id": prompt_id,
        "task_id": prompt_id,
        "prompt": "prompt " + prompt_id,
        "response": response,
        "score": score,
        "iteration": 1,
        "model": "m",
    }


def test_build_sft_top_k_and_min_score():
    judged = [
        _judged_row("p1", "c1", 9.0, "best answer"),
        _judged_row("p1", "c2", 8.0, "second answer"),
        _judged_row("p1", "c3", 4.0, "too low"),
        _judged_row("p2", "c4", 7.0, "other"),
    ]
    rows = build_sft_from_judged(judged, top_k=2, min_score=5.0)
    assert len(rows) == 3
    assert rows[0]["messages"][-1]["content"] == "best answer"
    assert rows[1]["messages"][-1]["content"] == "second answer"
    assert rows[2]["messages"][-1]["content"] == "other"


def test_build_preference_pairs_gap():
    judged = [
        _judged_row("p1", "c1", 9.0, "good answer"),
        _judged_row("p1", "c2", 3.0, "bad answer"),
        _judged_row("p2", "c3", 7.0, "fine"),
        _judged_row("p2", "c4", 6.5, "also fine"),
    ]
    pairs = build_preference_pairs(judged, min_gap=1.5, max_pairs=10)
    assert len(pairs) == 1
    assert pairs[0]["chosen"] == "good answer"
    assert pairs[0]["rejected"] == "bad answer"


def test_dedupe_sft_rows():
    rows = [
        {"messages": sft_messages("What is 2+2?", "4")},
        {"messages": sft_messages("What is 2+2?", " 4 ")},
        {"messages": sft_messages("What is 3+3?", "6")},
    ]
    deduped = dedupe_sft_rows(rows)
    assert len(deduped) == 2


def test_mix_general(tmp_path):
    general_path = tmp_path / "general.jsonl"
    general_path.write_text(
        "\n".join(f'{{"prompt": "g{i}", "response": "r{i}"}}' for i in range(10))
    )
    rows = [
        {"id": f"r{i}", "messages": sft_messages(f"p{i}", f"a{i}")} for i in range(10)
    ]
    mixed = mix_general(rows, str(general_path), ratio=0.2, seed=1)
    assert len(mixed) == 12
    assert any(row.get("source") == "general" for row in mixed)


def test_normalize_task_preserves_zero_reference():
    task = normalize_task({"prompt": "What is 5 - 5?", "reference": 0})
    assert task is not None
    assert task["reference"] == "0"


def test_load_tasks_explicit_custom_fields_override(tmp_path):
    path = tmp_path / "custom.jsonl"
    path.write_text(
        '{"prompt": "ignore", "question": "real prompt", "reference": "old", "solution": "real ref"}\n'
    )
    tasks = load_tasks(str(path), prompt_field="question", reference_field="solution")
    assert len(tasks) == 1
    assert tasks[0]["prompt"] == "real prompt"
    assert tasks[0]["reference"] == "real ref"


def test_build_sft_excludes_failed_grounded():
    judged = [
        {**_judged_row("p1", "c1", 8.0, "wrong code"), "grounded": {"passed": False}},
        {**_judged_row("p1", "c2", 7.0, "right code"), "grounded": {"passed": True}},
    ]
    rows = build_sft_from_judged(judged, top_k=2, min_score=5.0)
    assert len(rows) == 1
    assert rows[0]["messages"][-1]["content"] == "right code"


def test_build_preference_pairs_filters_and_drops_disagreement():
    class FlipJudge:
        def pairwise(self, *args, **kwargs):
            return SimpleNamespace(winner="B", parse_ok=True)

    judged = [
        # Best failed grounded -> skipped
        {**_judged_row("p_fail", "c1", 8.0, "a"), "grounded": {"passed": False}},
        {**_judged_row("p_fail", "c2", 2.0, "b"), "grounded": {"passed": False}},
        # Best below min_chosen_score -> skipped
        _judged_row("p_low", "c3", 3.5, "weak"),
        _judged_row("p_low", "c4", 1.0, "worse"),
        # Valid high-gap pair
        {**_judged_row("p_ok", "c5", 9.0, "great"), "grounded": {"passed": True}},
        {**_judged_row("p_ok", "c6", 2.0, "poor"), "grounded": {"passed": False}},
        # Valid lower-gap pair
        _judged_row("p_mid", "c7", 8.0, "solid"),
        _judged_row("p_mid", "c8", 5.0, "meh"),
    ]
    pairs = build_preference_pairs(
        judged, min_gap=1.5, max_pairs=10, min_chosen_score=5.0
    )
    assert [p["task_id"] for p in pairs] == ["p_ok", "p_mid"]

    # Pairwise judge picking "B" drops unchecked p_mid, while verified PASS > FAIL
    # ground-truth p_ok is protected from being vetoed by a blind judge.
    dropped = build_preference_pairs(
        judged,
        min_gap=1.5,
        max_pairs=10,
        judge=FlipJudge(),
        pairwise_verify=True,
        min_chosen_score=5.0,
    )
    assert [p["task_id"] for p in dropped] == ["p_ok"]


def test_dedupe_preference_pairs():
    pairs = [
        {"prompt": "What is 2+2?", "chosen": "4", "rejected": "5"},
        {"prompt": "what is 2+2?", "chosen": " 4 ", "rejected": "5"},
        {"prompt": "What is 3+3?", "chosen": "6", "rejected": "7"},
    ]
    assert len(dedupe_preference_pairs(pairs)) == 2


def test_token_shingles_preserves_math_operators_and_catches_paraphrases():
    from rsi.data import exclude_eval_leakage, prompt_similarity, token_shingles

    assert token_shingles("What is 19 * 21?") != token_shingles("What is 19 + 21?")
    assert prompt_similarity("What is 19 * 21?", "What is 19 + 21?") < 0.70

    eval_tasks = [{"id": "e1", "prompt": "Explain how a hash table resolves key collisions in Python."}]
    near_dup = [{"id": "p1", "prompt": "Explain how a hash table resolves key collisions in Python please."}]
    assert exclude_eval_leakage(near_dup, eval_tasks, threshold=0.70) == []


def test_sft_filtering_tiebreak_buffer_and_normalize():
    from rsi.data import normalize_sft_rows, update_sft_buffer

    judged = [
        {**_judged_row("p1", "c1", 10.0, "tied low judge"), "judge": {"weighted": 7.0, "parse_ok": True}},
        {**_judged_row("p1", "c2", 10.0, "tied high judge"), "judge": {"weighted": 9.5, "parse_ok": True}},
        {**_judged_row("p1", "c3", 9.0, "<think>truncated without close"), "judge": {"weighted": 9.0, "parse_ok": True}},
        {**_judged_row("p1", "c4", 9.0, "I cannot answer that."), "refusal": True, "judge": {"weighted": 9.0, "parse_ok": True}},
    ]
    rows = build_sft_from_judged(judged, top_k=1, min_score=5.0)
    assert len(rows) == 1
    assert rows[0]["messages"][-1]["content"] == "tied high judge"

    # Per-prompt top-k replacement evicts lower-scoring older iteration rows
    old = [{**rows[0], "score": 7.0, "iteration": 1}]
    newer = [{**rows[0], "id": "c-new", "score": 9.5, "iteration": 2, "messages": sft_messages("prompt p1", "better answer")}]
    buf = update_sft_buffer(old, newer, top_k=1)
    assert len(buf) == 1
    assert buf[0]["messages"][-1]["content"] == "better answer"

    # normalize_sft_rows accepts seed-style {prompt, reference} rows
    norm = normalize_sft_rows([{"id": "s1", "prompt": "2+2?", "reference": "4"}])
    assert len(norm) == 1
    assert norm[0]["messages"][-1]["content"] == "4"


def test_preference_eligible_chosen_fallback_contradictions_and_mix_general_cap(tmp_path):
    # candidates[0] failed grounded check, candidates[1] passed -> should pick candidates[1]
    judged = [
        {**_judged_row("p1", "c1", 9.0, "failed high"), "grounded": {"passed": False}},
        {**_judged_row("p1", "c2", 8.0, "passed good"), "grounded": {"passed": True}},
        {**_judged_row("p1", "c3", 2.0, "bad"), "grounded": {"passed": False}},
    ]
    pairs = build_preference_pairs(judged, min_gap=1.5, max_pairs=10, min_chosen_score=5.0)
    assert len(pairs) == 1
    assert pairs[0]["chosen"] == "passed good"

    # Contradictory (A,B) vs (B,A) keeps higher-gap / newer direction
    contradictions = [
        {"prompt": "p?", "chosen": "A", "rejected": "B", "gap": 2.0, "iteration": 1},
        {"prompt": "p?", "chosen": "B", "rejected": "A", "gap": 5.0, "iteration": 2},
    ]
    resolved = dedupe_preference_pairs(contradictions)
    assert len(resolved) == 1
    assert resolved[0]["chosen"] == "B"

    # mix_general respects max_total and filters eval leakage
    gen_path = tmp_path / "gen.jsonl"
    gen_path.write_text(
        '{"prompt": "Leaked eval prompt exact match", "response": "leak"}\n'
        + "\n".join(f'{{"prompt": "gen prompt {i}", "response": "ans {i}"}}' for i in range(10))
    )
    base_rows = [{"id": f"r{i}", "messages": sft_messages(f"p{i}", f"a{i}")} for i in range(8)]
    mixed = mix_general(
        base_rows,
        str(gen_path),
        ratio=0.5,
        seed=1,
        max_total=10,
        against_eval=[{"id": "e1", "prompt": "Leaked eval prompt exact match"}],
    )
    assert len(mixed) <= 10
    assert all("Leaked eval" not in r["messages"][-2]["content"] for r in mixed)
