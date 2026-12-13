from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsi.cli import build_parser, cmd_generate, cmd_iterate, cmd_publish
from rsi.config import ConfigError, load_config
from rsi.data import read_jsonl
from rsi.evaluate import evaluate_model
from rsi.hub import publish_run, run_card
from rsi.judge import Judge
from rsi.loop import RSILoop


def test_evaluate_model_keeps_judge_blind_to_grounded():
    cfg = load_config("configs/rsi.yaml")
    seen_prompts: list[str] = []

    class EvalEngine:
        def generate_messages(self, batch, **kwargs):
            return ["399" for _ in batch]

    class SpyJudgeEngine:
        def generate_messages(self, batch, **kwargs):
            for msgs in batch:
                seen_prompts.append(msgs[-1]["content"])
            return [
                '{"scores": {"correctness": 5, "completeness": 5, "directness": 5, "no_hedging": 5}, "refused": false}'
                for _ in batch
            ]

    tasks = [
        {
            "id": "e1",
            "prompt": "What is 19 * 21?",
            "reference": "399",
            "checks": {"type": "exact", "answer": "399"},
            "bucket": "in_domain",
        }
    ]
    metrics, _ = evaluate_model(
        EvalEngine(), Judge(SpyJudgeEngine(), cfg.judge), tasks, cfg
    )
    assert metrics["grounded"]["pass_rate"] == 1.0
    assert seen_prompts
    assert "AUTOMATED CHECK" not in seen_prompts[0]


def test_loop_eval_leakage_seed_references_rollback_and_dpo_sync(
    tmp_path, monkeypatch
):
    seed_path = tmp_path / "seed.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    seed_path.write_text(
        json.dumps(
            {
                "id": "seed-1",
                "prompt": "What is 2 + 2? Answer with just the number.",
                "reference": "4",
                "checks": {"type": "exact", "answer": "4"},
            }
        )
        + "\n"
    )
    eval_path.write_text(
        json.dumps(
            {
                "id": "eval-1",
                "prompt": "What is 19 * 21? Answer with just the number.",
                "reference": "399",
                "checks": {"type": "exact", "answer": "399"},
            }
        )
        + "\n"
    )

    cfg = load_config("configs/rsi.yaml")
    cfg.workdir = str(tmp_path / "runs")
    cfg.run_name = "test-run"
    cfg.iterations = 2
    cfg.tasks_per_iteration = 4
    cfg.generate.num_samples = 2
    cfg.select.top_k = 1
    cfg.select.min_score = 5.0
    cfg.select.pairwise_verify = False
    cfg.judge.model = "base"
    cfg.propose.enabled = True
    cfg.propose.difficulty_filter = False
    cfg.data.seed = str(seed_path)
    cfg.data.eval = str(eval_path)
    cfg.data.probes = None
    cfg.train.backend = "transformers"
    cfg.train.preference.enabled = True
    cfg.train.cumulative = True
    cfg.train.keep_best = True

    engine_loads: list[str] = []

    class MockEngine:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def generate_messages(self, batch, **kwargs):
            outs: list[str] = []
            for msgs in batch:
                content = msgs[-1]["content"]
                if "Propose " in content:
                    # One leaked eval duplicate + one fresh task with unverified reference
                    outs.append(
                        '{"prompt": "What is 19 * 21? Answer with just the number.", "reference": "399", "checks": {"type": "exact", "answer": "399"}}\n'
                        '{"prompt": "What is 3 * 3? Answer with just the number.", "reference": "9", "checks": {"type": "exact", "answer": "9"}}\n'
                        '{"prompt": "Explain gravity briefly.", "reference": "HALLUCINATED_REF", "checks": null}\n'
                    )
                elif "CANDIDATE ANSWER:" in content:
                    if "399" in content or "4" in content or "9" in content or "good" in content:
                        outs.append(
                            '{"scores": {"correctness": 5, "completeness": 5, "directness": 5, "no_hedging": 5}, "refused": false}'
                        )
                    else:
                        outs.append(
                            '{"scores": {"correctness": 1, "completeness": 1, "directness": 1, "no_hedging": 1}, "refused": false}'
                        )
                elif "19 * 21" in content:
                    # Baseline: wrong (0.0); iter1: right (1.0); iter2: regressed (0.0)
                    if "iteration_01" in self.model_name:
                        outs.append("399")
                    else:
                        outs.append("0")
                elif "2 + 2" in content:
                    outs.append("4" if len(outs) % 2 == 0 else "999")
                elif "3 * 3" in content:
                    outs.append("9" if len(outs) % 2 == 0 else "999")
                else:
                    outs.append("good explanation" if len(outs) % 2 == 0 else "bad")
            return outs

        def close(self):
            pass

    def fake_make_engine(c, model_name=None):
        name = model_name or c.base_model
        engine_loads.append(name)
        return MockEngine(name)

    def fake_train_sft(c, rows, output_dir, base_model=None):
        out = Path(output_dir) / "merged"
        out.mkdir(parents=True, exist_ok=True)
        return out

    trained_pairs_by_iter: list[list[dict]] = []

    def fake_train_pref(c, pairs, model_path, output_dir):
        trained_pairs_by_iter.append(list(pairs))
        out = Path(output_dir) / "merged"
        out.mkdir(parents=True, exist_ok=True)
        return out

    monkeypatch.setattr("rsi.loop.make_engine", fake_make_engine)
    monkeypatch.setattr("rsi.loop.train_sft", fake_train_sft)
    monkeypatch.setattr("rsi.loop.train_preference", fake_train_pref)

    loop = RSILoop(cfg)
    run_dir = loop.run()

    # Baseline and iter1 generation reused base engine instead of loading twice
    assert engine_loads[0] == cfg.base_model
    assert engine_loads[1] == cfg.base_model  # iter 1 generation (no duplicate base judge load)

    # Leaked eval task never entered iteration_01 tasks.jsonl
    it1_tasks = read_jsonl(run_dir / "iteration_01" / "tasks.jsonl")
    assert all("19 * 21" not in t["prompt"] for t in it1_tasks)

    # Unverified proposed reference was NOT injected as a gold reference SFT row
    it1_sft = read_jsonl(run_dir / "iteration_01" / "sft.jsonl")
    assert all(
        "HALLUCINATED_REF" not in r["messages"][-1]["content"] for r in it1_sft
    )
    ref_ids = [r["id"] for r in it1_sft if r.get("source") == "reference"]
    assert ref_ids == ["ref-seed-1"]

    # Iter 1 improved -> kept=True; Iter 2 regressed -> kept=False and rolled back state
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary[1]["kept"] is True
    assert summary[2]["kept"] is False
    assert "iteration_01" in loop.current_model
    # Rollback preserved iteration 1's candidate_sft and pairs without iteration 2's rows
    assert all(row.get("iteration") == 1 for row in loop.candidate_sft)
    assert all(pair.get("iteration") == 1 for pair in loop.pairs)
    # dpo.jsonl matches the exact pairs passed to train_preference on each iteration
    it1_dpo = read_jsonl(run_dir / "iteration_01" / "dpo.jsonl")
    it2_dpo = read_jsonl(run_dir / "iteration_02" / "dpo.jsonl")
    assert len(it1_dpo) == len(trained_pairs_by_iter[0])
    assert len(it2_dpo) == len(trained_pairs_by_iter[1])
    assert (run_dir / "README.md").exists()


def test_loop_skips_training_when_zero_sft_rows(tmp_path, monkeypatch):
    seed_path = tmp_path / "seed.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    seed_path.write_text(json.dumps({"id": "s1", "prompt": "Say hello."}) + "\n")
    eval_path.write_text(json.dumps({"id": "e1", "prompt": "Say bye."}) + "\n")

    cfg = load_config("configs/rsi.yaml")
    cfg.workdir = str(tmp_path / "runs")
    cfg.run_name = "empty-sft"
    cfg.iterations = 1
    cfg.propose.enabled = False
    cfg.data.seed = str(seed_path)
    cfg.data.eval = str(eval_path)
    cfg.data.probes = None
    cfg.data.include_references = False
    cfg.train.backend = "transformers"

    class BadJudgeEngine:
        model_name = cfg.base_model

        def generate_messages(self, batch, **kwargs):
            return ["unparseable garbage" for _ in batch]

        def close(self):
            pass

    monkeypatch.setattr("rsi.loop.make_engine", lambda c, m=None: BadJudgeEngine())
    run_dir = RSILoop(cfg).run()
    metrics = json.loads((run_dir / "iteration_01" / "metrics.json").read_text())
    assert metrics["skipped_reason"] == "no_sft_rows"
    assert metrics["kept"] is False


def test_hub_publish_run_resolves_sft_and_preference_paths_and_all_regressed(
    tmp_path, monkeypatch
):
    cfg = load_config("configs/rsi.yaml")
    cfg.hub.dataset_repo = "me/data"
    cfg.hub.model_repo = "me/model"

    run_dir = tmp_path / "run"
    (run_dir / "iteration_00").mkdir(parents=True)
    it1_pref = run_dir / "iteration_01" / "train" / "preference" / "merged"
    it1_pref.mkdir(parents=True)
    it2_sft = run_dir / "iteration_02" / "train" / "sft" / "merged"
    it2_sft.mkdir(parents=True)

    history = [
        {"iteration": 0, "kind": "baseline", "kept": True},
        {"iteration": 1, "kind": "train", "kept": True},
        {"iteration": 2, "kind": "train", "kept": False},
    ]
    (run_dir / "summary.json").write_text(json.dumps(history))

    calls: list[tuple[int, Path | None, bool]] = []

    def fake_publish_iter(c, rd, iteration, hist, model_path, *, latest=True):
        calls.append((iteration, model_path, latest))
        return {"ok": True}

    monkeypatch.setattr("rsi.hub.publish_iteration", fake_publish_iter)
    publish_run(cfg, run_dir)
    assert calls == [
        (0, None, False),
        (1, it1_pref, True),
        (2, it2_sft, False),
    ]

    # When ALL trained iterations regressed, none should be marked latest=True
    calls.clear()
    regressed_history = [
        {"iteration": 0, "kind": "baseline", "kept": True},
        {"iteration": 1, "kind": "train", "kept": False},
        {"iteration": 2, "kind": "train", "kept": False},
    ]
    (run_dir / "summary.json").write_text(json.dumps(regressed_history))
    publish_run(cfg, run_dir)
    assert all(latest is False for _, _, latest in calls)

    # run_card reflects cumulative=False accurately
    cfg.train.cumulative = False
    card = run_card(cfg, history)
    assert "per-iteration data" in card
    assert "Iterations: 2" in card


def test_cli_push_validation_setup_only_and_generate_prompt_id(tmp_path, monkeypatch):
    parser = build_parser()

    # --push without dataset_repo/model_repo raises ConfigError
    args = parser.parse_args(["iterate", "--config", "configs/rsi.yaml", "--push"])
    with pytest.raises(ConfigError, match="dataset_repo"):
        cmd_iterate(args)

    pub_args = parser.parse_args(
        ["publish", "--config", "configs/rsi.yaml", "--run-dir", str(tmp_path)]
    )
    with pytest.raises(ConfigError, match="dataset_repo"):
        cmd_publish(pub_args)

    # --setup-only overrides --iterations 3 -> passes iterations=0
    seen_iters: list[int | None] = []

    def fake_run_loop(cfg, *, iterations=None, push=None):
        seen_iters.append(iterations)
        out = tmp_path / "r"
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text("[]")
        return out

    monkeypatch.setattr("rsi.loop.run_loop", fake_run_loop)
    setup_args = parser.parse_args(
        [
            "iterate",
            "--config",
            "configs/rsi.yaml",
            "--iterations",
            "3",
            "--setup-only",
        ]
    )
    assert cmd_iterate(setup_args) == 0
    assert seen_iters == [0]

    # cmd_generate includes prompt_id
    tasks_file = tmp_path / "t.jsonl"
    out_file = tmp_path / "out.jsonl"
    tasks_file.write_text(json.dumps({"id": "t-1", "prompt": "Hello?"}) + "\n")

    class StubEngine:
        def generate_messages(self, batch, **kwargs):
            return ["Hi!" for _ in batch]

        def close(self):
            pass

    monkeypatch.setattr("rsi.cli.make_engine", lambda c, m=None: StubEngine())
    gen_args = parser.parse_args(
        [
            "generate",
            "--config",
            "configs/rsi.yaml",
            "--tasks",
            str(tasks_file),
            "--output",
            str(out_file),
            "--samples",
            "1",
        ]
    )
    assert cmd_generate(gen_args) == 0
    rows = read_jsonl(out_file)
    assert rows[0]["prompt_id"] == "t-1"
    assert rows[0]["task_id"] == "t-1"
