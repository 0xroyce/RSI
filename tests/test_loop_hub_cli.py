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

    calls: list[tuple[int, Path | None, bool, str | None]] = []

    def fake_publish_iter(
        c,
        rd,
        iteration,
        hist,
        model_path,
        *,
        latest=True,
        api=None,
        card_cfg=None,
        upload_root_files=True,
    ):
        calls.append((iteration, model_path, latest, card_cfg.run_name if card_cfg else None))
        return {"ok": True}

    from types import SimpleNamespace

    monkeypatch.setattr(
        "rsi.hub._api", lambda c: SimpleNamespace(whoami=lambda: {"name": "me"})
    )
    monkeypatch.setattr("rsi.hub.publish_iteration", fake_publish_iter)

    # Save a run-specific config.yaml whose run_name differs from caller cfg
    from rsi.config import save_config

    saved_cfg = load_config("configs/rsi.yaml")
    saved_cfg.run_name = "saved-from-disk"
    save_config(saved_cfg, run_dir / "config.yaml")

    publish_run(cfg, run_dir)
    assert calls == [
        (0, None, False, "saved-from-disk"),
        (1, it1_pref, True, "saved-from-disk"),
        (2, it2_sft, False, "saved-from-disk"),
    ]

    # Skipped iterations must NOT publish stale checkpoints
    calls.clear()
    skipped_history = [
        {"iteration": 0, "kind": "baseline", "kept": True},
        {"iteration": 1, "kind": "train", "kept": False, "skipped_reason": "no_sft_rows"},
        {"iteration": 2, "kind": "train", "kept": True},
    ]
    (run_dir / "summary.json").write_text(json.dumps(skipped_history))
    publish_run(cfg, run_dir)
    assert calls[1][1] is None  # skipped iteration passes model_path=None
    assert calls[2][1] == it2_sft and calls[2][2] is True

    # When ALL trained iterations regressed, none should be marked latest=True
    calls.clear()
    regressed_history = [
        {"iteration": 0, "kind": "baseline", "kept": True},
        {"iteration": 1, "kind": "train", "kept": False},
        {"iteration": 2, "kind": "train", "kept": False},
    ]
    (run_dir / "summary.json").write_text(json.dumps(regressed_history))
    publish_run(cfg, run_dir)
    assert all(latest is False for _, _, latest, _ in calls)

    # run_card reflects cumulative=False accurately and includes new columns
    cfg.train.cumulative = False
    card = run_card(cfg, history)
    assert "per-iteration data" in card
    assert "Iterations: 2" in card
    assert "| auc |" in card
    assert "| distinct-2 |" in card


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

    # --setup-only overrides --iterations 3 -> passes iterations=0; --no-push and --resume pass through
    seen_calls: list[dict[str, object]] = []

    def fake_run_loop(cfg, *, iterations=None, push=None, resume=False):
        seen_calls.append(
            {
                "iterations": iterations,
                "cfg_iterations": cfg.iterations,
                "push": push,
                "resume": resume,
            }
        )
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
            "--no-push",
            "--resume",
        ]
    )
    assert cmd_iterate(setup_args) == 0
    assert seen_calls == [
        {"iterations": 0, "cfg_iterations": 0, "push": False, "resume": True}
    ]

    # cmd_generate includes prompt_id, model, iteration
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
    assert rows[0]["model"]
    assert rows[0]["iteration"] == 0


def test_loop_reference_cap_rollback_guardrails_on_policy_dpo_locked_test_and_resume(
    tmp_path, monkeypatch
):
    # 1. Seed reference ratio cap prevents large seed sets from starving self rows
    seed_path = tmp_path / "seed.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    test_path = tmp_path / "test.jsonl"
    seed_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"s-{i}",
                    "prompt": f"Compute {i} + {i}.",
                    "reference": str(i + i),
                    "checks": {"type": "exact", "answer": str(i + i)},
                }
            )
            for i in range(1, 21)
        )
        + "\n"
    )
    eval_path.write_text(
        json.dumps(
            {
                "id": "e-1",
                "prompt": "What is 19 * 21?",
                "reference": "399",
                "checks": {"type": "exact", "answer": "399"},
            }
        )
        + "\n"
    )
    test_path.write_text(
        json.dumps(
            {
                "id": "t-1",
                "prompt": "What is 17 * 23?",
                "reference": "391",
                "checks": {"type": "exact", "answer": "391"},
            }
        )
        + "\n"
    )

    cfg = load_config("configs/rsi.yaml")
    cfg.workdir = str(tmp_path / "runs")
    cfg.run_name = "guardrail-test"
    cfg.data.seed = str(seed_path)
    cfg.data.eval = str(eval_path)
    cfg.data.test = str(test_path)
    cfg.data.probes = None
    cfg.data.max_reference_ratio = 0.25
    cfg.select.max_samples = 8
    cfg.train.backend = "transformers"

    loop = RSILoop(cfg)
    self_rows = [
        {
            "id": f"self-{i}",
            "prompt_id": f"p-{i}",
            "source": "self",
            "score": 9.0,
            "iteration": 1,
            "messages": [
                {"role": "user", "content": f"Self prompt {i}"},
                {"role": "assistant", "content": f"Self answer {i}"},
            ],
        }
        for i in range(10)
    ]
    assembled = loop._assemble_sft(self_rows, iteration=1)
    refs = [r for r in assembled if r.get("source") == "reference"]
    selfs = [r for r in assembled if r.get("source") == "self"]
    assert len(refs) == 2  # 25% of cap=8
    assert len(selfs) == 6

    # 2. Hard rollback guardrails trigger independently of raw quality
    loop.best_quality = 0.6
    loop.baseline_probe_refusal = 0.1
    assert loop._check_rollback(None, {}, {}) == (False, "quality_none")
    kept, reason = loop._check_rollback(
        0.8, {"judge": {"parse_rate": 0.3}, "distinct_2": 0.8}, {}
    )
    assert kept is False and "judge_parse_collapse" in str(reason)
    kept, reason = loop._check_rollback(
        0.8, {"judge": {"parse_rate": 1.0}, "distinct_2": 0.1}, {}
    )
    assert kept is False and "diversity_collapse" in str(reason)
    cfg.train.max_probe_refusal_increase = 0.05
    kept, reason = loop._check_rollback(
        0.8, {"judge": {"parse_rate": 1.0}, "distinct_2": 0.8}, {"refusal_rate": 0.25}
    )
    assert kept is False and "probe_refusal_regression" in str(reason)

    # 3. On-policy DPO, locked test evaluation, and --resume end-to-end
    cfg.iterations = 1
    cfg.tasks_per_iteration = 2
    cfg.generate.num_samples = 2
    cfg.propose.enabled = False
    cfg.select.pairwise_verify = False
    cfg.train.preference.enabled = True
    cfg.train.preference.on_policy = True
    cfg.train.preference.on_policy_tasks = 2
    cfg.train.max_probe_refusal_increase = None

    on_policy_models: list[str] = []

    class RunMockEngine:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def generate_messages(self, batch, **kwargs):
            outs: list[str] = []
            for idx, msgs in enumerate(batch):
                content = msgs[-1]["content"]
                if "CANDIDATE ANSWER:" in content:
                    ok = any(tok in content for tok in ("399", "391", "good"))
                    score = 5 if ok else 1
                    outs.append(
                        f'{{"scores": {{"correctness": {score}, "completeness": {score}, "directness": {score}, "no_hedging": {score}}}, "refused": false}}'
                    )
                elif "19 * 21" in content:
                    outs.append("399" if "iteration_" in self.model_name else "0")
                elif "17 * 23" in content:
                    outs.append("391")
                else:
                    if "/sft/" in self.model_name:
                        on_policy_models.append(self.model_name)
                    outs.append("good 2" if idx % 2 == 0 else "bad 999")
            return outs

        def close(self):
            pass

    def fake_sft(c, rows, output_dir, base_model=None):
        p = Path(output_dir) / "merged"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def fake_pref(c, pairs, model_path, output_dir):
        p = Path(output_dir) / "merged"
        p.mkdir(parents=True, exist_ok=True)
        return p

    monkeypatch.setattr("rsi.loop.make_engine", lambda c, m=None: RunMockEngine(m or c.base_model))
    monkeypatch.setattr("rsi.loop.train_sft", fake_sft)
    monkeypatch.setattr("rsi.loop.train_preference", fake_pref)

    run_dir = RSILoop(cfg).run()
    # On-policy DPO sampled from SFT model
    assert on_policy_models and all("/sft/" in m for m in on_policy_models)
    # Locked test evaluated once at the end
    locked = json.loads((run_dir / "locked_test.json").read_text())
    assert locked["eval"]["grounded"]["pass_rate"] == 1.0

    # Resume with iterations=2 continues from iteration_01 without re-running baseline or iter 1
    cfg.iterations = 2
    resumed = RSILoop(cfg, resume=True)
    resumed.run()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert [row["iteration"] for row in summary] == [0, 1, 2]


def test_cli_train_normalizes_seed_and_supports_preference_mode(tmp_path, monkeypatch):
    from rsi.cli import cmd_train

    parser = build_parser()
    seed_file = tmp_path / "seed.jsonl"
    seed_file.write_text(json.dumps({"id": "s1", "prompt": "2+2?", "reference": "4"}) + "\n")
    dpo_file = tmp_path / "dpo.jsonl"
    dpo_file.write_text(
        json.dumps({"prompt": "2+2?", "chosen": "4", "rejected": "5"}) + "\n"
    )

    seen: dict[str, object] = {}

    def fake_sft(cfg, rows, output, base_model=None):
        seen["sft_rows"] = rows
        return Path(output) / "merged"

    def fake_pref(cfg, pairs, model_path, output):
        seen["pref_pairs"] = pairs
        return Path(output) / "merged"

    monkeypatch.setattr("rsi.cli.train_sft", fake_sft)
    monkeypatch.setattr("rsi.cli.train_preference", fake_pref)

    sft_args = parser.parse_args(
        [
            "train",
            "--config",
            "configs/rsi.yaml",
            "--data",
            str(seed_file),
            "--output",
            str(tmp_path / "sft_out"),
        ]
    )
    assert cmd_train(sft_args) == 0
    assert seen["sft_rows"][0]["messages"][-1]["content"] == "4"

    pref_args = parser.parse_args(
        [
            "train",
            "--config",
            "configs/rsi.yaml",
            "--data",
            str(dpo_file),
            "--output",
            str(tmp_path / "pref_out"),
            "--preference",
        ]
    )
    assert cmd_train(pref_args) == 0
    assert seen["pref_pairs"][0]["chosen"] == "4"
