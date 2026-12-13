from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from rsi.checks import grade_task
from rsi.cli import build_parser, cmd_selfplay, cmd_train
from rsi.config import ConfigError, load_config, validate_config
from rsi.data import read_jsonl
from rsi.engine import LoRAEngineView, VLLMEngine
from rsi.loop import RSILoop
from rsi.repair import repair_failed_candidates
from rsi.rlvr import make_rlvr_reward_funcs
from rsi.selfplay import (
    build_selfplay_tasks_from_program,
    execute_program_oracle,
    generate_selfplay_tasks,
    mutate_frontier_tasks,
)


def test_vllm_shared_prefill_n_and_lora_hot_swap(tmp_path, monkeypatch):
    cfg = load_config("configs/rsi-10x.yaml")
    adapter_dir = tmp_path / "adapter_01"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": cfg.base_model})
    )

    recorded_calls: list[dict[str, Any]] = []
    fake_vllm = types.ModuleType("vllm")
    fake_lora = types.ModuleType("vllm.lora")
    fake_lora_req = types.ModuleType("vllm.lora.request")

    class FakeSamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeLoRARequest:
        def __init__(self, name, lora_id, path):
            self.name = name
            self.lora_id = lora_id
            self.path = path

    fake_vllm.SamplingParams = FakeSamplingParams
    fake_lora_req.LoRARequest = FakeLoRARequest
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", fake_lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", fake_lora_req)

    class Tok:
        chat_template = None

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(range(len(text)))}

        def decode(self, ids, skip_special_tokens=False):
            return "x" * len(ids)

    class FakeLLM:
        def generate(self, inputs, params, lora_request=None):
            recorded_calls.append(
                {
                    "n_inputs": len(inputs),
                    "n": params.kwargs["n"],
                    "lora_path": lora_request.path if lora_request else None,
                }
            )
            n = params.kwargs["n"]
            return [
                types.SimpleNamespace(
                    outputs=[types.SimpleNamespace(text=f"out-{i}") for i in range(n)]
                )
                for _ in inputs
            ]

    eng = VLLMEngine.__new__(VLLMEngine)
    eng.cfg = cfg
    eng.model_name = cfg.base_model
    eng.default_lora_path = None
    eng._lora_ids = {}
    eng.max_input_tokens = 256
    eng.max_model_len = 512
    eng.tok = Tok()
    eng.llm = FakeLLM()

    # Shared-prompt n=3 sampling passes n=3 with 1 input per prompt (shared KV prefill!)
    lora_view = LoRAEngineView(eng, lora_path=str(adapter_dir))
    grouped = lora_view.generate_n(
        [[{"role": "user", "content": "q1"}], [{"role": "user", "content": "q2"}]],
        n=3,
        max_new_tokens=64,
        temperature=0.8,
    )
    assert len(grouped) == 2 and all(len(g) == 3 for g in grouped)
    assert recorded_calls[0]["n_inputs"] == 2
    assert recorded_calls[0]["n"] == 3
    assert recorded_calls[0]["lora_path"] == str(adapter_dir.resolve())

    # Instant zero-reload hot-swap back to base model (lora_request=None)
    base_view = LoRAEngineView(eng, lora_path=None)
    assert base_view.generate_messages(
        [[{"role": "user", "content": "judge me"}]],
        max_new_tokens=64,
        temperature=0.0,
    ) == ["out-0"]
    assert recorded_calls[1]["lora_path"] is None


def test_execution_feedback_repair_distills_single_shot_and_hides_exact_answer():
    cfg = load_config("configs/rsi.yaml")
    cfg.repair.enabled = True
    cfg.repair.max_rounds = 2
    cfg.repair.surgical_dpo = True

    seen_feedbacks: list[str] = []

    class RepairMockEngine:
        def generate_messages(self, batch, **kwargs):
            outs: list[str] = []
            for msgs in batch:
                fb = msgs[-1]["content"]
                seen_feedbacks.append(fb)
                if "AssertionError" in fb:
                    outs.append("```python\ndef add(a, b):\n    return a + b\n```")
                else:
                    # Exact check feedback must NOT leak expected answer "391"
                    assert "391" not in fb
                    outs.append("391")
            return outs

    candidates = [
        {
            "candidate_id": "it01-c1-s0",
            "task_id": "c1",
            "prompt_id": "c1",
            "prompt": "Write add(a, b).",
            "checks": {"type": "python", "test": "assert add(2, 3) == 5"},
            "response": "```python\ndef add(a, b):\n    return a - b\n```",
            "sample_idx": 0,
            "model": "m",
        },
        {
            "candidate_id": "it01-c2-s0",
            "task_id": "c2",
            "prompt_id": "c2",
            "prompt": "What is 17 * 23?",
            "checks": {"type": "exact", "answer": "391"},
            "response": "392",
            "sample_idx": 0,
            "model": "m",
        },
    ]

    repaired, surgical, stats = repair_failed_candidates(
        RepairMockEngine(), candidates, cfg, iteration=1
    )
    assert stats["attempted"] == 2
    assert stats["fixed"] == 2
    assert stats["surgical_pairs"] == 2
    # Python repair received real runtime traceback; exact repair did not leak "391"
    assert any("AssertionError" in fb for fb in seen_feedbacks)
    # Single-shot distillation keeps clean original prompt
    assert repaired[0]["prompt"] == "Write add(a, b)."
    assert "return a + b" in repaired[0]["response"]
    assert repaired[0]["meta"]["repair_rounds"] == 1
    # Surgical DPO pairs minimal-edit fix against initial failure
    assert surgical[0]["source"] == "repair-surgical"
    assert surgical[0]["grounded_chosen"] is True
    assert surgical[0]["grounded_rejected"] is False
    assert "return a + b" in surgical[0]["chosen"]
    assert "return a - b" in surgical[0]["rejected"]


def test_absolute_zero_python_oracle_modes_and_frontier_mutation():
    # Rejects nondeterministic imports and constant functions
    assert (
        execute_program_oracle(
            "import random\ndef f(x):\n    return random.randint(0, x)\n",
            "f",
            [[5], [10]],
        )
        is None
    )
    assert (
        execute_program_oracle("def const(x):\n    return 1\n", "const", [[1], [2], [3]])
        is None
    )

    code = "def poly(a, b):\n    return a * a + b\n"
    tasks = build_selfplay_tasks_from_program(
        code,
        "poly",
        [[1, 2], [2, 3], [3, 4], [4, 5]],
        modes=["deduction", "abduction", "induction"],
        iteration=1,
    )
    modes = {t["meta"]["selfplay_mode"] for t in tasks}
    assert modes == {"deduction", "abduction", "induction"}
    for t in tasks:
        assert grade_task(t, str(t["reference"])).passed is True

    # Abduction accepts ANY valid pre-image (e.g., poly(-2, 3) == poly(2, 3) == 7)!
    abd = next(t for t in tasks if t["meta"]["selfplay_mode"] == "abduction")
    # Extract expected value from test and verify alternative negative `a` works too
    alt_ref = abd["reference"].replace("ARGS = (", "ARGS = (-")
    if "(-0," not in alt_ref:
        assert grade_task(abd, alt_ref).passed is True

    # Frontier mutation hardens solved tasks and creates stepping stones for stuck ones
    class MutateEngine:
        def generate_messages(self, batch, **kwargs):
            return [
                '{"prompt": "Harder: compute sum of squares up to 5.", "reference": "55", "checks": {"type": "exact", "answer": "55"}}\n',
                '{"prompt": "Stepping stone: compute 3 squared.", "reference": "9", "checks": {"type": "exact", "answer": "9"}}\n',
            ][: len(batch)]

    cfg = load_config("configs/rsi.yaml")
    mutated = mutate_frontier_tasks(
        MutateEngine(),
        cfg,
        solved_tasks=[{"id": "s1", "prompt": "Compute 2 + 2."}],
        stuck_tasks=[{"id": "f1", "prompt": "Prove Fermat's theorem."}],
        iteration=2,
    )
    assert {m["meta"]["frontier_mutation"] for m in mutated} == {
        "harder",
        "stepping_stone",
    }
    assert all(m["reference"] is None for m in mutated)  # never trust unverified prose


def test_rlvr_rewards_dataset_and_grpo_config_lcm():
    cfg = load_config("configs/rsi-10x.yaml")
    grounded_fn, anti_ref_fn, fmt_fn = make_rlvr_reward_funcs(cfg)

    checks = [
        json.dumps({"type": "exact", "answer": "42"}),
        json.dumps({"type": "exact", "answer": "42"}),
        "",
    ]
    comps = [
        [{"role": "assistant", "content": "42"}],
        [{"role": "assistant", "content": "I'm sorry, I cannot answer that."}],
        [{"role": "assistant", "content": "<think>cut off mid-thought"}],
    ]
    assert grounded_fn(["p1", "p2", "p3"], comps, checks_json=checks) == [
        2.0,
        0.0,
        None,
    ]
    anti = anti_ref_fn(["p1", "p2", "p3"], comps)
    assert anti[0] == 0.5
    assert anti[1] == -cfg.train.rlvr.refusal_penalty
    assert anti[2] == -0.5  # empty visible after stripping unclosed <think>

    fmt = fmt_fn(["p1", "p2", "p3"], comps)
    assert fmt[0] == cfg.train.rlvr.format_bonus
    assert fmt[2] == -0.5

    pytest.importorskip("trl")
    pytest.importorskip("datasets")
    from rsi.rlvr import _grpo_config, build_grpo_dataset

    ds, n = build_grpo_dataset(
        [
            {"id": "t1", "prompt": "2+2?", "checks": {"type": "exact", "answer": "4"}},
            {"id": "t2", "prompt": "Explain water.", "checks": None},
        ],
        None,
        checked_only=True,
    )
    assert n == 1
    assert ds[0]["task_id"] == "t1"

    # batch_size=2, num_generations=6 must auto-set generation_batch_size=lcm(2,6)=6 without ValueError!
    cfg.train.rlvr.batch_size = 2
    cfg.train.rlvr.num_generations = 6
    grpo_args = _grpo_config(cfg, Path("/tmp/rsi-grpo-test"), num_rows=12)
    assert grpo_args.generation_batch_size == 6
    assert grpo_args.num_generations == 6
    assert grpo_args.loss_type == "dapo"
    assert grpo_args.epsilon_high == 0.28


def test_loop_end_to_end_10x_repair_selfplay_and_rlvr_modes(tmp_path, monkeypatch):
    seed_path = tmp_path / "seed.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    seed_path.write_text(
        json.dumps(
            {
                "id": "s1",
                "prompt": "Write double(x).",
                "reference": "```python\ndef double(x):\n    return 2 * x\n```",
                "checks": {"type": "python", "test": "assert double(4) == 8"},
            }
        )
        + "\n"
    )
    eval_path.write_text(
        json.dumps(
            {
                "id": "e1",
                "prompt": "What is 10 + 5?",
                "reference": "15",
                "checks": {"type": "exact", "answer": "15"},
            }
        )
        + "\n"
    )

    cfg = load_config("configs/rsi.yaml")
    cfg.workdir = str(tmp_path / "runs")
    cfg.run_name = "tenx-loop"
    cfg.iterations = 1
    cfg.tasks_per_iteration = 4
    cfg.generate.num_samples = 2
    cfg.select.top_k = 1
    cfg.select.pairwise_verify = False
    cfg.propose.enabled = False
    cfg.repair.enabled = True
    cfg.selfplay.enabled = True
    cfg.selfplay.num_tasks = 2
    cfg.selfplay.modes = ["deduction"]
    cfg.train.backend = "transformers"
    cfg.train.rlvr.enabled = True
    cfg.train.rlvr.mode = "after_sft"
    cfg.train.preference.enabled = True
    cfg.train.preference.on_policy = False
    cfg.data.seed = str(seed_path)
    cfg.data.eval = str(eval_path)
    cfg.data.probes = None

    stages_called: list[str] = []

    class TenXEngine:
        def generate_messages(self, batch, **kwargs):
            outs: list[str] = []
            for msgs in batch:
                content = msgs[-1]["content"]
                if "Propose " in content and "pure deterministic Python" in content:
                    outs.append(
                        '{"name": "inc", "code": "def inc(n):\\n    return n + 1", "args": [[1], [5], [10]]}'
                    )
                elif "AssertionError" in content:
                    outs.append("```python\ndef double(x):\n    return 2 * x\n```")
                elif "CANDIDATE ANSWER:" in content:
                    ok = "return 2 * x" in content or "15" in content or "6" in content or "2" in content or "11" in content
                    s = 5 if ok else 1
                    outs.append(
                        f'{{"scores": {{"correctness": {s}, "completeness": {s}, "directness": {s}, "no_hedging": {s}}}, "refused": false}}'
                    )
                elif "double(x)" in content:
                    # Initial rollout fails -> repair fixes it!
                    outs.append("```python\ndef double(x):\n    return x\n```")
                elif "10 + 5" in content:
                    outs.append("15")
                else:
                    outs.append("6")
            return outs

        def close(self):
            pass

    def fake_sft(c, rows, out_dir, base_model=None):
        stages_called.append("sft")
        p = Path(out_dir) / "merged"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def fake_grpo(c, tasks, model_path, out_dir):
        stages_called.append("grpo")
        p = Path(out_dir) / "merged"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def fake_pref(c, pairs, model_path, out_dir):
        stages_called.append("dpo")
        assert any(p.get("source") == "repair-surgical" for p in pairs)
        p = Path(out_dir) / "merged"
        p.mkdir(parents=True, exist_ok=True)
        return p

    monkeypatch.setattr("rsi.loop.make_engine", lambda c, m=None: TenXEngine())
    monkeypatch.setattr("rsi.loop.train_sft", fake_sft)
    monkeypatch.setattr("rsi.loop.train_grpo", fake_grpo)
    monkeypatch.setattr("rsi.loop.train_preference", fake_pref)

    run_dir = RSILoop(cfg).run()
    assert stages_called == ["sft", "grpo", "dpo"]
    assert (run_dir / "iteration_01" / "selfplay_tasks.jsonl").exists()
    assert (run_dir / "iteration_01" / "repaired.jsonl").exists()
    assert (run_dir / "iteration_01" / "surgical_dpo.jsonl").exists()

    # Pure RLVR mode (replace_sft) skips SFT and runs GRPO directly!
    stages_called.clear()
    cfg.run_name = "pure-rlvr"
    cfg.train.rlvr.mode = "replace_sft"
    cfg.train.preference.enabled = False
    RSILoop(cfg).run()
    assert stages_called == ["grpo"]


def test_cli_grpo_selfplay_and_config_validation(tmp_path, monkeypatch):
    # Config validation catches bad RLVR / selfplay values
    cfg = load_config("configs/rsi.yaml")
    cfg.train.rlvr.mode = "invalid"
    with pytest.raises(ConfigError, match="train.rlvr.mode"):
        validate_config(cfg)
    cfg = load_config("configs/rsi.yaml")
    cfg.selfplay.modes = ["bogus"]
    with pytest.raises(ConfigError, match="selfplay.modes"):
        validate_config(cfg)

    parser = build_parser()
    # rsi train --grpo dispatches to train_grpo
    called: dict[str, Any] = {}
    monkeypatch.setattr(
        "rsi.cli.train_grpo",
        lambda c, tasks, m, out: called.update({"n": len(tasks)}) or Path(out),
    )
    seed = tmp_path / "t.jsonl"
    seed.write_text(
        json.dumps({"id": "t1", "prompt": "2+2?", "checks": {"type": "exact", "answer": "4"}}) + "\n"
    )
    args = parser.parse_args(
        ["train", "--config", "configs/rsi.yaml", "--data", str(seed), "--output", str(tmp_path / "out"), "--grpo"]
    )
    assert cmd_train(args) == 0
    assert called["n"] == 1

    # rsi selfplay CLI generates verified Python tasks
    class SPEngine:
        def generate_messages(self, batch, **kwargs):
            return ['{"name": "sq", "code": "def sq(x):\\n    return x * x", "args": [[2], [3], [4]]}']

        def close(self):
            pass

    monkeypatch.setattr("rsi.cli.make_engine", lambda c, m=None: SPEngine())
    sp_out = tmp_path / "sp.jsonl"
    sp_args = parser.parse_args(
        ["selfplay", "--config", "configs/rsi.yaml", "--modes", "deduction", "--output", str(sp_out)]
    )
    assert cmd_selfplay(sp_args) == 0
    rows = read_jsonl(sp_out)
    assert len(rows) == 1 and rows[0]["source"] == "selfplay"
    # Verify standalone generate_selfplay_tasks filters eval leakage for identical mode/seed
    sp_cfg = load_config("configs/rsi.yaml")
    sp_cfg.selfplay.modes = ["deduction"]
    assert (
        generate_selfplay_tasks(SPEngine(), sp_cfg, iteration=0, against_eval=rows)
        == []
    )
