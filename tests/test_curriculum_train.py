from __future__ import annotations

from types import SimpleNamespace

from rsi.config import load_config
from rsi.curriculum import propose_tasks
from rsi.train import resolve_masking_parts, response_token_fraction


class FakeEngine:
    def generate_messages(self, batch, **kwargs):
        text = (
            '{"prompt": "Write a function that adds two numbers.", "reference": null, "checks": null}\n'
            '{"prompt": "What is 12 * 12?", "reference": "144", "checks": {"type": "exact", "answer": "144"}}\n'
        )
        return [text for _ in batch]


class FakeJudge:
    def score_batch(self, items):
        return [SimpleNamespace(weighted=6.0) for _ in items]


class WordTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [0] * len(text.split())}


def test_resolve_masking_parts_by_family():
    cfg = load_config("configs/rsi.yaml")
    assert resolve_masking_parts("unsloth/Qwen2.5-7B-Instruct", cfg) == (
        "<|im_start|>user\n",
        "<|im_start|>assistant\n",
    )
    assert resolve_masking_parts("deepseek-ai/DeepSeek-V3", cfg) == (
        "<｜User｜>",
        "<｜Assistant｜>",
    )
    assert resolve_masking_parts("THUDM/glm-4-9b-chat", cfg) == (
        "<|user|>\n",
        "<|assistant|>\n",
    )


def test_response_token_fraction():
    tok = WordTokenizer()
    text = (
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello there<|im_end|>"
    )
    fraction = response_token_fraction(tok, text, "<|im_start|>assistant\n")
    assert fraction is not None
    assert 0 < fraction < 1


def test_propose_tasks_parses_and_filters():
    cfg = load_config("configs/rsi.yaml")
    cfg.propose.num_tasks = 4
    cfg.propose.difficulty_samples = 2
    cfg.propose.difficulty_filter = True
    tasks = propose_tasks(
        FakeEngine(),
        FakeJudge(),
        cfg,
        [],
        iteration=1,
        rng=__import__("random").Random(1),
    )
    assert len(tasks) == 2
    assert tasks[0]["source"] == "model-proposal"
    assert tasks[1]["checks"] == {"type": "exact", "answer": "144"}


def test_difficulty_scores_exact_mean_with_parse_failures():
    from rsi.curriculum import _difficulty_scores

    class StubEngine:
        def generate_messages(self, batch, **kwargs):
            return ["ans" for _ in batch]

    class StubJudge:
        def score_batch(self, items):
            # 3 samples for task 0: None, 6.0, 9.0 -> exact mean 7.5
            # 3 samples for task 1: 4.0, None, 8.0 -> exact mean 6.0
            vals = [None, 6.0, 9.0, 4.0, None, 8.0]
            return [SimpleNamespace(weighted=v) for v in vals]

    cfg = load_config("configs/rsi.yaml")
    cfg.propose.difficulty_samples = 3
    scores = _difficulty_scores(
        StubEngine(),
        StubJudge(),
        [{"prompt": "p1"}, {"prompt": "p2"}],
        cfg,
    )
    assert scores == [7.5, 6.0]


def test_propose_tasks_excludes_eval_leakage_verifies_checks_and_honors_empty_filter():
    class MixedProposalEngine:
        def generate_messages(self, batch, **kwargs):
            text = (
                '{"prompt": "What is 19 * 21? Answer with just the number.", "reference": "399", "checks": {"type": "exact", "answer": "399"}}\n'
                '{"prompt": "What is 2 + 2 in base 10?", "reference": "5", "checks": {"type": "exact", "answer": "4"}}\n'
                '{"prompt": "Explain photosynthesis in two sentences.", "reference": "Unverified model text.", "checks": null}\n'
            )
            return [text for _ in batch]

    class LowJudge:
        def score_batch(self, items):
            return [SimpleNamespace(weighted=1.0) for _ in items]

    cfg = load_config("configs/rsi.yaml")
    cfg.propose.difficulty_filter = False
    eval_tasks = [
        {"id": "eval-1", "prompt": "What is 19 * 21? Answer with just the number."}
    ]
    tasks = propose_tasks(
        MixedProposalEngine(),
        FakeJudge(),
        cfg,
        [],
        iteration=1,
        rng=__import__("random").Random(1),
        against_eval=eval_tasks,
    )
    assert len(tasks) == 2
    assert all("19 * 21" not in t["prompt"] for t in tasks)
    # Contradictory check + reference stripped
    assert tasks[0]["checks"] is None
    assert tasks[0]["reference"] is None
    # Unchecked unverified reference stripped
    assert tasks[1]["reference"] is None

    # When difficulty_filter rejects everything, return [] instead of bypassing filter
    cfg.propose.difficulty_filter = True
    filtered = propose_tasks(
        MixedProposalEngine(),
        LowJudge(),
        cfg,
        [],
        iteration=1,
        rng=__import__("random").Random(1),
        against_eval=eval_tasks,
    )
    assert filtered == []


def test_resolve_masking_parts_fallback_to_cfg_base_and_template():
    cfg = load_config("configs/rsi.yaml")
    # Local path without family name falls back to cfg.base_model (Qwen)
    assert resolve_masking_parts("runs/my-experiment/iteration_01/train/sft/merged", cfg) == (
        "<|im_start|>user\n",
        "<|im_start|>assistant\n",
    )
    # Unknown base_model falls back to tokenizer chat_template inspection
    cfg.base_model = "custom/local-model"
    tok = SimpleNamespace(chat_template="<|start_header_id|>user<|end_header_id|>\n\n")
    assert resolve_masking_parts("runs/exp/iter1", cfg, tok=tok) == (
        "<|start_header_id|>user<|end_header_id|>\n\n",
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
    )


def test_tokenize_with_mask_slow_tokenizer_and_echoed_response_part():
    from rsi.train import _tokenize_with_mask

    class SlowCharTokenizer:
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            if return_offsets_mapping:
                raise NotImplementedError("slow tokenizer")
            return {"input_ids": [ord(c) for c in text]}

    tok = SlowCharTokenizer()
    prefix = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    response = "Use `<|im_start|>assistant\n` as the header."
    full = prefix + response
    rows = _tokenize_with_mask(
        tok,
        [full],
        "<|im_start|>assistant\n",
        prompt_prefixes=[prefix],
    )
    assert len(rows) == 1
    labels = rows[0]["labels"]
    assert all(lbl == -100 for lbl in labels[: len(prefix)])
    assert labels[len(prefix) :] == [ord(c) for c in response]


def test_sft_training_args_sets_max_length_and_packing():
    import pytest

    pytest.importorskip("trl")
    from rsi.train import _sft_training_args

    cfg = load_config("configs/rsi.yaml")
    cfg.train.max_seq_length = 4096
    cfg.train.packing = True
    args = _sft_training_args(cfg, __import__("pathlib").Path("/tmp/rsi-test-sft"))
    length = getattr(args, "max_length", None) or getattr(args, "max_seq_length", None)
    assert length == 4096
    assert getattr(args, "packing", None) is True


def test_preference_dataset_passes_chat_template_kwargs_and_templateless():
    import pytest

    pytest.importorskip("datasets")
    from rsi.train import _preference_dataset

    pairs = [{"prompt": "2+2?", "chosen": "4", "rejected": "5"}]
    ds = _preference_dataset(
        pairs,
        None,
        enable_thinking=False,
        reasoning_effort="low",
        tok=SimpleNamespace(chat_template="<|im_start|>"),
    )
    row = ds[0]
    assert row["chat_template_kwargs"] == {
        "enable_thinking": False,
        "reasoning_effort": "low",
    }

    plain_ds = _preference_dataset(
        pairs,
        None,
        enable_thinking=False,
        tok=SimpleNamespace(chat_template=None),
    )
    assert isinstance(plain_ds[0]["prompt"], str)
    assert plain_ds[0]["chosen"] == "4"
