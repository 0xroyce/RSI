from __future__ import annotations

import json

import pytest

pytest.importorskip("transformers")

from rsi.engine import _config_source, is_mlx_checkpoint, load_auto_model


def test_config_source_resolves_adapter_base(tmp_path):
    adapter = tmp_path / "adapter_config.json"
    adapter.write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3.8-27B"}))
    assert _config_source(str(tmp_path)) == "Qwen/Qwen3.8-27B"


def test_is_mlx_checkpoint_by_key_layout(tmp_path):
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps({"weight_map": {"language_model.model.embed_tokens.weight": "a"}})
    )
    assert is_mlx_checkpoint(str(tmp_path)) is True

    index.write_text(
        json.dumps({"weight_map": {"model.language_model.embed_tokens.weight": "a"}})
    )
    assert is_mlx_checkpoint(str(tmp_path)) is False


def test_load_auto_model_uses_image_text_class(monkeypatch):
    import transformers

    sentinel = object()
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: type(
            "Cfg", (), {"architectures": ["Qwen3_5ForConditionalGeneration"]}
        )(),
    )
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText,
        "from_pretrained",
        lambda *args, **kwargs: sentinel,
    )
    assert load_auto_model("Qwen/Qwen3.8-27B", {}) is sentinel


def test_load_auto_model_uses_causal_class_for_text_models(monkeypatch):
    import transformers

    sentinel = object()
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: type(
            "Cfg", (), {"architectures": ["Qwen2ForCausalLM"]}
        )(),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda *args, **kwargs: sentinel,
    )
    assert load_auto_model("Qwen/Qwen2.5-7B-Instruct", {}) is sentinel


def test_load_auto_model_falls_back_when_multimodal_class_fails(monkeypatch):
    import transformers

    sentinel = object()

    def fail(*args, **kwargs):
        raise RuntimeError("no image-text class")

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: type(
            "Cfg", (), {"architectures": ["Qwen4MoeForConditionalGeneration"]}
        )(),
    )
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText, "from_pretrained", fail
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda *args, **kwargs: sentinel,
    )
    assert load_auto_model("Qwen/Qwen4-35B-A3B", {}) is sentinel


def test_hf_engine_generate_uses_no_special_tokens_and_respects_judge_limit():
    import torch
    from types import SimpleNamespace
    from rsi.config import load_config
    from rsi.engine import HFEngine

    cfg = load_config("configs/qwen3.8-27b.yaml")
    # train.max_seq_length is 2048 while judge.max_input_tokens is 4096
    assert cfg.train.max_seq_length == 2048
    assert cfg.judge.max_input_tokens == 4096

    recorded: dict[str, object] = {}

    class DummyTok:
        chat_template = None
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, prompts, **kwargs):
            recorded["tok_kwargs"] = kwargs
            return {"input_ids": torch.tensor([[10, 11]])}

        def batch_decode(self, tokens, skip_special_tokens=True):
            return ["ok"]

    class DummyModel:
        device = "cpu"
        generation_config = SimpleNamespace(eos_token_id=[2, 99])

        def generate(self, **kwargs):
            recorded["gen_kwargs"] = kwargs
            return torch.tensor([[10, 11, 12]])

    engine = HFEngine.__new__(HFEngine)
    engine.cfg = cfg
    engine.model_name = cfg.base_model
    engine.device = "cpu"
    engine.batch_size = 2
    engine.max_input_tokens = cfg.generate.max_input_tokens
    engine.tok = DummyTok()
    engine.model = DummyModel()

    out = engine.generate_messages(
        [[{"role": "user", "content": "hi"}]],
        max_new_tokens=512,
        temperature=0.0,
        max_input_tokens=cfg.judge.max_input_tokens,
    )
    assert out == ["ok"]
    assert recorded["tok_kwargs"]["add_special_tokens"] is False
    assert recorded["tok_kwargs"]["max_length"] == 4096
    assert recorded["gen_kwargs"]["eos_token_id"] == [2, 99]


def test_mlx_engine_vlm_explicit_zero_temp_and_text_sampler(monkeypatch):
    import sys
    import types
    from rsi.config import load_config
    from rsi.engine import MLXEngine

    cfg = load_config("configs/rsi.yaml")
    vlm_calls: list[dict] = []
    lm_calls: list[dict] = []

    fake_vlm = types.ModuleType("mlx_vlm")

    def fake_vlm_generate(model, processor, prompt, **kwargs):
        vlm_calls.append(kwargs)
        return types.SimpleNamespace(text="vlm-ok")

    fake_vlm.generate = fake_vlm_generate
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_vlm)

    fake_lm = types.ModuleType("mlx_lm")
    fake_sample_utils = types.ModuleType("mlx_lm.sample_utils")

    def fake_make_sampler(temp=0.0, top_p=1.0):
        return ("sampler", temp, top_p)

    def fake_lm_generate(model, tok, prompt, **kwargs):
        lm_calls.append(kwargs)
        return "lm-ok"

    fake_sample_utils.make_sampler = fake_make_sampler
    fake_lm.generate = fake_lm_generate
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_sample_utils)

    class SimpleTok:
        chat_template = None

        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))

        def decode(self, ids):
            return "x" * len(ids)

    vlm_engine = MLXEngine.__new__(MLXEngine)
    vlm_engine.cfg = cfg
    vlm_engine.is_vlm = True
    vlm_engine.model = object()
    vlm_engine.processor = object()
    vlm_engine.tok = SimpleTok()

    assert vlm_engine.generate_messages(
        [[{"role": "user", "content": "hi"}]],
        max_new_tokens=64,
        temperature=0.0,
    ) == ["vlm-ok"]
    assert vlm_calls[0]["temperature"] == 0.0

    text_engine = MLXEngine.__new__(MLXEngine)
    text_engine.cfg = cfg
    text_engine.is_vlm = False
    text_engine.model = object()
    text_engine.processor = None
    text_engine.tok = SimpleTok()

    assert text_engine.generate_messages(
        [[{"role": "user", "content": "hi"}]],
        max_new_tokens=64,
        temperature=0.8,
        top_p=0.95,
    ) == ["lm-ok"]
    assert "temp" not in lm_calls[0]
    assert lm_calls[0]["sampler"] == ("sampler", 0.8, 0.95)
