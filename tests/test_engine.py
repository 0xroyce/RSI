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


def test_middle_truncation_preserves_head_and_tail():
    from rsi.engine import _truncate_ids_middle

    ids = list(range(100))
    trimmed = _truncate_ids_middle(ids, 20)
    assert len(trimmed) == 20
    assert trimmed[:5] == [0, 1, 2, 3, 4]
    assert trimmed[-5:] == [95, 96, 97, 98, 99]
    assert _truncate_ids_middle(ids, 200) == ids


def test_vllm_engine_forces_top_p_one_when_greedy_and_mlx_truncates(monkeypatch):
    import sys
    import types
    from rsi.config import load_config
    from rsi.engine import MLXEngine, VLLMEngine

    cfg = load_config("configs/rsi.yaml")
    recorded_params: list[dict] = []

    fake_vllm = types.ModuleType("vllm")

    class FakeSamplingParams:
        def __init__(self, **kwargs):
            recorded_params.append(kwargs)

    fake_vllm.SamplingParams = FakeSamplingParams
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    class Tok:
        chat_template = None

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(range(len(text)))}

        def decode(self, ids, skip_special_tokens=False):
            return "x" * len(ids)

    class FakeLLM:
        def generate(self, inputs, params):
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="ok")])]

    vllm_eng = VLLMEngine.__new__(VLLMEngine)
    vllm_eng.cfg = cfg
    vllm_eng.max_input_tokens = 256
    vllm_eng.max_model_len = 512
    vllm_eng.tok = Tok()
    vllm_eng.llm = FakeLLM()

    assert vllm_eng.generate_messages(
        [[{"role": "user", "content": "hi"}]],
        max_new_tokens=64,
        temperature=0.0,
        top_p=0.9,
    ) == ["ok"]
    assert recorded_params[0]["temperature"] == 0.0
    assert recorded_params[0]["top_p"] == 1.0

    # MLXEngine respects default self.max_input_tokens even when max_input_tokens=None
    seen_mlx_prompts: list[str] = []
    fake_lm = types.ModuleType("mlx_lm")
    fake_sample = types.ModuleType("mlx_lm.sample_utils")
    fake_sample.make_sampler = lambda temp=0.0, top_p=1.0: ("s", temp, top_p)

    def fake_lm_gen(model, tok, prompt, **kwargs):
        seen_mlx_prompts.append(prompt)
        return "mlx-ok"

    fake_lm.generate = fake_lm_gen
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_sample)

    class CharTok:
        chat_template = None

        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(i) for i in ids)

    mlx_eng = MLXEngine.__new__(MLXEngine)
    mlx_eng.cfg = cfg
    mlx_eng.is_vlm = False
    mlx_eng.max_input_tokens = 80
    mlx_eng.model = object()
    mlx_eng.processor = None
    mlx_eng.tok = CharTok()
    assert mlx_eng.generate_messages(
        [[{"role": "user", "content": "A" * 200}]],
        max_new_tokens=16,
        temperature=0.0,
    ) == ["mlx-ok"]
    assert len(seen_mlx_prompts[0]) == 80


def test_is_mlx_checkpoint_detects_quantized_mlx_text_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization": {"group_size": 64, "bits": 4}})
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.self_attn.q_proj.scales": "a"}})
    )
    assert is_mlx_checkpoint(str(tmp_path)) is True
