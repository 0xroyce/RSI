from __future__ import annotations

import gc
import inspect
import json
import logging
import math
import sys
import time
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any

from .config import RSIConfig
from .data import render_chat
from .engine import is_prequantized, load_auto_model

log = logging.getLogger(__name__)

_UNSLOTH_STATE: bool | None = None


def unsloth_available() -> bool:
    global _UNSLOTH_STATE
    if _UNSLOTH_STATE is None:
        try:
            import unsloth  # noqa: F401

            _UNSLOTH_STATE = True
        except Exception as exc:  # pragma: no cover - environment dependent
            log.info("Unsloth unavailable (%s); using transformers fallback", exc)
            _UNSLOTH_STATE = False
    return _UNSLOTH_STATE


def resolve_backend(cfg: RSIConfig) -> str:
    if cfg.train.backend == "transformers":
        return "transformers"
    if cfg.train.backend == "unsloth":
        if not unsloth_available():
            raise RuntimeError(
                "train.backend=unsloth but Unsloth could not be imported"
            )
        return "unsloth"
    return "unsloth" if unsloth_available() else "transformers"


def _infer_masking_from_name(name: str) -> tuple[str, str] | None:
    lowered = name.lower()
    if "deepseek" in lowered:
        return "<｜User｜>", "<｜Assistant｜>"
    if "glm" in lowered or "chatglm" in lowered:
        return "<|user|>\n", "<|assistant|>\n"
    if "qwen" in lowered:
        return "<|im_start|>user\n", "<|im_start|>assistant\n"
    if "llama-3" in lowered or "llama3" in lowered:
        return (
            "<|start_header_id|>user<|end_header_id|>\n\n",
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
        )
    return None


def _infer_masking_from_template(tok: Any) -> tuple[str, str] | None:
    template = getattr(tok, "chat_template", None)
    if not isinstance(template, str):
        return None
    if "<|im_start|>" in template:
        return "<|im_start|>user\n", "<|im_start|>assistant\n"
    if "<｜Assistant｜>" in template or "<｜User｜>" in template:
        return "<｜User｜>", "<｜Assistant｜>"
    if "<|assistant|>" in template and "<|user|>" in template:
        return "<|user|>\n", "<|assistant|>\n"
    if "<|start_header_id|>" in template and "<|end_header_id|>" in template:
        return (
            "<|start_header_id|>user<|end_header_id|>\n\n",
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
        )
    return None


def resolve_masking_parts(
    model_name: str, cfg: RSIConfig, tok: Any | None = None
) -> tuple[str, str]:
    if cfg.train.instruction_part and cfg.train.response_part:
        return cfg.train.instruction_part, cfg.train.response_part
    inferred = (
        _infer_masking_from_name(model_name)
        or _infer_masking_from_name(cfg.base_model)
        or (_infer_masking_from_template(tok) if tok is not None else None)
    )
    if inferred is None:
        raise ValueError(
            f"Cannot infer masking parts for {model_name!r}; set "
            "train.instruction_part and train.response_part explicitly"
        )
    instruction, response = inferred
    return (
        cfg.train.instruction_part or instruction,
        cfg.train.response_part or response,
    )


def _clear_device_cache() -> None:
    gc.collect()
    if "torch" in sys.modules:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available() and hasattr(torch, "mps"):
                torch.mps.empty_cache()
        except Exception:
            pass
    if "mlx.core" in sys.modules:
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _precision_flags() -> tuple[bool, bool]:
    import torch

    device = _device()
    if device == "cuda":
        bf16 = torch.cuda.is_bf16_supported()
        return bf16, not bf16
    if device == "mps":
        return False, True
    return False, False


def _dtype_for_device() -> Any:
    import torch

    device = _device()
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


def _effective_warmup_steps(
    *,
    num_rows: int,
    batch_size: int,
    grad_accum: int,
    epochs: float,
    max_steps: int,
    warmup_steps: int,
    warmup_ratio: float,
) -> tuple[int, int]:
    """Compute (estimated_total_steps, effective_warmup_steps) so tiny runs still decay."""
    eff_batch = max(1, int(batch_size) * int(grad_accum))
    steps_per_epoch = max(1, math.ceil(max(1, num_rows) / eff_batch))
    est_steps = (
        int(max_steps)
        if max_steps > 0
        else max(1, math.ceil(steps_per_epoch * float(epochs)))
    )
    if est_steps <= 1:
        return est_steps, 0
    cap = max(1, est_steps // 4)
    if warmup_steps > 0:
        return est_steps, min(int(warmup_steps), cap)
    if warmup_ratio > 0:
        return est_steps, min(max(1, math.ceil(est_steps * float(warmup_ratio))), cap)
    return est_steps, 0


def _extract_train_telemetry(train_result: Any, trainer: Any) -> dict[str, Any]:
    telemetry: dict[str, Any] = {}
    if train_result is not None:
        if hasattr(train_result, "global_step"):
            telemetry["global_step"] = int(train_result.global_step)
        if hasattr(train_result, "training_loss") and train_result.training_loss is not None:
            loss = float(train_result.training_loss)
            if math.isfinite(loss):
                telemetry["train_loss"] = round(loss, 5)
        metrics = getattr(train_result, "metrics", None)
        if isinstance(metrics, dict):
            for key in ("train_loss", "train_samples_per_second", "epoch"):
                val = metrics.get(key)
                if isinstance(val, (int, float)) and math.isfinite(val):
                    telemetry[key] = round(float(val), 5)
    state = getattr(trainer, "state", None)
    history = getattr(state, "log_history", None)
    if isinstance(history, list) and history:
        grad_norms = [
            float(h["grad_norm"])
            for h in history
            if isinstance(h.get("grad_norm"), (int, float))
            and math.isfinite(float(h["grad_norm"]))
        ]
        if grad_norms:
            telemetry["grad_norm_mean"] = round(sum(grad_norms) / len(grad_norms), 4)
        for key in (
            "rewards/margins",
            "rewards/accuracies",
            "logps/chosen",
            "logps/rejected",
        ):
            vals = [
                float(h[key])
                for h in history
                if isinstance(h.get(key), (int, float))
                and math.isfinite(float(h[key]))
            ]
            if vals:
                telemetry[key] = round(vals[-1], 4)
    return telemetry


def response_token_fraction(
    tok: Any,
    text: str,
    response_part: str,
    prompt_prefix: str | None = None,
) -> float | None:
    if prompt_prefix and text.startswith(prompt_prefix):
        boundary = len(prompt_prefix)
    else:
        index = text.rfind(response_part)
        if index < 0:
            return None
        boundary = index + len(response_part)
    full = len(tok(text, add_special_tokens=False)["input_ids"])
    prefix = len(tok(text[:boundary], add_special_tokens=False)["input_ids"])
    if full == 0:
        return None
    return max(0.0, 1.0 - prefix / full)


def _prepare_sft_texts_and_prefixes(
    cfg: RSIConfig,
    rows: list[dict[str, Any]],
    tok: Any,
    response_part: str,
) -> tuple[list[str], list[str | None], dict[str, Any]]:
    texts: list[str] = []
    prefixes: list[str | None] = []
    fractions: list[float] = []
    dropped = 0
    for row in rows:
        messages = row["messages"]
        text = render_chat(
            tok,
            messages,
            add_generation_prompt=False,
            enable_thinking=cfg.chat.enable_thinking,
            reasoning_effort=cfg.chat.reasoning_effort,
        )
        token_count = len(tok(text, add_special_tokens=False)["input_ids"])
        if token_count > cfg.train.max_seq_length:
            dropped += 1
            continue
        prefix: str | None = None
        if len(messages) >= 2 and messages[-1].get("role") == "assistant":
            cand_prefix = render_chat(
                tok,
                messages[:-1],
                add_generation_prompt=True,
                enable_thinking=cfg.chat.enable_thinking,
                reasoning_effort=cfg.chat.reasoning_effort,
            )
            if text.startswith(cand_prefix):
                prefix = cand_prefix
        texts.append(text)
        prefixes.append(prefix)
        fraction = response_token_fraction(
            tok, text, response_part, prompt_prefix=prefix
        )
        if fraction is not None:
            fractions.append(fraction)

    if not texts:
        raise RuntimeError(
            "No SFT samples fit train.max_seq_length; raise it or filter the dataset"
        )
    mean_fraction = sum(fractions) / len(fractions) if fractions else 0.0
    stats = {
        "rows_in": len(rows),
        "rows_kept": len(texts),
        "rows_dropped_too_long": dropped,
        "mean_response_token_fraction": round(mean_fraction, 4),
    }
    if not fractions:
        raise RuntimeError(
            f"Could not find response_part={response_part!r} in rendered samples; "
            "check the model family and chat template"
        )
    if mean_fraction < 0.02:
        raise RuntimeError(
            "Response mask is nearly empty. Likely a wrong instruction_part/response_part. "
            f"Measured mean fraction: {mean_fraction:.3f}"
        )
    if mean_fraction > 0.98:
        raise RuntimeError(
            "Response mask covers almost the whole sequence. Likely a wrong response_part. "
            f"Measured mean fraction: {mean_fraction:.3f}"
        )
    if not (cfg.train.mask_min <= mean_fraction <= cfg.train.mask_max):
        log.warning(
            "mean response token fraction %.3f is outside configured range [%.2f, %.2f]",
            mean_fraction,
            cfg.train.mask_min,
            cfg.train.mask_max,
        )
    return texts, prefixes, stats


def prepare_sft_texts(
    cfg: RSIConfig,
    rows: list[dict[str, Any]],
    tok: Any,
    response_part: str,
) -> tuple[list[str], dict[str, Any]]:
    texts, _prefixes, stats = _prepare_sft_texts_and_prefixes(
        cfg, rows, tok, response_part
    )
    return texts, stats


def _make_sft_trainer(
    sft_trainer_cls: Any,
    *,
    model: Any,
    tok: Any,
    dataset: Any,
    args: Any,
    cfg: RSIConfig,
) -> Any:
    params = inspect.signature(sft_trainer_cls.__init__).parameters
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    args_has_sft_fields = any(
        hasattr(args, attr) for attr in ("max_length", "max_seq_length", "packing")
    )
    kwargs: dict[str, Any] = {"model": model, "train_dataset": dataset, "args": args}
    if "processing_class" in params:
        kwargs["processing_class"] = tok
    elif "tokenizer" in params:
        kwargs["tokenizer"] = tok
    elif accepts_kwargs:
        kwargs["processing_class"] = tok
    if "dataset_text_field" in params or (accepts_kwargs and not args_has_sft_fields):
        kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in params:
        kwargs["max_seq_length"] = cfg.train.max_seq_length
    elif "max_length" in params:
        kwargs["max_length"] = cfg.train.max_seq_length
    elif accepts_kwargs and not args_has_sft_fields:
        kwargs["max_seq_length"] = cfg.train.max_seq_length
    if "packing" in params or (accepts_kwargs and not args_has_sft_fields):
        kwargs["packing"] = cfg.train.packing
    try:
        return sft_trainer_cls(**kwargs)
    except TypeError:
        for key in ("max_seq_length", "max_length", "dataset_text_field", "packing"):
            kwargs.pop(key, None)
        try:
            return sft_trainer_cls(**kwargs)
        except TypeError:
            if "processing_class" in kwargs:
                kwargs["tokenizer"] = kwargs.pop("processing_class")
            return sft_trainer_cls(**kwargs)


def _base_training_kwargs(
    cfg: RSIConfig,
    output_dir: Path,
    *,
    num_rows: int = 0,
    for_fallback: bool = False,
) -> dict[str, Any]:
    from transformers import TrainingArguments

    bf16, fp16 = _precision_flags()
    device = _device()
    optim = "adamw_8bit" if device == "cuda" else "adamw_torch"
    if optim == "adamw_8bit":
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            optim = "adamw_torch"
    _est, warmup = _effective_warmup_steps(
        num_rows=max(1, num_rows),
        batch_size=cfg.train.batch_size,
        grad_accum=cfg.train.grad_accum,
        epochs=cfg.train.epochs,
        max_steps=cfg.train.max_steps,
        warmup_steps=cfg.train.warmup_steps,
        warmup_ratio=cfg.train.warmup_ratio,
    )
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": cfg.train.batch_size,
        "gradient_accumulation_steps": cfg.train.grad_accum,
        "num_train_epochs": cfg.train.epochs,
        "learning_rate": cfg.train.lr,
        "lr_scheduler_type": "linear",
        "warmup_steps": warmup,
        "weight_decay": cfg.train.weight_decay,
        "logging_steps": 10,
        "save_strategy": "no",
        "report_to": "none",
        "seed": cfg.train.seed,
        "data_seed": cfg.train.seed,
        "bf16": bf16,
        "fp16": fp16,
        "optim": optim,
    }
    if cfg.train.max_steps > 0:
        kwargs["max_steps"] = int(cfg.train.max_steps)
    if for_fallback:
        kwargs["remove_unused_columns"] = False
        training_params = inspect.signature(TrainingArguments.__init__).parameters
        if "activation_checkpointing" in training_params:
            kwargs["activation_checkpointing"] = True
        else:
            kwargs["gradient_checkpointing"] = True
        kwargs["dataloader_pin_memory"] = device == "cuda"
    return kwargs


def _training_args(
    cfg: RSIConfig,
    output_dir: Path,
    *,
    num_rows: int = 0,
    for_fallback: bool = False,
) -> Any:
    from transformers import TrainingArguments

    return TrainingArguments(
        **_base_training_kwargs(
            cfg, output_dir, num_rows=num_rows, for_fallback=for_fallback
        )
    )


def _sft_training_args(
    cfg: RSIConfig, output_dir: Path, *, num_rows: int = 0
) -> Any:
    """Build SFTConfig so TRL 1.x and Unsloth MLX both respect max_seq_length and packing."""
    kwargs = _base_training_kwargs(
        cfg, output_dir, num_rows=num_rows, for_fallback=False
    )
    try:
        from trl import SFTConfig
    except ImportError:
        return _training_args(cfg, output_dir, num_rows=num_rows, for_fallback=False)

    accepted: set[str] = set()
    params = inspect.signature(SFTConfig.__init__).parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    accepted.update(params)
    if is_dataclass(SFTConfig):
        accepted.update(f.name for f in dataclass_fields(SFTConfig))

    extras: dict[str, Any] = {
        "dataset_text_field": "text",
        "packing": cfg.train.packing,
    }
    if "max_length" in accepted:
        extras["max_length"] = cfg.train.max_seq_length
    if "max_seq_length" in accepted:
        extras["max_seq_length"] = cfg.train.max_seq_length
    if not ("max_length" in accepted or "max_seq_length" in accepted):
        extras["max_length"] = cfg.train.max_seq_length

    merged = {**kwargs, **extras}
    if not accepts_var_kw:
        merged = {k: v for k, v in merged.items() if k in accepted}
    try:
        return SFTConfig(**merged)
    except (TypeError, NotImplementedError):
        return _training_args(cfg, output_dir, num_rows=num_rows, for_fallback=False)


def _ensure_unsloth_peft(model: Any, cfg: RSIConfig) -> Any:
    """Attach LoRA via Unsloth only if the checkpoint is not already a PEFT model."""
    if hasattr(model, "peft_config") and getattr(model, "peft_config", None):
        return model
    from unsloth import FastLanguageModel

    return FastLanguageModel.get_peft_model(
        model,
        r=cfg.train.r,
        lora_alpha=cfg.train.alpha,
        lora_dropout=cfg.train.dropout,
        bias="none",
        use_rslora=cfg.train.use_rslora,
        target_modules=cfg.train.target_modules,
        use_gradient_checkpointing="unsloth",
        random_state=cfg.train.seed,
    )


def _save_peft_model(
    model: Any,
    tok: Any,
    output_dir: Path,
    cfg: RSIConfig,
    *,
    is_quantized: bool = False,
) -> Path:
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    if not cfg.train.merge:
        return adapter_dir
    merged_dir = output_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained_merged"):
        model.save_pretrained_merged(
            str(merged_dir),
            tok,
            save_method=cfg.train.merge_method,
        )
        return merged_dir
    if is_quantized or getattr(model, "is_loaded_in_4bit", False):
        log.warning(
            "Skipping merge_and_unload on 4-bit quantized model without Unsloth; "
            "returning adapter at %s",
            adapter_dir,
        )
        return adapter_dir
    merged = model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))
    return merged_dir


def _train_sft_unsloth(
    cfg: RSIConfig,
    texts: list[str],
    output_dir: Path,
    base_model: str,
) -> tuple[Path, dict[str, Any]]:
    from datasets import Dataset
    from trl import SFTTrainer
    from unsloth import FastLanguageModel

    try:
        from unsloth import train_on_responses_only
    except ImportError:  # pragma: no cover - version drift
        from unsloth.chat_templates import train_on_responses_only

    def load(load_in_4bit: bool) -> tuple[Any, Any]:
        return FastLanguageModel.from_pretrained(
            model_name=base_model,
            max_seq_length=cfg.train.max_seq_length,
            load_in_4bit=load_in_4bit,
            dtype=None,
            trust_remote_code=cfg.generate.trust_remote_code,
        )

    try:
        model, tok = load(cfg.train.load_in_4bit)
    except Exception as exc:
        if not cfg.train.load_in_4bit:
            raise
        log.warning("4-bit Unsloth load failed (%s); retrying in 16-bit", exc)
        model, tok = load(False)

    instruction_part, response_part = resolve_masking_parts(base_model, cfg, tok=tok)
    model = _ensure_unsloth_peft(model, cfg)

    dataset = Dataset.from_list([{"text": text} for text in texts])
    args = _sft_training_args(cfg, output_dir / "hf", num_rows=len(texts))
    trainer = _make_sft_trainer(
        SFTTrainer,
        model=model,
        tok=tok,
        dataset=dataset,
        args=args,
        cfg=cfg,
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part=instruction_part,
        response_part=response_part,
    )
    train_result = trainer.train()
    telemetry = _extract_train_telemetry(train_result, trainer)
    path = _save_peft_model(model, tok, output_dir, cfg)
    del trainer, model
    _clear_device_cache()
    return path, telemetry


class _CausalCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(feature["input_ids"]) for feature in features)
        input_ids, attention, labels = [], [], []
        for feature in features:
            pad = max_len - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * pad)
            attention.append([1] * len(feature["input_ids"]) + [0] * pad)
            labels.append(feature["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _tokenize_with_mask(
    tok: Any,
    texts: list[str],
    response_part: str,
    prompt_prefixes: list[str | None] | None = None,
) -> list[dict[str, list[int]]]:
    rows: list[dict[str, list[int]]] = []
    prefixes = prompt_prefixes or [None] * len(texts)
    for text, prefix in zip(texts, prefixes):
        if prefix and text.startswith(prefix):
            char_boundary = len(prefix)
        else:
            boundary = text.rfind(response_part)
            if boundary < 0:
                raise RuntimeError(
                    f"response_part {response_part!r} not found in sample"
                )
            char_boundary = boundary + len(response_part)

        try:
            encoded = tok(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            input_ids = encoded["input_ids"]
            offsets = encoded["offset_mapping"]
            labels = list(input_ids)
            for index, (_start, end) in enumerate(offsets):
                if end <= char_boundary:
                    labels[index] = -100
        except (NotImplementedError, TypeError, KeyError):
            input_ids = tok(text, add_special_tokens=False)["input_ids"]
            prefix_ids = tok(text[:char_boundary], add_special_tokens=False)[
                "input_ids"
            ]
            mask_len = min(len(prefix_ids), len(input_ids))
            labels = [-100] * mask_len + list(input_ids[mask_len:])
        rows.append({"input_ids": input_ids, "labels": labels})
    return rows


def _resolve_adapter_base(model_path: str | Path) -> tuple[str, Path | None]:
    path = Path(model_path)
    if (path / "adapter_config.json").exists() and not (path / "config.json").exists():
        try:
            adapter_cfg = json.loads((path / "adapter_config.json").read_text())
            return str(adapter_cfg["base_model_name_or_path"]), path
        except (KeyError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Cannot resolve base model from {path}/adapter_config.json"
            ) from exc
    return str(model_path), None


def _bnb_compute_dtype() -> Any:
    import torch

    dtype = _dtype_for_device()
    return dtype if dtype in (torch.bfloat16, torch.float16) else torch.float16


def _train_sft_transformers(
    cfg: RSIConfig,
    texts: list[str],
    output_dir: Path,
    base_model: str,
    *,
    prompt_prefixes: list[str | None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    from datasets import Dataset
    from peft import (
        LoraConfig,
        PeftModel,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from transformers import AutoTokenizer, BitsAndBytesConfig, Trainer

    load_path, adapter_path = _resolve_adapter_base(base_model)
    tok = AutoTokenizer.from_pretrained(
        load_path, trust_remote_code=cfg.generate.trust_remote_code
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _, response_part = resolve_masking_parts(base_model, cfg, tok=tok)

    device = _device()
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": cfg.generate.trust_remote_code,
    }
    prequantized = is_prequantized(
        load_path, trust_remote_code=cfg.generate.trust_remote_code
    )
    use_4bit = cfg.train.load_in_4bit or prequantized
    if prequantized:
        load_kwargs["device_map"] = "auto" if device == "cuda" else {"": device}
    elif use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=_bnb_compute_dtype(),
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto" if device == "cuda" else {"": device}
    else:
        load_kwargs["torch_dtype"] = _dtype_for_device()
    try:
        model = load_auto_model(
            load_path,
            load_kwargs,
            trust_remote_code=cfg.generate.trust_remote_code,
        )
    except Exception as exc:
        if not use_4bit or prequantized:
            raise
        log.warning("4-bit training load failed (%s); retrying in 16-bit", exc)
        use_4bit = False
        load_kwargs.pop("quantization_config", None)
        load_kwargs.pop("device_map", None)
        load_kwargs["torch_dtype"] = _dtype_for_device()
        model = load_auto_model(
            load_path,
            load_kwargs,
            trust_remote_code=cfg.generate.trust_remote_code,
        )
    if "device_map" not in load_kwargs:
        model.to(device)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    if adapter_path is not None and use_4bit:
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
    else:
        if adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(adapter_path))
            model = model.merge_and_unload()

        lora = LoraConfig(
            r=cfg.train.r,
            lora_alpha=cfg.train.alpha,
            lora_dropout=cfg.train.dropout,
            bias="none",
            target_modules=cfg.train.target_modules,
            use_rslora=cfg.train.use_rslora,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    model.config.use_cache = False

    tokenized = _tokenize_with_mask(
        tok, texts, response_part, prompt_prefixes=prompt_prefixes
    )
    dataset = Dataset.from_list(tokenized)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    args = _training_args(
        cfg, output_dir / "hf", num_rows=len(tokenized), for_fallback=True
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=_CausalCollator(pad_id),
    )
    train_result = trainer.train()
    telemetry = _extract_train_telemetry(train_result, trainer)

    path = _save_peft_model(model, tok, output_dir, cfg, is_quantized=use_4bit)
    del trainer, model
    _clear_device_cache()
    return path, telemetry


def train_sft(
    cfg: RSIConfig,
    rows: list[dict[str, Any]],
    output_dir: str | Path,
    base_model: str | None = None,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_model = base_model or cfg.base_model
    backend = resolve_backend(cfg)

    from transformers import AutoTokenizer

    tok_source, _ = _resolve_adapter_base(base_model)
    tok = AutoTokenizer.from_pretrained(
        tok_source, trust_remote_code=cfg.generate.trust_remote_code
    )
    instruction_part, response_part = resolve_masking_parts(base_model, cfg, tok=tok)
    texts, prefixes, stats = _prepare_sft_texts_and_prefixes(
        cfg, rows, tok, response_part
    )
    est_steps, eff_warmup = _effective_warmup_steps(
        num_rows=len(texts),
        batch_size=cfg.train.batch_size,
        grad_accum=cfg.train.grad_accum,
        epochs=cfg.train.epochs,
        max_steps=cfg.train.max_steps,
        warmup_steps=cfg.train.warmup_steps,
        warmup_ratio=cfg.train.warmup_ratio,
    )
    stats.update(
        {
            "backend": backend,
            "base_model": base_model,
            "instruction_part": instruction_part,
            "response_part": response_part,
            "lora_r": cfg.train.r,
            "lora_alpha": cfg.train.alpha,
            "use_rslora": cfg.train.use_rslora,
            "learning_rate": cfg.train.lr,
            "epochs": cfg.train.epochs,
            "max_seq_length": cfg.train.max_seq_length,
            "estimated_steps": est_steps,
            "effective_warmup_steps": eff_warmup,
        }
    )
    log.info(
        "SFT: %d/%d rows kept, mean response fraction %.3f, est_steps=%d, warmup=%d, backend=%s",
        stats["rows_kept"],
        stats["rows_in"],
        stats["mean_response_token_fraction"],
        est_steps,
        eff_warmup,
        backend,
    )
    started = time.time()
    if backend == "unsloth":
        path, telemetry = _train_sft_unsloth(cfg, texts, output_dir, base_model)
    else:
        path, telemetry = _train_sft_transformers(
            cfg, texts, output_dir, base_model, prompt_prefixes=prefixes
        )
    stats.update(telemetry)
    stats["seconds"] = round(time.time() - started, 1)
    stats["output"] = str(path)
    (output_dir / "training_meta.json").write_text(json.dumps(stats, indent=2))
    return path


def _preference_config(
    cfg: RSIConfig,
    output_dir: Path,
    method: str,
    *,
    num_pairs: int = 0,
    for_fallback: bool = False,
) -> Any:
    from trl import DPOConfig

    try:
        from trl import ORPOConfig
    except ImportError:  # TRL 1.x removed ORPO
        ORPOConfig = DPOConfig
    cls = DPOConfig if method == "dpo" else ORPOConfig
    bf16, fp16 = _precision_flags()
    device = _device()
    optim = "adamw_8bit" if device == "cuda" else "adamw_torch"
    if optim == "adamw_8bit":
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            optim = "adamw_torch"
    _est, warmup = _effective_warmup_steps(
        num_rows=max(1, num_pairs),
        batch_size=cfg.train.preference.batch_size,
        grad_accum=cfg.train.preference.grad_accum,
        epochs=cfg.train.preference.epochs,
        max_steps=-1,
        warmup_steps=0,
        warmup_ratio=cfg.train.warmup_ratio,
    )
    values: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": cfg.train.preference.batch_size,
        "gradient_accumulation_steps": cfg.train.preference.grad_accum,
        "num_train_epochs": cfg.train.preference.epochs,
        "learning_rate": cfg.train.preference.lr,
        "lr_scheduler_type": "linear",
        "warmup_steps": warmup,
        "weight_decay": cfg.train.weight_decay,
        "beta": cfg.train.preference.beta,
        "max_length": cfg.train.preference.max_length,
        "max_prompt_length": min(2048, cfg.train.preference.max_length // 2),
        "logging_steps": 10,
        "save_strategy": "no",
        "report_to": "none",
        "seed": cfg.train.seed,
        "data_seed": cfg.train.seed,
        "bf16": bf16,
        "fp16": fp16,
        "optim": optim,
    }
    if for_fallback:
        values["gradient_checkpointing"] = True
        values["dataloader_pin_memory"] = device == "cuda"

    accepted: set[str] = set()
    params = inspect.signature(cls.__init__).parameters
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    accepted.update(params)
    if is_dataclass(cls):
        accepted.update(f.name for f in dataclass_fields(cls))

    # IRPO/RPO NLL anchor on chosen responses prevents DPO likelihood displacement.
    nll_alpha = float(getattr(cfg.train.preference, "nll_alpha", 0.0) or 0.0)
    if method == "dpo" and nll_alpha > 0 and "loss_type" in accepted and "loss_weights" in accepted:
        values["loss_type"] = ["sigmoid", "sft"]
        values["loss_weights"] = [1.0, nll_alpha]

    if not accepts_kwargs:
        values = {key: value for key, value in values.items() if key in accepted}
    try:
        return cls(**values)
    except (TypeError, NotImplementedError):
        minimal = {
            k: v
            for k, v in values.items()
            if k in accepted and k not in {"loss_type", "loss_weights", "gradient_checkpointing", "dataloader_pin_memory"}
        }
        return cls(**minimal)


def _probe_template_kwargs(
    tok: Any | None,
    enable_thinking: bool | None,
    reasoning_effort: str | None,
) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    if enable_thinking is not None:
        raw["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        raw["reasoning_effort"] = reasoning_effort
    if not raw or tok is None or not hasattr(tok, "apply_chat_template"):
        return raw
    sample = [{"role": "user", "content": "hi"}]
    supported: dict[str, Any] = {}
    for key, val in raw.items():
        try:
            tok.apply_chat_template(
                sample, tokenize=False, add_generation_prompt=True, **{key: val}
            )
            supported[key] = val
        except TypeError:
            log.debug("tokenizer chat_template ignores %s; omitting from DPO kwargs", key)
    return supported


def _preference_dataset(
    pairs: list[dict[str, Any]],
    system_prompt: str | None,
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    tok: Any | None = None,
) -> Any:
    from datasets import Dataset

    template_kwargs = _probe_template_kwargs(tok, enable_thinking, reasoning_effort)
    use_plain_text = tok is not None and not getattr(tok, "chat_template", None)
    rows = []
    for pair in pairs:
        prompt_messages: list[dict[str, str]] = [
            {"role": "user", "content": str(pair["prompt"])}
        ]
        if system_prompt:
            prompt_messages = [
                {"role": "system", "content": system_prompt},
                *prompt_messages,
            ]
        if use_plain_text:
            prompt_text = render_chat(
                tok,
                prompt_messages,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
            rows.append(
                {
                    "prompt": prompt_text,
                    "chosen": str(pair["chosen"]),
                    "rejected": str(pair["rejected"]),
                }
            )
        else:
            row: dict[str, Any] = {
                "prompt": prompt_messages,
                "chosen": [{"role": "assistant", "content": str(pair["chosen"])}],
                "rejected": [{"role": "assistant", "content": str(pair["rejected"])}],
            }
            if template_kwargs:
                row["chat_template_kwargs"] = dict(template_kwargs)
            rows.append(row)
    return Dataset.from_list(rows)


def _make_preference_trainer(
    trainer_cls: Any,
    model: Any,
    tok: Any,
    args: Any,
    dataset: Any,
) -> Any:
    params = inspect.signature(trainer_cls.__init__).parameters
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    kwargs: dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": dataset,
    }
    if "ref_model" in params:
        kwargs["ref_model"] = None
    if "processing_class" in params or accepts_kwargs:
        kwargs["processing_class"] = tok
    elif "tokenizer" in params:
        kwargs["tokenizer"] = tok
    return trainer_cls(**kwargs)


def _preference_trainer_classes() -> tuple[Any, Any]:
    from trl import DPOTrainer

    try:
        from trl import ORPOTrainer
    except ImportError:  # TRL 1.x removed ORPO; DPO is a safe fallback
        ORPOTrainer = DPOTrainer
    return DPOTrainer, ORPOTrainer


def train_preference(
    cfg: RSIConfig,
    pairs: list[dict[str, Any]],
    model_path: str | Path,
    output_dir: str | Path,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not pairs:
        return Path(model_path)
    backend = resolve_backend(cfg)
    method = cfg.train.preference.method
    if method == "orpo":
        try:
            from trl import ORPOTrainer  # noqa: F401
        except ImportError:
            log.warning("ORPO is unavailable in this TRL version; using DPO")
            method = "dpo"
    dpo_trainer_cls, orpo_trainer_cls = _preference_trainer_classes()

    started = time.time()
    is_quantized = False
    if backend == "unsloth":
        from unsloth import FastLanguageModel

        try:
            from unsloth import PatchDPOTrainer

            PatchDPOTrainer()
        except ImportError:
            pass
        try:
            model, tok = FastLanguageModel.from_pretrained(
                model_name=str(model_path),
                max_seq_length=cfg.train.preference.max_length,
                load_in_4bit=cfg.train.load_in_4bit,
                dtype=None,
                trust_remote_code=cfg.generate.trust_remote_code,
            )
        except Exception as exc:
            if not cfg.train.load_in_4bit:
                raise
            log.warning("4-bit preference load failed (%s); retrying in 16-bit", exc)
            model, tok = FastLanguageModel.from_pretrained(
                model_name=str(model_path),
                max_seq_length=cfg.train.preference.max_length,
                load_in_4bit=False,
                dtype=None,
                trust_remote_code=cfg.generate.trust_remote_code,
            )
        model = _ensure_unsloth_peft(model, cfg)
    else:
        from peft import (
            LoraConfig,
            PeftModel,
            get_peft_model,
            prepare_model_for_kbit_training,
        )
        from transformers import AutoTokenizer

        load_path, adapter_path = _resolve_adapter_base(model_path)

        tok = AutoTokenizer.from_pretrained(
            load_path, trust_remote_code=cfg.generate.trust_remote_code
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        device = _device()
        kwargs: dict[str, Any] = {
            "trust_remote_code": cfg.generate.trust_remote_code,
        }
        prequantized = is_prequantized(
            load_path, trust_remote_code=cfg.generate.trust_remote_code
        )
        use_4bit = cfg.train.load_in_4bit or prequantized
        if prequantized:
            kwargs["device_map"] = "auto" if device == "cuda" else {"": device}
        elif use_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=_bnb_compute_dtype(),
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = "auto" if device == "cuda" else {"": device}
        else:
            kwargs["torch_dtype"] = _dtype_for_device()
        try:
            model = load_auto_model(
                load_path,
                kwargs,
                trust_remote_code=cfg.generate.trust_remote_code,
            )
        except Exception as exc:
            if not use_4bit or prequantized:
                raise
            log.warning("4-bit preference load failed (%s); retrying in 16-bit", exc)
            use_4bit = False
            kwargs.pop("quantization_config", None)
            kwargs.pop("device_map", None)
            kwargs["torch_dtype"] = _dtype_for_device()
            model = load_auto_model(
                load_path,
                kwargs,
                trust_remote_code=cfg.generate.trust_remote_code,
            )
        is_quantized = use_4bit
        if "device_map" not in kwargs:
            model.to(device)
        if use_4bit:
            model = prepare_model_for_kbit_training(model)
        if adapter_path is not None and use_4bit:
            # Never merge LoRA into a 4-bit model; resume adapter cleanly instead.
            model = PeftModel.from_pretrained(
                model, str(adapter_path), is_trainable=True
            )
        else:
            if adapter_path is not None:
                model = PeftModel.from_pretrained(model, str(adapter_path))
                model = model.merge_and_unload()
            model = get_peft_model(
                model,
                LoraConfig(
                    r=cfg.train.r,
                    lora_alpha=cfg.train.alpha,
                    lora_dropout=cfg.train.dropout,
                    bias="none",
                    target_modules=cfg.train.target_modules,
                    use_rslora=cfg.train.use_rslora,
                    task_type="CAUSAL_LM",
                ),
            )
        model.config.use_cache = False

    dataset = _preference_dataset(
        pairs,
        cfg.chat.system_prompt,
        enable_thinking=cfg.chat.enable_thinking,
        reasoning_effort=cfg.chat.reasoning_effort,
        tok=tok,
    )
    args = _preference_config(
        cfg,
        output_dir / "hf",
        method,
        num_pairs=len(pairs),
        for_fallback=(backend != "unsloth"),
    )
    trainer_cls = dpo_trainer_cls if method == "dpo" else orpo_trainer_cls
    trainer = _make_preference_trainer(trainer_cls, model, tok, args, dataset)
    train_result = trainer.train()
    telemetry = _extract_train_telemetry(train_result, trainer)
    path = _save_peft_model(
        model, tok, output_dir, cfg, is_quantized=is_quantized
    )
    meta: dict[str, Any] = {
        "method": method,
        "pairs": len(pairs),
        "backend": backend,
        "base_model": str(model_path),
        "beta": cfg.train.preference.beta,
        "nll_alpha": cfg.train.preference.nll_alpha,
        "learning_rate": cfg.train.preference.lr,
        "epochs": cfg.train.preference.epochs,
        "max_length": cfg.train.preference.max_length,
        "lora_r": cfg.train.r,
        "seconds": round(time.time() - started, 1),
        "output": str(path),
        **telemetry,
    }
    (output_dir / "preference_meta.json").write_text(json.dumps(meta, indent=2))
    log.info(
        "Preference (%s): %d pairs, backend=%s, %.1fs",
        method,
        len(pairs),
        backend,
        meta["seconds"],
    )
    del trainer, model
    _clear_device_cache()
    return path
