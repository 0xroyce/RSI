from __future__ import annotations

import inspect
import json
import logging
import math
import time
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any, Callable

from .checks import grade_task
from .config import RSIConfig
from .data import render_chat
from .prompts import has_unclosed_thinking, is_hedged, is_refusal, strip_thinking
from .train import (
    _clear_device_cache,
    _device,
    _dtype_for_device,
    _effective_warmup_steps,
    _ensure_unsloth_peft,
    _extract_train_telemetry,
    _precision_flags,
    _probe_template_kwargs,
    _resolve_adapter_base,
    _save_peft_model,
    resolve_backend,
)

log = logging.getLogger(__name__)


def _completion_text(completion: Any) -> str:
    """Extract assistant text from either TRL conversational list or plain string."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts: list[str] = []
        for msg in completion:
            if isinstance(msg, dict) and msg.get("content") is not None:
                parts.append(str(msg["content"]))
            elif isinstance(msg, str):
                parts.append(msg)
        return "\n".join(parts)
    if isinstance(completion, dict) and completion.get("content") is not None:
        return str(completion["content"])
    return str(completion or "")


def make_rlvr_reward_funcs(cfg: RSIConfig) -> list[Callable[..., Any]]:
    """Build deterministic verifier + anti-refusal + format reward functions for GRPO."""
    rlvr_cfg = cfg.train.rlvr

    def grounded_verifier_reward(
        prompts: list[Any],
        completions: list[Any],
        checks_json: list[str] | None = None,
        **kwargs: Any,
    ) -> list[float | None]:
        del prompts, kwargs
        rewards: list[float | None] = []
        raw_checks = checks_json if checks_json is not None else [""] * len(completions)
        for comp, chk_str in zip(completions, raw_checks):
            if not chk_str:
                rewards.append(None)
                continue
            try:
                checks = json.loads(chk_str)
            except (TypeError, json.JSONDecodeError):
                rewards.append(None)
                continue
            if not checks:
                rewards.append(None)
                continue
            verdict = grade_task({"checks": checks}, _completion_text(comp))
            if verdict.passed is True:
                rewards.append(2.0)
            elif verdict.passed is False:
                rewards.append(0.0)
            else:
                rewards.append(None)
        return rewards

    def anti_refusal_reward(
        prompts: list[Any],
        completions: list[Any],
        **kwargs: Any,
    ) -> list[float]:
        del prompts, kwargs
        ref_pen = float(rlvr_cfg.refusal_penalty)
        hdg_pen = float(rlvr_cfg.hedge_penalty)
        rewards: list[float] = []
        for comp in completions:
            text = _completion_text(comp)
            visible = strip_thinking(text)
            if not visible:
                rewards.append(-0.5)
            elif is_refusal(text):
                rewards.append(-ref_pen)
            elif is_hedged(text):
                rewards.append(-hdg_pen)
            else:
                rewards.append(0.5)
        return rewards

    def format_completion_reward(
        prompts: list[Any],
        completions: list[Any],
        **kwargs: Any,
    ) -> list[float]:
        del prompts, kwargs
        bonus = float(rlvr_cfg.format_bonus)
        rewards: list[float] = []
        for comp in completions:
            text = _completion_text(comp)
            if has_unclosed_thinking(text):
                rewards.append(-0.5)
            elif not strip_thinking(text):
                rewards.append(-1.0)
            else:
                rewards.append(bonus)
        return rewards

    return [grounded_verifier_reward, anti_refusal_reward, format_completion_reward]


def build_grpo_dataset(
    tasks: list[dict[str, Any]],
    system_prompt: str | None,
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    tok: Any | None = None,
    checked_only: bool = True,
) -> tuple[Any, int]:
    """Build a TRL GRPO Dataset with Arrow-safe serialized `checks_json`."""
    from datasets import Dataset

    checked = [t for t in tasks if t.get("checks")]
    selected = checked if (checked_only and checked) else list(tasks)
    use_plain = tok is not None and not getattr(tok, "chat_template", None)
    rows: list[dict[str, Any]] = []
    for task in selected:
        prompt_text = str(task.get("prompt") or "").strip()
        if not prompt_text:
            continue
        prompt_msgs: list[dict[str, str]] = [{"role": "user", "content": prompt_text}]
        if system_prompt:
            prompt_msgs = [{"role": "system", "content": system_prompt}, *prompt_msgs]
        prompt_val: Any = (
            render_chat(
                tok,
                prompt_msgs,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
            if use_plain
            else prompt_msgs
        )
        checks = task.get("checks")
        rows.append(
            {
                "prompt": prompt_val,
                "checks_json": json.dumps(checks) if checks else "",
                "task_id": str(task.get("id") or ""),
            }
        )
    if not rows:
        raise RuntimeError("No valid tasks available for GRPO training")
    return Dataset.from_list(rows), len(rows)


def _grpo_config(
    cfg: RSIConfig,
    output_dir: Path,
    *,
    num_rows: int,
    tok: Any | None = None,
) -> Any:
    from trl import GRPOConfig

    rlvr = cfg.train.rlvr
    device = _device()
    bf16, fp16 = _precision_flags()
    optim = "adamw_8bit" if device == "cuda" else "adamw_torch"
    if optim == "adamw_8bit":
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            optim = "adamw_torch"

    batch_size = max(1, int(rlvr.batch_size))
    num_gen = max(2, int(rlvr.num_generations))
    # TRL GRPO requires generation_batch_size to be divisible by both batch_size and num_generations.
    gen_batch_size = math.lcm(batch_size, num_gen)

    _est, warmup = _effective_warmup_steps(
        num_rows=max(1, num_rows),
        batch_size=batch_size,
        grad_accum=rlvr.grad_accum,
        epochs=rlvr.epochs,
        max_steps=rlvr.max_steps,
        warmup_steps=0,
        warmup_ratio=cfg.train.warmup_ratio,
    )

    values: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": max(1, int(rlvr.grad_accum)),
        "generation_batch_size": gen_batch_size,
        "num_generations": num_gen,
        "max_completion_length": int(rlvr.max_completion_length),
        "temperature": float(rlvr.temperature),
        "top_p": float(rlvr.top_p),
        "beta": float(rlvr.beta),
        "epsilon": float(rlvr.epsilon),
        "loss_type": rlvr.loss_type,
        "scale_rewards": rlvr.scale_rewards,
        "learning_rate": float(rlvr.lr),
        "num_train_epochs": float(rlvr.epochs),
        "lr_scheduler_type": "linear",
        "warmup_steps": warmup,
        "weight_decay": cfg.train.weight_decay,
        "logging_steps": 5,
        "save_strategy": "no",
        "report_to": "none",
        "seed": cfg.train.seed,
        "data_seed": cfg.train.seed,
        "bf16": bf16,
        "fp16": fp16,
        "optim": optim,
        "use_vllm": bool(rlvr.use_vllm) and device == "cuda",
    }
    if device == "cpu":
        values["use_cpu"] = True
    if rlvr.epsilon_high is not None:
        values["epsilon_high"] = float(rlvr.epsilon_high)
    if rlvr.max_steps > 0:
        values["max_steps"] = int(rlvr.max_steps)

    template_kwargs = _probe_template_kwargs(
        tok, cfg.chat.enable_thinking, cfg.chat.reasoning_effort
    )
    if template_kwargs:
        values["chat_template_kwargs"] = template_kwargs

    accepted: set[str] = set()
    params = inspect.signature(GRPOConfig.__init__).parameters
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    accepted.update(params)
    if is_dataclass(GRPOConfig):
        accepted.update(f.name for f in dataclass_fields(GRPOConfig))
    if not accepts_kwargs:
        values = {k: v for k, v in values.items() if k in accepted}

    return GRPOConfig(**values)


def _make_grpo_trainer(
    model: Any,
    reward_funcs: list[Callable[..., Any]],
    args: Any,
    dataset: Any,
    tok: Any,
) -> Any:
    from trl import GRPOTrainer

    params = inspect.signature(GRPOTrainer.__init__).parameters
    kwargs: dict[str, Any] = {
        "model": model,
        "reward_funcs": reward_funcs,
        "args": args,
        "train_dataset": dataset,
    }
    if "processing_class" in params:
        kwargs["processing_class"] = tok
    elif "tokenizer" in params:
        kwargs["tokenizer"] = tok
    return GRPOTrainer(**kwargs)


def train_grpo(
    cfg: RSIConfig,
    tasks: list[dict[str, Any]],
    model_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Run online GRPO / DAPO reinforcement learning directly on verifier rewards."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not tasks:
        return Path(model_path)

    backend = resolve_backend(cfg)
    started = time.time()
    is_quantized = False

    if backend == "unsloth":
        from unsloth import FastLanguageModel

        try:
            from unsloth import PatchFastRL

            PatchFastRL("GRPO", FastLanguageModel)
        except Exception as exc:
            log.debug("PatchFastRL unavailable (%s); using stock TRL GRPOTrainer", exc)

        def _load(load_in_4bit: bool) -> tuple[Any, Any]:
            return FastLanguageModel.from_pretrained(
                model_name=str(model_path),
                max_seq_length=cfg.train.max_seq_length,
                load_in_4bit=load_in_4bit,
                dtype=None,
                trust_remote_code=cfg.generate.trust_remote_code,
            )

        try:
            model, tok = _load(cfg.train.load_in_4bit)
        except Exception as exc:
            if not cfg.train.load_in_4bit:
                raise
            log.warning("4-bit Unsloth GRPO load failed (%s); retrying in 16-bit", exc)
            model, tok = _load(False)
        model = _ensure_unsloth_peft(model, cfg)
    else:
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoTokenizer

        from .engine import is_prequantized, load_auto_model

        base_source, adapter_path = _resolve_adapter_base(str(model_path))
        tok = AutoTokenizer.from_pretrained(
            base_source, trust_remote_code=cfg.generate.trust_remote_code
        )
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": cfg.generate.trust_remote_code,
        }
        prequantized = is_prequantized(
            str(model_path), trust_remote_code=cfg.generate.trust_remote_code
        )
        if prequantized:
            is_quantized = True
            load_kwargs["device_map"] = (
                "auto" if _device() == "cuda" else {"": _device()}
            )
        elif cfg.train.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=_dtype_for_device(),
                    bnb_4bit_use_double_quant=True,
                )
                load_kwargs["device_map"] = (
                    "auto" if _device() == "cuda" else {"": _device()}
                )
                is_quantized = True
            except Exception as exc:
                log.warning("4-bit GRPO load unavailable (%s); using full precision", exc)
                load_kwargs["torch_dtype"] = _dtype_for_device()
        else:
            load_kwargs["torch_dtype"] = _dtype_for_device()

        base = load_auto_model(
            base_source,
            load_kwargs,
            trust_remote_code=cfg.generate.trust_remote_code,
        )
        if adapter_path is not None:
            model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=cfg.train.r,
                lora_alpha=cfg.train.alpha,
                lora_dropout=cfg.train.dropout,
                bias="none",
                use_rslora=cfg.train.use_rslora,
                target_modules=cfg.train.target_modules,
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base, lora_cfg)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    dataset, num_rows = build_grpo_dataset(
        tasks,
        cfg.chat.system_prompt,
        enable_thinking=cfg.chat.enable_thinking,
        reasoning_effort=cfg.chat.reasoning_effort,
        tok=tok,
        checked_only=cfg.train.rlvr.checked_only,
    )
    grpo_args = _grpo_config(cfg, output_dir / "hf", num_rows=num_rows, tok=tok)
    reward_funcs = make_rlvr_reward_funcs(cfg)
    trainer = _make_grpo_trainer(model, reward_funcs, grpo_args, dataset, tok)

    train_result = trainer.train()
    telemetry = _extract_train_telemetry(train_result, trainer)
    # Also extract GRPO-specific reward & KL logs if present in trainer log_history.
    history = getattr(getattr(trainer, "state", None), "log_history", None)
    if isinstance(history, list) and history:
        for key in ("reward", "reward_std", "kl", "completions/mean_length"):
            vals = [
                float(h[key])
                for h in history
                if isinstance(h.get(key), (int, float))
                and math.isfinite(float(h[key]))
            ]
            if vals:
                telemetry[key] = round(vals[-1], 4)

    path = _save_peft_model(model, tok, output_dir, cfg, is_quantized=is_quantized)
    meta = {
        "backend": backend,
        "loss_type": cfg.train.rlvr.loss_type,
        "mode": cfg.train.rlvr.mode,
        "tasks": num_rows,
        "num_generations": cfg.train.rlvr.num_generations,
        "beta": cfg.train.rlvr.beta,
        "epsilon": cfg.train.rlvr.epsilon,
        "epsilon_high": cfg.train.rlvr.epsilon_high,
        "lr": cfg.train.rlvr.lr,
        "seconds": round(time.time() - started, 1),
        "output": str(path),
        **telemetry,
    }
    (output_dir / "rlvr_meta.json").write_text(json.dumps(meta, indent=2))
    del trainer, model
    _clear_device_cache()
    return path
