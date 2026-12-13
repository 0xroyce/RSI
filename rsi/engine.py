from __future__ import annotations

import gc
import inspect
import json
import logging
from pathlib import Path
from typing import Any

from .config import RSIConfig
from .data import render_chat

log = logging.getLogger(__name__)


def _pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _resolve_dtype(name: str, device: str) -> Any:
    import torch

    if name != "auto":
        return getattr(torch, name)
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


def _truncate_ids_middle(ids: list[int], limit: int) -> list[int]:
    """Keep both prompt head (system/TASK/reference) and tail (rubric/generation tag)."""
    if len(ids) <= limit or limit <= 0:
        return ids
    head = max(1, int(limit * 0.55))
    tail = max(1, limit - head)
    return ids[:head] + ids[-tail:]


def _is_adapter_dir(model_name: str) -> bool:
    path = Path(model_name)
    return (
        path.is_dir()
        and (path / "adapter_config.json").exists()
        and not (path / "config.json").exists()
    )


def _config_source(model_name: str) -> str:
    """Return the base model for adapter-only folders, otherwise the model itself."""
    path = Path(model_name)
    adapter = path / "adapter_config.json"
    if path.is_dir() and adapter.exists() and not (path / "config.json").exists():
        try:
            base = json.loads(adapter.read_text()).get("base_model_name_or_path")
            if base:
                return str(base)
        except (OSError, json.JSONDecodeError):
            pass
    return model_name


def is_prequantized(model_name: str, *, trust_remote_code: bool = False) -> bool:
    """Return True if the checkpoint config already declares a quantization_config."""
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            _config_source(model_name),
            trust_remote_code=trust_remote_code,
        )
        return getattr(config, "quantization_config", None) is not None
    except Exception:
        return False


def load_auto_model(
    model_name: str,
    load_kwargs: dict[str, Any],
    *,
    trust_remote_code: bool = False,
) -> Any:
    """Load text or vision-language checkpoints through the right auto class.

    Qwen4 / Qwen3.8 / Qwen3.5 are natively multimodal (`*ForConditionalGeneration`), so
    `AutoModelForCausalLM` is not always the matching class even for text-only use.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    architectures: list[str] = []
    try:
        config = AutoConfig.from_pretrained(
            _config_source(model_name),
            trust_remote_code=trust_remote_code,
        )
        architectures = list(getattr(config, "architectures", None) or [])
    except Exception as exc:
        log.debug("could not inspect config for %s: %s", model_name, exc)

    if any(str(arch).endswith("ForConditionalGeneration") for arch in architectures):
        try:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText.from_pretrained(
                model_name, **load_kwargs
            )
        except ImportError:
            log.debug("AutoModelForImageTextToText unavailable; using causal LM class")
        except Exception as exc:
            log.warning("multimodal auto class failed (%s); trying causal LM", exc)
    return AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)


def _middle_truncate_prompt(tok: Any, prompt: str, limit: int) -> str:
    if not hasattr(tok, "encode") or not hasattr(tok, "decode"):
        return prompt
    try:
        ids = tok.encode(prompt, add_special_tokens=False)
    except TypeError:
        ids = tok.encode(prompt)
    if len(ids) <= limit:
        return prompt
    trimmed = _truncate_ids_middle(list(ids), limit)
    try:
        return tok.decode(trimmed, skip_special_tokens=False)
    except TypeError:
        return tok.decode(trimmed)


class HFEngine:
    """Chat-style inference wrapper around transformers."""

    def __init__(self, model_name: str, cfg: RSIConfig):
        try:
            import torch
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Install inference dependencies first: uv pip install -e '.[train]'"
            ) from exc

        self.cfg = cfg
        self.model_name = model_name
        self.device = _pick_device()
        self.dtype = _resolve_dtype(cfg.generate.dtype, self.device)
        self.batch_size = max(1, int(cfg.generate.batch_size))
        self.max_input_tokens = max(256, int(cfg.generate.max_input_tokens))

        common = {"trust_remote_code": cfg.generate.trust_remote_code}
        self.tok = AutoTokenizer.from_pretrained(model_name, **common)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.tok.truncation_side = "left"

        load_kwargs: dict[str, Any] = dict(common)
        prequantized = is_prequantized(
            model_name, trust_remote_code=cfg.generate.trust_remote_code
        )
        use_4bit = bool(cfg.train.load_in_4bit) or prequantized
        if prequantized:
            load_kwargs["device_map"] = (
                "auto" if self.device == "cuda" else {"": self.device}
            )
        elif use_4bit:
            try:
                from transformers import BitsAndBytesConfig

                compute_dtype = (
                    self.dtype
                    if self.dtype in (torch.bfloat16, torch.float16)
                    else torch.float16
                )
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=True,
                )
                load_kwargs["device_map"] = (
                    "auto" if self.device == "cuda" else {"": self.device}
                )
            except Exception as exc:  # pragma: no cover - depends on local stack
                log.warning("4-bit load unavailable (%s); using %s", exc, self.dtype)
                use_4bit = False
        if not use_4bit:
            load_kwargs["torch_dtype"] = self.dtype
            if self.device == "cuda" and torch.cuda.device_count() > 1:
                load_kwargs["device_map"] = "auto"
        try:
            import accelerate  # noqa: F401

            load_kwargs["low_cpu_mem_usage"] = True
        except ImportError:
            pass

        try:
            self.model = load_auto_model(
                model_name,
                load_kwargs,
                trust_remote_code=cfg.generate.trust_remote_code,
            )
        except Exception as exc:  # pragma: no cover - depends on local stack
            if not use_4bit or prequantized:
                raise
            log.warning("4-bit model load failed (%s); retrying in %s", exc, self.dtype)
            use_4bit = False
            load_kwargs.pop("quantization_config", None)
            load_kwargs.pop("device_map", None)
            load_kwargs["torch_dtype"] = self.dtype
            self.model = load_auto_model(
                model_name,
                load_kwargs,
                trust_remote_code=cfg.generate.trust_remote_code,
            )
        if "device_map" not in load_kwargs:
            self.model.to(self.device)
        self.model.eval()
        log.info(
            "loaded %s on %s (%s%s)",
            model_name,
            self.device,
            self.dtype,
            ", 4-bit" if use_4bit else "",
        )

    def _render(self, messages: list[dict[str, str]]) -> str:
        from .data import with_system

        messages = with_system(messages, self.cfg.chat.system_prompt)
        return render_chat(
            self.tok,
            messages,
            add_generation_prompt=True,
            enable_thinking=self.cfg.chat.enable_thinking,
            reasoning_effort=self.cfg.chat.reasoning_effort,
        )

    def generate_messages(
        self,
        batch: list[list[dict[str, str]]],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_input_tokens: int | None = None,
    ) -> list[str]:
        import torch

        outputs: list[str] = []
        requested = (
            self.max_input_tokens if max_input_tokens is None else max_input_tokens
        )
        input_limit = max(256, int(requested))
        target_device = getattr(self.model, "device", self.device)
        gen_cfg = getattr(self.model, "generation_config", None)
        eos_token_id = getattr(gen_cfg, "eos_token_id", None)
        if eos_token_id is None:
            eos_token_id = self.tok.eos_token_id
        for start in range(0, len(batch), self.batch_size):
            chunk = batch[start : start + self.batch_size]
            prompts = [
                _middle_truncate_prompt(self.tok, self._render(messages), input_limit)
                for messages in chunk
            ]
            encoded = self.tok(
                prompts,
                return_tensors="pt",
                add_special_tokens=False,
                padding=True,
                truncation=True,
                max_length=input_limit,
            )
            encoded = {key: value.to(target_device) for key, value in encoded.items()}
            do_sample = temperature is not None and temperature > 0
            kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": do_sample,
                "pad_token_id": self.tok.pad_token_id,
                "eos_token_id": eos_token_id,
            }
            if do_sample:
                kwargs["temperature"] = float(temperature)
                kwargs["top_p"] = float(top_p)
            with torch.inference_mode():
                generated = self.model.generate(**encoded, **kwargs)
            new_tokens = generated[:, encoded["input_ids"].shape[1] :]
            texts = self.tok.batch_decode(new_tokens, skip_special_tokens=True)
            outputs.extend(text.strip() for text in texts)
        return outputs

    def generate_n(
        self,
        batch: list[list[dict[str, str]]],
        *,
        n: int = 1,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_input_tokens: int | None = None,
    ) -> list[list[str]]:
        """Generate n completions per prompt, sharing prefill when sampling."""
        import torch

        n = max(1, int(n))
        if n == 1:
            return [
                [text]
                for text in self.generate_messages(
                    batch,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    max_input_tokens=max_input_tokens,
                )
            ]
        do_sample = temperature is not None and temperature > 0
        if not do_sample:
            singles = self.generate_messages(
                batch,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                max_input_tokens=max_input_tokens,
            )
            return [[text] * n for text in singles]

        requested = (
            self.max_input_tokens if max_input_tokens is None else max_input_tokens
        )
        input_limit = max(256, int(requested))
        target_device = getattr(self.model, "device", self.device)
        gen_cfg = getattr(self.model, "generation_config", None)
        eos_token_id = getattr(gen_cfg, "eos_token_id", None)
        if eos_token_id is None:
            eos_token_id = self.tok.eos_token_id

        # Keep effective decoded batch size bounded so num_return_sequences=n won't OOM.
        step = max(1, self.batch_size // n)
        grouped: list[list[str]] = []
        for start in range(0, len(batch), step):
            chunk = batch[start : start + step]
            prompts = [
                _middle_truncate_prompt(self.tok, self._render(messages), input_limit)
                for messages in chunk
            ]
            encoded = self.tok(
                prompts,
                return_tensors="pt",
                add_special_tokens=False,
                padding=True,
                truncation=True,
                max_length=input_limit,
            )
            encoded = {key: value.to(target_device) for key, value in encoded.items()}
            kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": True,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "num_return_sequences": n,
                "pad_token_id": self.tok.pad_token_id,
                "eos_token_id": eos_token_id,
            }
            with torch.inference_mode():
                generated = self.model.generate(**encoded, **kwargs)
            new_tokens = generated[:, encoded["input_ids"].shape[1] :]
            texts = [
                t.strip()
                for t in self.tok.batch_decode(new_tokens, skip_special_tokens=True)
            ]
            for idx in range(len(chunk)):
                grouped.append(texts[idx * n : (idx + 1) * n])
        return grouped

    def close(self) -> None:
        import torch

        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available() and hasattr(torch, "mps"):
            torch.mps.empty_cache()


class VLLMEngine:
    """Fast CUDA inference with KV prefix caching, shared-prompt n=k, and LoRA hot-swap."""

    def __init__(
        self,
        model_name: str,
        cfg: RSIConfig,
        *,
        default_lora_path: str | None = None,
    ):
        try:
            from transformers import AutoTokenizer
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError(
                "vLLM is not installed: uv pip install -e '.[vllm]'"
            ) from exc

        base_name = _config_source(model_name)
        if default_lora_path is None and _is_adapter_dir(model_name):
            default_lora_path = model_name

        self.cfg = cfg
        self.model_name = base_name
        self.default_lora_path = default_lora_path
        self._lora_ids: dict[str, int] = {}
        self.max_input_tokens = max(256, int(cfg.generate.max_input_tokens))
        self.max_model_len = max(
            cfg.train.max_seq_length,
            cfg.generate.max_input_tokens + cfg.generate.max_new_tokens,
            cfg.judge.max_input_tokens + cfg.judge.max_new_tokens,
        )
        self.tok = AutoTokenizer.from_pretrained(
            base_name, trust_remote_code=cfg.generate.trust_remote_code
        )
        enable_lora = bool(cfg.generate.lora_hot_swap) or default_lora_path is not None
        llm_kwargs: dict[str, Any] = {
            "model": base_name,
            "max_model_len": self.max_model_len,
            "trust_remote_code": cfg.generate.trust_remote_code,
            "dtype": cfg.generate.dtype if cfg.generate.dtype != "auto" else "auto",
            "enable_prefix_caching": bool(cfg.generate.enable_prefix_caching),
            "gpu_memory_utilization": float(cfg.generate.gpu_memory_utilization),
        }
        if enable_lora:
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = max(
                int(cfg.generate.max_lora_rank), int(cfg.train.r)
            )
        try:
            self.llm = LLM(**llm_kwargs)
        except TypeError:
            # Older vLLM versions may omit newer optional kwargs.
            for opt in (
                "enable_prefix_caching",
                "gpu_memory_utilization",
                "max_lora_rank",
            ):
                llm_kwargs.pop(opt, None)
            self.llm = LLM(**llm_kwargs)

    def _lora_request(self, lora_path: str | None) -> Any | None:
        effective = getattr(self, "default_lora_path", None) if lora_path is None else lora_path
        if not effective:
            return None
        from vllm.lora.request import LoRARequest

        resolved = str(Path(effective).resolve())
        cache = getattr(self, "_lora_ids", None)
        if cache is None:
            cache = {}
            self._lora_ids = cache
        lora_id = cache.get(resolved)
        if lora_id is None:
            lora_id = len(cache) + 1
            cache[resolved] = lora_id
        return LoRARequest(f"rsi_lora_{lora_id}", lora_id, resolved)

    def _render(self, messages: list[dict[str, str]]) -> str:
        from .data import with_system

        messages = with_system(messages, self.cfg.chat.system_prompt)
        return render_chat(
            self.tok,
            messages,
            add_generation_prompt=True,
            enable_thinking=self.cfg.chat.enable_thinking,
            reasoning_effort=self.cfg.chat.reasoning_effort,
        )

    def _prepare_inputs(
        self,
        batch: list[list[dict[str, str]]],
        *,
        max_new_tokens: int,
        max_input_tokens: int | None,
    ) -> list[Any]:
        requested = (
            self.max_input_tokens if max_input_tokens is None else int(max_input_tokens)
        )
        budget = max(64, self.max_model_len - int(max_new_tokens))
        input_limit = min(max(64, requested), budget)
        prompts = [self._render(messages) for messages in batch]
        inputs: list[Any] = []
        try:
            from vllm.inputs import TokensPrompt
        except ImportError:
            TokensPrompt = None
        for prompt in prompts:
            token_ids = list(self.tok(prompt, add_special_tokens=False)["input_ids"])
            if len(token_ids) > input_limit:
                token_ids = _truncate_ids_middle(token_ids, input_limit)
            if TokensPrompt is not None:
                inputs.append(TokensPrompt(prompt_token_ids=token_ids))
            else:
                inputs.append(
                    self.tok.decode(token_ids, skip_special_tokens=False)
                )
        return inputs

    def generate_n(
        self,
        batch: list[list[dict[str, str]]],
        *,
        n: int = 1,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_input_tokens: int | None = None,
        lora_path: str | None = None,
        use_base: bool = False,
    ) -> list[list[str]]:
        """Generate n completions per prompt in one prefill (shared KV cache)."""
        from vllm import SamplingParams

        n = max(1, int(n))
        inputs = self._prepare_inputs(
            batch, max_new_tokens=max_new_tokens, max_input_tokens=max_input_tokens
        )
        temp = float(temperature)
        effective_top_p = float(top_p) if temp > 0 else 1.0
        effective_n = n if temp > 0 else 1
        params = SamplingParams(
            n=effective_n,
            max_tokens=int(max_new_tokens),
            temperature=temp,
            top_p=effective_top_p,
        )
        lora_req = None if use_base else self._lora_request(lora_path)
        if lora_req is not None:
            results = self.llm.generate(inputs, params, lora_request=lora_req)
        else:
            results = self.llm.generate(inputs, params)
        grouped: list[list[str]] = []
        for result in results:
            texts = [out.text.strip() for out in result.outputs]
            if effective_n == 1 and n > 1:
                texts = texts * n
            grouped.append(texts)
        return grouped

    def generate_messages(
        self,
        batch: list[list[dict[str, str]]],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_input_tokens: int | None = None,
        lora_path: str | None = None,
        use_base: bool = False,
    ) -> list[str]:
        grouped = self.generate_n(
            batch,
            n=1,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            max_input_tokens=max_input_tokens,
            lora_path=lora_path,
            use_base=use_base,
        )
        return [outs[0] for outs in grouped]

    def close(self) -> None:
        llm = self.llm
        self.llm = None
        try:
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        del llm
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class LoRAEngineView:
    """Zero-reload adapter view over a persistent VLLMEngine (hot-swaps LoRARequest)."""

    def __init__(self, engine: VLLMEngine, lora_path: str | None = None):
        self._engine = engine
        self.lora_path = lora_path
        self.use_base = lora_path is None
        self.model_name = lora_path or engine.model_name

    def generate_messages(self, batch: list[list[dict[str, str]]], **kwargs: Any) -> list[str]:
        return self._engine.generate_messages(
            batch,
            lora_path=self.lora_path,
            use_base=self.use_base,
            **kwargs,
        )

    def generate_n(
        self, batch: list[list[dict[str, str]]], *, n: int = 1, **kwargs: Any
    ) -> list[list[str]]:
        return self._engine.generate_n(
            batch,
            n=n,
            lora_path=self.lora_path,
            use_base=self.use_base,
            **kwargs,
        )

    def close(self) -> None:
        # Underlying persistent engine is closed explicitly by the loop owner.
        return None


def is_mlx_checkpoint(model_name: str) -> bool:
    """Detect Unsloth/MLX merged exports (not directly loadable by transformers)."""
    path = Path(model_name)
    if not path.is_dir():
        return False
    keys: list[str] = []
    index = path / "model.safetensors.index.json"
    if index.exists():
        try:
            keys = list(json.loads(index.read_text()).get("weight_map", {}))
        except (OSError, json.JSONDecodeError):
            keys = []
    if not keys:
        try:
            from safetensors import safe_open

            files = sorted(path.glob("*.safetensors"))
            if files:
                for framework in ("numpy", "pt", "mlx"):
                    try:
                        with safe_open(str(files[0]), framework) as handle:
                            keys = list(handle.keys())
                        break
                    except Exception:
                        continue
        except Exception:
            keys = []
    mlx_prefixes = ("language_model.", "vision_tower.")
    hf_prefixes = ("model.language_model.", "model.visual.", "lm_head.")
    if any(key.startswith(mlx_prefixes) for key in keys) and not any(
        key.startswith(hf_prefixes) for key in keys
    ):
        return True
    # Quantized text-only MLX checkpoints carry `.scales`/`.biases` with MLX `quantization` config.
    config_path = path / "config.json"
    has_mlx_quant = any(key.endswith((".scales", ".biases")) for key in keys)
    if has_mlx_quant and config_path.exists():
        try:
            cfg = json.loads(config_path.read_text())
            if "quantization" in cfg and "quantization_config" not in cfg:
                return True
        except (OSError, json.JSONDecodeError):
            pass
    return False


def _is_vlm_checkpoint(model_name: str) -> bool:
    path = Path(model_name)
    config_path = path / "config.json"
    if not config_path.exists():
        return False
    try:
        config = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    architectures = config.get("architectures") or []
    return any(str(arch).endswith("ForConditionalGeneration") for arch in architectures)


class MLXEngine:
    """Inference for Unsloth MLX merged checkpoints on Apple Silicon."""

    def __init__(self, model_name: str, cfg: RSIConfig):
        try:
            import mlx.core as mx
        except ImportError as exc:
            raise RuntimeError("MLX checkpoint requires the `mlx` package") from exc

        self._mx = mx
        self.cfg = cfg
        self.model_name = model_name
        self.max_input_tokens = max(256, int(cfg.generate.max_input_tokens))
        self.is_vlm = _is_vlm_checkpoint(model_name)
        load_kwargs: dict[str, Any] = {}
        if cfg.generate.trust_remote_code:
            load_kwargs["trust_remote_code"] = True
        if self.is_vlm:
            from mlx_vlm import load

            params = inspect.signature(load).parameters
            filtered = {k: v for k, v in load_kwargs.items() if k in params}
            self.model, self.processor = load(model_name, **filtered)
            self.tok = getattr(self.processor, "tokenizer", self.processor)
        else:
            from mlx_lm import load

            params = inspect.signature(load).parameters
            filtered = {k: v for k, v in load_kwargs.items() if k in params}
            self.model, self.tok = load(model_name, **filtered)
            self.processor = None
        log.info("loaded MLX %s (%s)", model_name, "VLM" if self.is_vlm else "text")

    def _render(self, messages: list[dict[str, str]]) -> str:
        from .data import with_system

        messages = with_system(messages, self.cfg.chat.system_prompt)
        return render_chat(
            self.tok,
            messages,
            add_generation_prompt=True,
            enable_thinking=self.cfg.chat.enable_thinking,
            reasoning_effort=self.cfg.chat.reasoning_effort,
        )

    def generate_messages(
        self,
        batch: list[list[dict[str, str]]],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_input_tokens: int | None = None,
    ) -> list[str]:
        outputs: list[str] = []
        sampling = temperature is not None and temperature > 0
        default_limit = getattr(
            self, "max_input_tokens", int(self.cfg.generate.max_input_tokens)
        )
        limit = max(64, int(default_limit if max_input_tokens is None else max_input_tokens))
        for messages in batch:
            prompt = _middle_truncate_prompt(self.tok, self._render(messages), limit)
            if self.is_vlm:
                from mlx_vlm import generate

                kwargs: dict[str, Any] = {
                    "max_tokens": int(max_new_tokens),
                    "verbose": False,
                    # Always pass temperature explicitly: mlx_vlm otherwise falls
                    # back to generation_config.json sampling defaults when unset.
                    "temperature": float(temperature) if sampling else 0.0,
                }
                if sampling:
                    kwargs["top_p"] = float(top_p)
                result = generate(self.model, self.processor, prompt=prompt, **kwargs)
                text = result.text if hasattr(result, "text") else str(result)
            else:
                from mlx_lm import generate

                kwargs = {"max_tokens": int(max_new_tokens), "verbose": False}
                try:
                    from mlx_lm.sample_utils import make_sampler

                    kwargs["sampler"] = make_sampler(
                        temp=float(temperature) if sampling else 0.0,
                        top_p=float(top_p) if sampling else 1.0,
                    )
                except ImportError:
                    if sampling:
                        kwargs["temp"] = float(temperature)
                        kwargs["top_p"] = float(top_p)
                text = generate(self.model, self.tok, prompt=prompt, **kwargs)
            outputs.append(text.strip())
        return outputs

    def generate_n(
        self,
        batch: list[list[dict[str, str]]],
        *,
        n: int = 1,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_input_tokens: int | None = None,
    ) -> list[list[str]]:
        n = max(1, int(n))
        expanded = [msgs for msgs in batch for _ in range(n)]
        flat = self.generate_messages(
            expanded,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            max_input_tokens=max_input_tokens,
        )
        return [flat[i * n : (i + 1) * n] for i in range(len(batch))]

    def close(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        try:
            self._mx.clear_cache()
        except Exception as exc:
            log.debug("MLX cache clear failed: %s", exc)


def make_engine(
    cfg: RSIConfig, model_name: str | None = None
) -> HFEngine | VLLMEngine | MLXEngine:
    name = model_name or cfg.base_model
    if is_mlx_checkpoint(name):
        try:
            return MLXEngine(name, cfg)
        except Exception as exc:
            log.warning("MLX checkpoint load failed (%s); trying transformers", exc)
    if cfg.generate.backend == "vllm" and (
        not _is_adapter_dir(name) or cfg.generate.lora_hot_swap
    ):
        try:
            return VLLMEngine(name, cfg)
        except Exception as exc:
            log.warning("vLLM backend failed (%s); falling back to transformers", exc)
    return HFEngine(name, cfg)
