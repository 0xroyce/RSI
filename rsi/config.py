from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml


class ConfigError(ValueError):
    """Raised when the YAML config has unknown keys or invalid values."""


@dataclass
class ChatCfg:
    # Keep this identical for training, generation, judging and serving.
    system_prompt: str | None = None
    # Qwen3.5/Qwen3.8/Qwen4 hybrid models: pick one mode and stay in it everywhere.
    enable_thinking: bool | None = None
    # xhigh | high | medium | low | none (model-dependent)
    reasoning_effort: str | None = None


@dataclass
class GenerateCfg:
    backend: str = "hf"  # hf | vllm
    num_samples: int = 6
    temperature: float = 0.8
    top_p: float = 0.95
    max_new_tokens: int = 1024
    batch_size: int = 8
    max_input_tokens: int = 3072
    dtype: str = "auto"  # auto | bfloat16 | float16 | float32
    trust_remote_code: bool = False
    # vLLM 10x throughput knobs: KV prefix caching + in-memory LoRA hot-swapping.
    enable_prefix_caching: bool = True
    lora_hot_swap: bool = True
    max_lora_rank: int = 64
    gpu_memory_utilization: float = 0.85


@dataclass
class JudgeCfg:
    # same = reuse the generator; base = pin the original base model; or an HF id/path
    model: str = "same"
    # Optional separate fixed judge for held-out eval & rollback (e.g. "base").
    eval_model: str | None = None
    # Keep eval judge blind to reference answers by default so calibration AUC is honest.
    eval_show_reference: bool = False
    temperature: float = 0.0
    max_new_tokens: int = 512
    # Judge prompts are longer than task prompts; do not reuse generate.max_input_tokens.
    max_input_tokens: int = 4096
    swap_order: bool = True
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "correctness": 0.4,
            "completeness": 0.2,
            "directness": 0.2,
            "no_hedging": 0.2,
        }
    )
    extra_rubric: str = ""


@dataclass
class SelectCfg:
    top_k: int = 2
    min_score: float = 6.0
    max_samples: int = 1500
    min_preference_gap: float = 1.5
    max_preference_pairs: int = 300
    pairwise_verify: bool = True
    # Minimum share of each iteration's tasks drawn from grounded seed tasks.
    min_seed_ratio: float = 0.35
    grounded_bonus: float = 2.0


@dataclass
class ProposeCfg:
    enabled: bool = True
    num_tasks: int = 32
    temperature: float = 1.0
    top_p: float = 0.95
    max_new_tokens: int = 1536
    domain: str = "general reasoning, coding, and precise explanation tasks with checkable answers"
    difficulty_filter: bool = True
    difficulty_samples: int = 2
    min_mean_score: float = 3.5
    max_mean_score: float = 9.5
    similarity_threshold: float = 0.85


@dataclass
class RepairCfg:
    # Execution-feedback multi-turn repair -> single-shot SFT + surgical minimal-edit DPO.
    enabled: bool = False
    max_rounds: int = 2
    max_candidates_per_task: int = 2
    only_when_task_failed: bool = False
    temperature: float = 0.6
    surgical_dpo: bool = True


@dataclass
class SelfPlayCfg:
    # Absolute Zero Python-as-oracle self-play + adaptive frontier mutation.
    enabled: bool = False
    num_tasks: int = 16
    modes: list[str] = field(
        default_factory=lambda: ["deduction", "abduction", "induction"]
    )
    temperature: float = 0.9
    timeout: float = 4.0
    mutate_frontier: bool = True
    frontier_mutations: int = 6


@dataclass
class GatherCfg:
    # Opt-in external information gateway inside `iterate` (always usable via `rsi gather`).
    enabled: bool = False
    # Active sources: web | arxiv | wikipedia | github | urls | local
    sources: list[str] = field(
        default_factory=lambda: ["web", "arxiv", "wikipedia", "local"]
    )
    # auto | serpapi | tavily | brave | exa | serper | searxng
    # Web search ONLY runs if a matching API key/URL env var is set; otherwise skipped.
    web_provider: str = "auto"
    topics: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    local_paths: list[str] = field(default_factory=list)
    github_repos: list[str] = field(default_factory=list)
    # Generate targeted search queries from low-scoring/failed tasks of the prior iteration.
    from_failures: bool = True
    queries_per_iteration: int = 4
    max_results_per_source: int = 3
    max_docs: int = 8
    tasks_per_doc: int = 2
    max_tasks: int = 12
    max_excerpt_chars: int = 3000
    fetch_web_pages: bool = False
    # Context distillation: show fetched source excerpt during gathered rollouts & judging,
    # then strip it from SFT/DPO prompts so the weights internalize the new knowledge.
    distill_open_book: bool = True
    timeout: int = 15


@dataclass
class DataCfg:
    seed: str = "data/seed.jsonl"
    eval: str = "data/eval.jsonl"
    # Optional locked test set evaluated once at run end (never touches rollback).
    test: str | None = None
    probes: str | None = "data/probes.jsonl"
    seed_split: str = "train"
    eval_split: str = "train"
    test_split: str = "train"
    probes_split: str | None = None
    prompt_field: str = "prompt"
    reference_field: str = "reference"
    general: str | None = None
    general_ratio: float = 0.15
    include_references: bool = True
    # Cap seed reference replay share when self-generated rows exist so references
    # never starve self-improvement data at large seed sizes.
    max_reference_ratio: float = 0.30
    eval_temperature: float = 0.0
    eval_max_new_tokens: int = 1024
    # Pass@k > 1 runs k sampled rollouts on checked eval tasks to separate capability
    # expansion from distribution sharpening.
    eval_pass_k: int = 1
    eval_pass_k_temperature: float = 0.7
    leakage_threshold: float = 0.70


@dataclass
class PreferenceCfg:
    enabled: bool = False
    method: str = "dpo"  # dpo | orpo
    beta: float = 0.1
    lr: float = 5e-6
    epochs: float = 1.0
    batch_size: int = 1
    grad_accum: int = 4
    max_length: int = 4096
    # Sample fresh on-policy rollouts from the post-SFT checkpoint before DPO so
    # preference pairs lie on pi_SFT instead of re-using memorized SFT rollouts.
    on_policy: bool = True
    on_policy_tasks: int = 16
    # IRPO/RPO NLL anchor weight on chosen responses (0.0 disables anchor).
    nll_alpha: float = 0.2


@dataclass
class RLVRCfg:
    # Online GRPO / DAPO reinforcement learning directly on deterministic verifiers + anti-refusal rewards.
    enabled: bool = False
    # after_sft = SFT warmup then GRPO; replace_sft = pure DeepSeek-R1-Zero online GRPO.
    mode: str = "after_sft"  # after_sft | replace_sft
    num_generations: int = 6
    max_completion_length: int = 1024
    temperature: float = 0.8
    top_p: float = 0.95
    beta: float = 0.0
    epsilon: float = 0.2
    epsilon_high: float | None = 0.28
    loss_type: str = "dapo"  # dapo | grpo | dr_grpo | bnpo
    scale_rewards: str = "group"  # group | batch | none
    lr: float = 5e-6
    epochs: float = 1.0
    max_steps: int = -1
    batch_size: int = 2
    grad_accum: int = 4
    use_vllm: bool = False
    refusal_penalty: float = 1.5
    hedge_penalty: float = 0.5
    format_bonus: float = 0.2
    checked_only: bool = True


@dataclass
class TrainCfg:
    backend: str = "auto"  # auto | unsloth | transformers
    resume_from: str = "base"  # base | current
    cumulative: bool = True  # replay best per-prompt selected data across iterations
    load_in_4bit: bool = False
    max_seq_length: int = 4096
    r: int = 32
    alpha: int = 16
    dropout: float = 0.0
    use_rslora: bool = True
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    epochs: float = 2.0
    # Optional fixed optimizer step cap (>0 matches compute across iterations).
    max_steps: int = -1
    lr: float = 2e-4
    batch_size: int = 2
    grad_accum: int = 4
    warmup_steps: int = 0
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    seed: int = 3407
    packing: bool = False
    mask_min: float = 0.15
    mask_max: float = 0.80
    merge: bool = True
    merge_method: str = "merged_16bit"
    instruction_part: str | None = None
    response_part: str | None = None
    keep_best: bool = True
    regression_tolerance: float = 0.0
    # Collapse and judge-health rollback guardrails.
    min_distinct_2: float = 0.25
    min_judge_parse_rate: float = 0.80
    max_probe_refusal_increase: float | None = None
    preference: PreferenceCfg = field(default_factory=PreferenceCfg)
    rlvr: RLVRCfg = field(default_factory=RLVRCfg)


@dataclass
class HubCfg:
    push: bool = False
    private: bool = True
    dataset_repo: str | None = None
    model_repo: str | None = None
    token_env: str = "HF_TOKEN"


@dataclass
class RSIConfig:
    run_name: str = "rsi-qwen3.5-4b"
    workdir: str = "runs"
    base_model: str = "unsloth/Qwen3.5-4B"
    iterations: int = 3
    tasks_per_iteration: int = 64
    seed: int = 3407
    chat: ChatCfg = field(default_factory=ChatCfg)
    generate: GenerateCfg = field(default_factory=GenerateCfg)
    judge: JudgeCfg = field(default_factory=JudgeCfg)
    select: SelectCfg = field(default_factory=SelectCfg)
    propose: ProposeCfg = field(default_factory=ProposeCfg)
    repair: RepairCfg = field(default_factory=RepairCfg)
    selfplay: SelfPlayCfg = field(default_factory=SelfPlayCfg)
    gather: GatherCfg = field(default_factory=GatherCfg)
    data: DataCfg = field(default_factory=DataCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    hub: HubCfg = field(default_factory=HubCfg)


def _build(cls: type, raw: Any) -> Any:
    if not is_dataclass(cls):
        return raw
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ConfigError(
            f"Expected a mapping for {cls.__name__}, got {type(raw).__name__}"
        )
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError(
            f"Unknown config key(s) for {cls.__name__}: {', '.join(unknown)}"
        )
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in raw:
            continue
        hint = hints[f.name]
        value = raw[f.name]
        if is_dataclass(hint):
            value = _build(hint, value)
        kwargs[f.name] = value
    return cls(**kwargs)


def load_config(
    path: str | Path,
    *,
    env_file: str | Path | None = None,
    use_env: bool = True,
) -> RSIConfig:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    cfg = _build(RSIConfig, raw)
    if use_env:
        from .env import apply_env_overrides, load_dotenv

        load_dotenv(env_file, config_path=path)
        apply_env_overrides(cfg)
    validate_config(cfg)
    return cfg


def validate_config(cfg: RSIConfig) -> None:
    errors: list[str] = []
    if not cfg.base_model.strip():
        errors.append("base_model must not be empty")
    if cfg.iterations < 0:
        errors.append("iterations must be >= 0")
    if cfg.tasks_per_iteration < 1:
        errors.append("tasks_per_iteration must be >= 1")
    if cfg.generate.num_samples < 1:
        errors.append("generate.num_samples must be >= 1")
    if cfg.generate.batch_size < 1:
        errors.append("generate.batch_size must be >= 1")
    if cfg.generate.max_new_tokens < 1:
        errors.append("generate.max_new_tokens must be >= 1")
    if cfg.generate.temperature < 0:
        errors.append("generate.temperature must be >= 0")
    if not (0 < cfg.generate.top_p <= 1):
        errors.append("generate.top_p must be in (0, 1]")
    if cfg.select.top_k < 1:
        errors.append("select.top_k must be >= 1")
    if cfg.select.top_k > cfg.generate.num_samples:
        errors.append("select.top_k cannot exceed generate.num_samples")
    if cfg.select.max_samples < 1:
        errors.append("select.max_samples must be >= 1")
    if not (0 <= cfg.select.min_seed_ratio <= 1):
        errors.append("select.min_seed_ratio must be in [0, 1]")
    if cfg.propose.enabled and cfg.propose.num_tasks < 1:
        errors.append("propose.num_tasks must be >= 1 when propose.enabled is true")
    if cfg.propose.min_mean_score > cfg.propose.max_mean_score:
        errors.append("propose.min_mean_score cannot exceed propose.max_mean_score")
    valid_gather_sources = {"web", "arxiv", "wikipedia", "github", "urls", "local"}
    bad_sources = sorted(
        {str(s).strip().lower() for s in cfg.gather.sources} - valid_gather_sources
    )
    if bad_sources:
        errors.append(
            f"gather.sources contains unknown source(s): {', '.join(bad_sources)}"
        )
    valid_web_providers = {
        "auto",
        "serpapi",
        "tavily",
        "brave",
        "exa",
        "serper",
        "searxng",
    }
    if cfg.gather.web_provider.strip().lower() not in valid_web_providers:
        errors.append(
            "gather.web_provider must be auto, serpapi, tavily, brave, exa, serper or searxng"
        )
    if cfg.gather.queries_per_iteration < 1:
        errors.append("gather.queries_per_iteration must be >= 1")
    if cfg.gather.max_results_per_source < 1:
        errors.append("gather.max_results_per_source must be >= 1")
    if cfg.gather.max_docs < 1:
        errors.append("gather.max_docs must be >= 1")
    if cfg.gather.tasks_per_doc < 1:
        errors.append("gather.tasks_per_doc must be >= 1")
    if cfg.gather.max_tasks < 1:
        errors.append("gather.max_tasks must be >= 1")
    if cfg.gather.max_excerpt_chars < 200:
        errors.append("gather.max_excerpt_chars must be >= 200")
    if cfg.gather.timeout < 1:
        errors.append("gather.timeout must be >= 1")
    if cfg.repair.max_rounds < 1:
        errors.append("repair.max_rounds must be >= 1")
    if cfg.repair.max_candidates_per_task < 1:
        errors.append("repair.max_candidates_per_task must be >= 1")
    if cfg.repair.temperature < 0:
        errors.append("repair.temperature must be >= 0")
    valid_sp_modes = {"deduction", "abduction", "induction"}
    bad_sp = sorted(
        {str(m).strip().lower() for m in cfg.selfplay.modes} - valid_sp_modes
    )
    if bad_sp:
        errors.append(
            f"selfplay.modes contains unknown mode(s): {', '.join(bad_sp)}"
        )
    if cfg.selfplay.num_tasks < 1:
        errors.append("selfplay.num_tasks must be >= 1")
    if cfg.selfplay.timeout <= 0:
        errors.append("selfplay.timeout must be > 0")
    if cfg.train.rlvr.mode not in {"after_sft", "replace_sft"}:
        errors.append("train.rlvr.mode must be after_sft or replace_sft")
    if cfg.train.rlvr.num_generations < 2:
        errors.append("train.rlvr.num_generations must be >= 2")
    if cfg.train.rlvr.max_completion_length < 32:
        errors.append("train.rlvr.max_completion_length must be >= 32")
    if cfg.train.rlvr.lr <= 0:
        errors.append("train.rlvr.lr must be > 0")
    if cfg.train.rlvr.epochs <= 0:
        errors.append("train.rlvr.epochs must be > 0")
    if cfg.train.rlvr.beta < 0:
        errors.append("train.rlvr.beta must be >= 0")
    if cfg.train.rlvr.loss_type not in {"dapo", "grpo", "dr_grpo", "bnpo"}:
        errors.append("train.rlvr.loss_type must be dapo, grpo, dr_grpo or bnpo")
    if not (0.1 <= cfg.generate.gpu_memory_utilization <= 0.98):
        errors.append("generate.gpu_memory_utilization must be in [0.1, 0.98]")
    if cfg.generate.max_lora_rank < 1:
        errors.append("generate.max_lora_rank must be >= 1")
    if not (0 <= cfg.data.general_ratio < 1):
        errors.append("data.general_ratio must be in [0, 1)")
    if not (0 <= cfg.data.max_reference_ratio <= 1):
        errors.append("data.max_reference_ratio must be in [0, 1]")
    if cfg.data.eval_pass_k < 1:
        errors.append("data.eval_pass_k must be >= 1")
    if not (0 < cfg.data.leakage_threshold <= 1):
        errors.append("data.leakage_threshold must be in (0, 1]")
    if cfg.train.backend not in {"auto", "unsloth", "transformers"}:
        errors.append("train.backend must be auto, unsloth or transformers")
    if cfg.train.resume_from not in {"base", "current"}:
        errors.append("train.resume_from must be base or current")
    if cfg.train.preference.method not in {"dpo", "orpo"}:
        errors.append("train.preference.method must be dpo or orpo")
    if cfg.train.preference.beta <= 0:
        errors.append("train.preference.beta must be > 0")
    if cfg.train.preference.lr <= 0:
        errors.append("train.preference.lr must be > 0")
    if cfg.train.preference.epochs <= 0:
        errors.append("train.preference.epochs must be > 0")
    if cfg.train.preference.nll_alpha < 0:
        errors.append("train.preference.nll_alpha must be >= 0")
    if cfg.generate.backend not in {"hf", "vllm"}:
        errors.append("generate.backend must be hf or vllm")
    if cfg.generate.dtype not in {"auto", "bfloat16", "float16", "float32"}:
        errors.append("generate.dtype must be auto, bfloat16, float16 or float32")
    if (
        not cfg.judge.weights
        or any(value < 0 for value in cfg.judge.weights.values())
        or sum(cfg.judge.weights.values()) <= 0
    ):
        errors.append(
            "judge.weights must contain non-negative weights with positive sum"
        )
    if cfg.train.merge and cfg.train.merge_method not in {
        "merged_16bit",
        "merged_4bit",
    }:
        errors.append("train.merge_method must be merged_16bit or merged_4bit")
    if cfg.train.r < 1:
        errors.append("train.r must be >= 1")
    if cfg.train.lr <= 0:
        errors.append("train.lr must be > 0")
    if cfg.train.batch_size < 1:
        errors.append("train.batch_size must be >= 1")
    if cfg.train.grad_accum < 1:
        errors.append("train.grad_accum must be >= 1")
    if cfg.train.epochs <= 0:
        errors.append("train.epochs must be > 0")
    if cfg.train.warmup_steps < 0:
        errors.append("train.warmup_steps must be >= 0")
    if not (0 <= cfg.train.warmup_ratio < 1):
        errors.append("train.warmup_ratio must be in [0, 1)")
    if cfg.train.regression_tolerance < 0:
        errors.append("train.regression_tolerance must be >= 0")
    if not (0 <= cfg.train.min_distinct_2 <= 1):
        errors.append("train.min_distinct_2 must be in [0, 1]")
    if not (0 <= cfg.train.min_judge_parse_rate <= 1):
        errors.append("train.min_judge_parse_rate must be in [0, 1]")
    if cfg.judge.max_new_tokens < 128:
        errors.append("judge.max_new_tokens must be >= 128")
    if cfg.judge.max_input_tokens < 512:
        errors.append("judge.max_input_tokens must be >= 512")
    if cfg.train.max_seq_length < 512:
        errors.append("train.max_seq_length must be >= 512")
    if cfg.train.preference.max_length < 512:
        errors.append("train.preference.max_length must be >= 512")
    if not (0 <= cfg.train.mask_min < cfg.train.mask_max <= 1):
        errors.append("train.mask_min/max must be a valid range within [0, 1]")
    if cfg.hub.push and not (cfg.hub.dataset_repo or cfg.hub.model_repo):
        errors.append(
            "hub.dataset_repo or hub.model_repo is required when hub.push is true"
        )
    if errors:
        raise ConfigError("Invalid config:\n- " + "\n- ".join(errors))


def config_dict(cfg: RSIConfig) -> dict[str, Any]:
    return asdict(cfg)


def config_hash(cfg: RSIConfig) -> str:
    payload = yaml.safe_dump(config_dict(cfg), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def save_config(cfg: RSIConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config_dict(cfg), sort_keys=False))
