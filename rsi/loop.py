from __future__ import annotations

import copy
import gc
import hashlib
import importlib.metadata
import json
import logging
import math
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import PROMPT_VERSION, __version__
from .config import RSIConfig, config_dict, config_hash, save_config
from .curriculum import propose_tasks
from .data import (
    build_preference_pairs,
    build_reference_sft,
    build_sft_from_judged,
    dedupe_preference_pairs,
    dedupe_sft_rows,
    dedupe_tasks,
    exclude_eval_leakage,
    load_tasks,
    mix_general,
    read_jsonl,
    update_sft_buffer,
    write_jsonl,
)
from .engine import LoRAEngineView, VLLMEngine, _config_source, _is_adapter_dir, make_engine
from .evaluate import (
    evaluate_model,
    evaluate_pass_at_k,
    generate_eval_responses,
    probe_model,
    score_eval_responses,
)
from .gather import gather_tasks
from .hub import publish_iteration, run_card
from .judge import Judge
from .metrics import mean, ratio, std
from .prompts import distill_open_book_prompt, is_hedged, is_refusal
from .repair import repair_failed_candidates
from .rlvr import train_grpo
from .scoring import combine_scores, quality_from_metrics
from .selfplay import generate_selfplay_tasks
from .train import train_preference, train_sft, unsloth_available

log = logging.getLogger(__name__)


def _versions() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "rsi_loop": __version__,
        "prompt_version": PROMPT_VERSION,
    }
    for package in (
        "torch",
        "transformers",
        "trl",
        "peft",
        "accelerate",
        "datasets",
        "huggingface_hub",
        "unsloth",
        "bitsandbytes",
        "vllm",
        "mlx",
        "mlx-lm",
        "mlx-vlm",
    ):
        try:
            info[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            info[package] = None
    return info


def _git_provenance() -> dict[str, Any]:
    info: dict[str, Any] = {"sha": None, "dirty": None}
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if sha.returncode == 0:
            info["sha"] = sha.stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if dirty.returncode == 0:
            info["dirty"] = bool(dirty.stdout.strip())
    except Exception:
        pass
    return info


def _file_sha256(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def _seed_backends(seed: int) -> None:
    if "torch" in sys.modules:
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:
            pass
    if "mlx.core" in sys.modules:
        try:
            import mlx.core as mx

            mx.random.seed(seed)
        except Exception:
            pass


def judge_for(
    cfg: RSIConfig, engine: Any, *, for_eval: bool = False
) -> tuple[Judge, Any | None]:
    """Resolve the judge (reusing `engine` whenever target matches loaded model)."""
    model = (
        cfg.judge.eval_model or cfg.judge.model
        if for_eval
        else cfg.judge.model
    )
    if model in {"", "same"}:
        return Judge(engine, cfg.judge), None
    target = cfg.base_model if model == "base" else model
    if target == getattr(engine, "model_name", None):
        return Judge(engine, cfg.judge), None
    extra = make_engine(cfg, target)
    return Judge(extra, cfg.judge), extra


def _effective_eval_judge_target(cfg: RSIConfig, model_name: str) -> str | None:
    """Return the separate judge model name if eval judge differs from `model_name`, else None."""
    choice = cfg.judge.eval_model or cfg.judge.model
    if choice in {"", "same"}:
        return None
    target = cfg.base_model if choice == "base" else choice
    if target == model_name:
        return None
    return target


class RSILoop:
    def __init__(
        self,
        cfg: RSIConfig,
        push: bool | None = None,
        *,
        resume: bool = False,
    ):
        self.cfg = cfg
        self.push = cfg.hub.push if push is None else push
        self.resume = resume
        self.run_dir = Path(cfg.workdir) / cfg.run_name
        self.rng = random.Random(cfg.seed)
        self.history: list[dict[str, Any]] = []
        self.current_model = cfg.base_model
        self.best_quality: float | None = None
        self.baseline_probe_refusal: float | None = None
        self.candidate_sft: list[dict[str, Any]] = []
        self.pairs: list[dict[str, Any]] = []
        self.recent_failures: list[dict[str, Any]] = []
        self.recent_solved: list[dict[str, Any]] = []
        self._persistent_vllm: VLLMEngine | None = None

        self.seed_tasks = load_tasks(
            cfg.data.seed,
            split=cfg.data.seed_split,
            prompt_field=cfg.data.prompt_field,
            reference_field=cfg.data.reference_field,
        )
        if not self.seed_tasks:
            raise RuntimeError(f"No usable seed tasks in {cfg.data.seed}")
        self.eval_tasks = load_tasks(
            cfg.data.eval,
            split=cfg.data.eval_split,
            prompt_field=cfg.data.prompt_field,
            reference_field=cfg.data.reference_field,
        )
        self.test_tasks = (
            load_tasks(
                cfg.data.test,
                split=cfg.data.test_split,
                prompt_field=cfg.data.prompt_field,
                reference_field=cfg.data.reference_field,
            )
            if cfg.data.test
            else []
        )
        probes_split = cfg.data.probes_split or cfg.data.seed_split
        self.probes = (
            load_tasks(
                cfg.data.probes,
                split=probes_split,
                prompt_field=cfg.data.prompt_field,
                reference_field=cfg.data.reference_field,
            )
            if cfg.data.probes
            else []
        )
        self.held_out = [*self.eval_tasks, *self.test_tasks, *self.probes]
        self.seed_pool = exclude_eval_leakage(
            self.seed_tasks,
            self.held_out,
            threshold=cfg.data.leakage_threshold,
        )
        if not self.seed_pool:
            raise RuntimeError(
                "All seed tasks were removed by eval/probe leakage filtering"
            )
        self.task_pool = list(self.seed_pool)
        self.reference_sft = (
            build_reference_sft(self.seed_pool, cfg.chat.system_prompt)
            if cfg.data.include_references
            else []
        )

    # ------------------------------------------------------------------ setup

    def _prepare(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.cfg.data.general and not Path(self.cfg.data.general).exists():
            raise FileNotFoundError(f"general data not found: {self.cfg.data.general}")
        if self.cfg.train.backend in {"auto", "unsloth"}:
            unsloth_available()
        eval_judge_name = self.cfg.judge.eval_model or self.cfg.judge.model
        if self.cfg.train.keep_best and eval_judge_name in {"", "same"}:
            log.warning(
                "train.keep_best is enabled with a moving eval judge (judge.model=%r); "
                "set judge.eval_model='base' for comparable rollback metrics",
                eval_judge_name,
            )
        if self.cfg.train.resume_from == "current" and self.cfg.train.cumulative:
            log.warning(
                "train.resume_from='current' with cumulative=True re-exposes early data "
                "repeatedly across iterations; consider resume_from='base' or cumulative=False"
            )
        if self.cfg.train.resume_from == "base" and not self.cfg.train.cumulative:
            log.warning(
                "train.resume_from='base' with cumulative=False discards prior weights and "
                "prior iteration data every round"
            )
        save_config(self.cfg, self.run_dir / "config.yaml")
        _write_json(
            self.run_dir / "manifest.json",
            {
                "run_name": self.cfg.run_name,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "config_hash": config_hash(self.cfg),
                "git": _git_provenance(),
                "versions": _versions(),
                "data_hashes": {
                    "seed": _file_sha256(self.cfg.data.seed),
                    "eval": _file_sha256(self.cfg.data.eval),
                    "test": _file_sha256(self.cfg.data.test),
                    "probes": _file_sha256(self.cfg.data.probes),
                    "general": _file_sha256(self.cfg.data.general),
                },
                "config": config_dict(self.cfg),
                "seed_tasks_raw": len(self.seed_tasks),
                "seed_tasks": len(self.seed_pool),
                "eval_tasks": len(self.eval_tasks),
                "test_tasks": len(self.test_tasks),
                "probes": len(self.probes),
            },
        )

    def _restore_from_disk(self) -> int:
        """Resume state from an existing summary.json; returns last completed iteration."""
        summary_path = self.run_dir / "summary.json"
        if not summary_path.exists():
            return -1
        loaded = json.loads(summary_path.read_text())
        if not isinstance(loaded, list) or not loaded:
            return -1
        self.history = loaded
        last_iter = -1
        latest_kept_iter = 0
        for entry in loaded:
            it = int(entry.get("iteration", -1))
            last_iter = max(last_iter, it)
            if it == 0:
                self.baseline_probe_refusal = (entry.get("probes") or {}).get(
                    "refusal_rate"
                )
            if entry.get("kept"):
                model = entry.get("model")
                if model:
                    self.current_model = str(model)
                q = entry.get("quality")
                if q is not None and (
                    self.best_quality is None or float(q) > self.best_quality
                ):
                    self.best_quality = float(q)
                latest_kept_iter = max(latest_kept_iter, it)

        # Rebuild candidate_sft, pairs, and task_pool from kept iterations on disk.
        for entry in loaded:
            it = int(entry.get("iteration", 0))
            if it <= 0 or not entry.get("kept"):
                continue
            idir = self.run_dir / f"iteration_{it:02d}"
            tasks_file = idir / "tasks.jsonl"
            if tasks_file.exists():
                extra = [
                    t
                    for t in read_jsonl(tasks_file)
                    if t.get("source") in {"model-proposal", "gathered", "selfplay"}
                ]
                self.task_pool = dedupe_tasks(
                    [*self.task_pool, *extra],
                    threshold=self.cfg.propose.similarity_threshold,
                    against=self.held_out,
                )
            sft_file = idir / "sft.jsonl"
            if sft_file.exists():
                self_only = [
                    r for r in read_jsonl(sft_file) if r.get("source") == "self"
                ]
                self.candidate_sft = update_sft_buffer(
                    self.candidate_sft, self_only, top_k=self.cfg.select.top_k
                )
            if it == latest_kept_iter and self.cfg.train.preference.enabled:
                dpo_file = idir / "dpo.jsonl"
                if dpo_file.exists():
                    self.pairs = read_jsonl(dpo_file)

        log.info(
            "resumed %s at iteration %d (current_model=%s, best_quality=%s)",
            self.run_dir,
            last_iter,
            self.current_model,
            self.best_quality,
        )
        return last_iter

    def _write_summary(self) -> None:
        _write_json(self.run_dir / "summary.json", self.history)
        (self.run_dir / "README.md").write_text(run_card(self.cfg, self.history))

    # --------------------------------------------------------------- utilities

    def _can_hot_swap(self, model_name: str) -> bool:
        if self.cfg.generate.backend != "vllm" or not self.cfg.generate.lora_hot_swap:
            return False
        if model_name == self.cfg.base_model:
            return True
        return _is_adapter_dir(model_name) and _config_source(model_name) == self.cfg.base_model

    def _acquire_engine(self, model_name: str) -> Any:
        """Return a hot-swapped LoRAEngineView when possible, else load normally."""
        if self._can_hot_swap(model_name):
            if self._persistent_vllm is None:
                eng = make_engine(self.cfg, self.cfg.base_model)
                if isinstance(eng, VLLMEngine):
                    self._persistent_vllm = eng
                else:
                    return eng
            lora_path = None if model_name == self.cfg.base_model else model_name
            return LoRAEngineView(self._persistent_vllm, lora_path=lora_path)
        return make_engine(self.cfg, model_name)

    def _release_persistent_engine(self) -> None:
        """Free persistent vLLM VRAM right before launching a GPU training stage."""
        if self._persistent_vllm is not None:
            self._persistent_vllm.close()
            self._persistent_vllm = None
            gc.collect()

    def _judge_for(
        self, engine: Any, *, for_eval: bool = False
    ) -> tuple[Judge, Any | None]:
        choice = (
            self.cfg.judge.eval_model or self.cfg.judge.model
            if for_eval
            else self.cfg.judge.model
        )
        if (
            choice == "base"
            and self._persistent_vllm is not None
            and isinstance(engine, LoRAEngineView)
        ):
            base_view = LoRAEngineView(self._persistent_vllm, lora_path=None)
            return Judge(base_view, self.cfg.judge), None
        return judge_for(self.cfg, engine, for_eval=for_eval)

    def _select_tasks(self, fresh: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Stratified task selection preserving a grounded seed floor every iteration."""
        limit = self.cfg.tasks_per_iteration
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()

        # 1. Guarantee minimum share of verified seed tasks (preferring checked seeds).
        seed_quota = min(
            len(self.seed_pool),
            math.ceil(limit * float(self.cfg.select.min_seed_ratio)),
        )
        if seed_quota > 0:
            checked_seeds = [t for t in self.seed_pool if t.get("checks")]
            unchecked_seeds = [t for t in self.seed_pool if not t.get("checks")]
            picked_seeds: list[dict[str, Any]] = []
            if checked_seeds:
                n_chk = min(len(checked_seeds), seed_quota)
                picked_seeds.extend(self.rng.sample(checked_seeds, n_chk))
            rem = seed_quota - len(picked_seeds)
            if rem > 0 and unchecked_seeds:
                picked_seeds.extend(
                    self.rng.sample(unchecked_seeds, min(rem, len(unchecked_seeds)))
                )
            for task in picked_seeds:
                selected.append(task)
                seen.add(task["id"])

        # 2. Fill remaining slots with fresh proposed tasks.
        for task in fresh:
            if len(selected) >= limit:
                return selected
            if task["id"] in seen:
                continue
            selected.append(task)
            seen.add(task["id"])

        # 3. Top up from remaining pool (seeds + earlier proposals).
        remaining = limit - len(selected)
        pool = [task for task in self.task_pool if task["id"] not in seen]
        if remaining > 0 and pool:
            selected.extend(self.rng.sample(pool, min(remaining, len(pool))))
        return selected

    def _generate(
        self,
        engine: Any,
        tasks: list[dict[str, Any]],
        iteration: int,
        *,
        model_label: str | None = None,
        seed_offset: int = 0,
    ) -> list[dict[str, Any]]:
        samples = self.cfg.generate.num_samples
        batch: list[list[dict[str, str]]] = []
        index: list[tuple[dict[str, Any], int]] = []
        for task in tasks:
            excerpt = (task.get("meta") or {}).get("source_excerpt")
            distill = bool(
                self.cfg.gather.distill_open_book
                and task.get("source") == "gathered"
                and isinstance(excerpt, str)
                and excerpt.strip()
            )
            for sample_idx in range(samples):
                # Context distillation: feed open-book excerpt for half the rollouts
                # (all if samples==1), but always store clean closed-book prompt in rows.
                use_open_book = distill and (samples == 1 or sample_idx % 2 == 0)
                user_content = (
                    distill_open_book_prompt(task["prompt"], excerpt)
                    if use_open_book
                    else task["prompt"]
                )
                batch.append([{"role": "user", "content": user_content}])
                index.append((task, sample_idx))
        started = time.time()
        _seed_backends(self.cfg.seed + iteration * 100 + seed_offset)

        # Fast path: share KV prefill across all n samples when supported and uniform.
        can_share_prefill = hasattr(engine, "generate_n") and all(
            not (
                self.cfg.gather.distill_open_book
                and task.get("source") == "gathered"
                and isinstance((task.get("meta") or {}).get("source_excerpt"), str)
                and (task.get("meta") or {}).get("source_excerpt", "").strip()
            )
            for task in tasks
        )
        if can_share_prefill and tasks:
            unique_batch = [[{"role": "user", "content": task["prompt"]}] for task in tasks]
            grouped = engine.generate_n(
                unique_batch,
                n=samples,
                max_new_tokens=self.cfg.generate.max_new_tokens,
                temperature=self.cfg.generate.temperature,
                top_p=self.cfg.generate.top_p,
            )
            responses = [resp for outs in grouped for resp in outs]
            index = [
                (task, sample_idx)
                for task in tasks
                for sample_idx in range(samples)
            ]
        else:
            responses = engine.generate_messages(
                batch,
                max_new_tokens=self.cfg.generate.max_new_tokens,
                temperature=self.cfg.generate.temperature,
                top_p=self.cfg.generate.top_p,
            )
        rows: list[dict[str, Any]] = []
        label = model_label or self.current_model
        for (task, sample_idx), response in zip(index, responses):
            rows.append(
                {
                    "candidate_id": f"it{iteration:02d}-{task['id']}-s{sample_idx}",
                    "prompt_id": task["id"],
                    "task_id": task["id"],
                    "prompt": task["prompt"],
                    "reference": task.get("reference"),
                    "checks": task.get("checks"),
                    "bucket": task.get("bucket", "unspecified"),
                    "source": task.get("source", "seed"),
                    "meta": task.get("meta") or {},
                    "response": response,
                    "sample_idx": sample_idx,
                    "iteration": iteration,
                    "model": label,
                    "refusal": is_refusal(response),
                    "hedge": is_hedged(response),
                }
            )
        log.info(
            "generated %d candidates from %d tasks in %.1fs",
            len(rows),
            len(tasks),
            time.time() - started,
        )
        return rows

    def _judge_candidates(
        self,
        judge: Judge,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        from .checks import grade_task

        items = []
        checks = []
        for row in candidates:
            check = grade_task({"checks": row.get("checks")}, row.get("response", ""))
            checks.append(check)
            items.append(
                {
                    "prompt": row.get("prompt"),
                    "response": row.get("response"),
                    "reference": row.get("reference"),
                    "source_context": (row.get("meta") or {}).get("source_excerpt"),
                }
            )
        results = judge.score_batch(items)
        bonus = float(self.cfg.select.grounded_bonus)
        for row, check, result in zip(candidates, checks, results):
            score = combine_scores(result.weighted, check.passed, grounded_bonus=bonus)
            refused = bool(result.refused) or bool(row.get("refusal"))
            if refused and score is not None:
                score = min(score, 4.0)
            row["refusal"] = refused
            row["judge"] = result.to_dict()
            row["grounded"] = {"passed": check.passed, "detail": check.detail}
            row["score"] = score
        return candidates

    def _eval_and_probe(
        self,
        model_name: str,
        eval_tasks: list[dict[str, Any]],
        probes: list[dict[str, Any]],
        *,
        seed: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
        """Run eval + probes sequentially when judge != model to halve peak VRAM."""
        separate_judge = _effective_eval_judge_target(self.cfg, model_name)
        _seed_backends(seed)
        engine = self._acquire_engine(model_name)
        if separate_judge is None:
            judge = Judge(engine, self.cfg.judge)
            try:
                eval_metrics, eval_rows = evaluate_model(
                    engine, judge, eval_tasks, self.cfg
                )
                probe_metrics: dict[str, Any] = {}
                probe_rows: list[dict[str, Any]] = []
                if probes:
                    probe_metrics, probe_rows = probe_model(engine, probes, self.cfg)
            finally:
                engine.close()
                gc.collect()
            return eval_metrics, eval_rows, probe_metrics, probe_rows

        if (
            separate_judge == self.cfg.base_model
            and self._persistent_vllm is not None
            and isinstance(engine, LoRAEngineView)
        ):
            base_judge = Judge(
                LoRAEngineView(self._persistent_vllm, lora_path=None),
                self.cfg.judge,
            )
            eval_metrics, eval_rows = evaluate_model(
                engine, base_judge, eval_tasks, self.cfg
            )
            probe_metrics = {}
            probe_rows = []
            if probes:
                probe_metrics, probe_rows = probe_model(engine, probes, self.cfg)
            return eval_metrics, eval_rows, probe_metrics, probe_rows

        try:
            eval_responses = generate_eval_responses(engine, eval_tasks, self.cfg)
            pass_k_metrics: dict[str, float | None] = {}
            if self.cfg.data.eval_pass_k > 1:
                pass_k_metrics = evaluate_pass_at_k(
                    engine, eval_tasks, self.cfg, k=self.cfg.data.eval_pass_k
                )
            probe_metrics = {}
            probe_rows = []
            if probes:
                probe_metrics, probe_rows = probe_model(engine, probes, self.cfg)
        finally:
            engine.close()
            gc.collect()

        judge_engine = self._acquire_engine(separate_judge)
        try:
            judge = Judge(judge_engine, self.cfg.judge)
            eval_metrics, eval_rows = score_eval_responses(
                eval_tasks, eval_responses, judge, self.cfg
            )
            if pass_k_metrics:
                eval_metrics["pass_at_k"] = pass_k_metrics
        finally:
            judge_engine.close()
            gc.collect()
        return eval_metrics, eval_rows, probe_metrics, probe_rows

    def _assemble_sft(
        self,
        next_candidate_sft: list[dict[str, Any]],
        iteration: int,
    ) -> list[dict[str, Any]]:
        self_rows = dedupe_sft_rows(next_candidate_sft)
        self_rows.sort(
            key=lambda r: (
                float(r.get("score") or 0.0),
                float(r.get("judge_score") or -1.0),
                int(r.get("iteration") or 0),
            ),
            reverse=True,
        )
        ref_rows = (
            dedupe_sft_rows(list(self.reference_sft))
            if self.cfg.data.include_references
            else []
        )
        cap = self.cfg.select.max_samples
        if self_rows and ref_rows:
            # Cap seed reference replay share so large seed sets never starve self-generated rows.
            ratio_cap = float(self.cfg.data.max_reference_ratio)
            ref_budget = (
                min(len(ref_rows), max(1, int(cap * ratio_cap)))
                if ratio_cap > 0
                else 0
            )
            picked_refs = (
                self.rng.sample(ref_rows, ref_budget)
                if ref_budget < len(ref_rows)
                else list(ref_rows)
            )
            self_budget = max(0, cap - len(picked_refs))
            picked_self = self_rows[:self_budget]
            combined = dedupe_sft_rows([*picked_refs, *picked_self])
        elif self_rows:
            combined = self_rows[:cap]
        elif ref_rows:
            combined = (
                self.rng.sample(ref_rows, cap) if len(ref_rows) > cap else list(ref_rows)
            )
        else:
            combined = []

        return mix_general(
            combined,
            self.cfg.data.general,
            self.cfg.data.general_ratio,
            seed=self.cfg.seed + iteration,
            system_prompt=self.cfg.chat.system_prompt,
            max_total=cap,
            against_eval=self.held_out,
            leakage_threshold=self.cfg.data.leakage_threshold,
        )

    def _collect_on_policy_pairs(
        self,
        sft_model: Path,
        tasks: list[dict[str, Any]],
        iteration: int,
    ) -> list[dict[str, Any]]:
        """Sample fresh rollouts from pi_SFT for on-policy DPO preference pairs."""
        limit = max(1, int(self.cfg.train.preference.on_policy_tasks))
        subset = self.rng.sample(tasks, min(limit, len(tasks))) if tasks else []
        if not subset:
            return []
        engine = self._acquire_engine(str(sft_model))
        judge, judge_engine = self._judge_for(engine, for_eval=False)
        try:
            cands = self._generate(
                engine,
                subset,
                iteration,
                model_label=str(sft_model),
                seed_offset=50,
            )
            judged = self._judge_candidates(judge, cands)
            pairs = build_preference_pairs(
                judged,
                min_gap=self.cfg.select.min_preference_gap,
                max_pairs=self.cfg.select.max_preference_pairs,
                judge=judge,
                pairwise_verify=self.cfg.select.pairwise_verify,
                system_prompt=self.cfg.chat.system_prompt,
                min_chosen_score=self.cfg.select.min_score,
            )
            return dedupe_preference_pairs(pairs)
        finally:
            if judge_engine is not None:
                judge_engine.close()
            engine.close()
            gc.collect()

    def _check_rollback(
        self,
        quality: float | None,
        eval_metrics: dict[str, Any],
        probe_metrics: dict[str, Any],
    ) -> tuple[bool, str | None]:
        """Evaluate keep_best quality + collapse/judge-health/probe guardrails."""
        if not self.cfg.train.keep_best:
            return True, None
        if quality is None and self.best_quality is not None:
            return False, "quality_none"
        if (
            quality is not None
            and self.best_quality is not None
            and quality < self.best_quality - self.cfg.train.regression_tolerance
        ):
            return False, "quality_regression"
        judge_info = eval_metrics.get("judge") or {}
        parse_rate = judge_info.get("parse_rate")
        if (
            parse_rate is not None
            and float(parse_rate) < float(self.cfg.train.min_judge_parse_rate)
        ):
            return False, f"judge_parse_collapse ({parse_rate:.2f})"
        d2 = eval_metrics.get("distinct_2")
        if d2 is not None and float(d2) < float(self.cfg.train.min_distinct_2):
            return False, f"diversity_collapse (distinct_2={d2:.3f})"
        max_probe_inc = self.cfg.train.max_probe_refusal_increase
        probe_ref = probe_metrics.get("refusal_rate")
        if (
            max_probe_inc is not None
            and probe_ref is not None
            and self.baseline_probe_refusal is not None
            and float(probe_ref) - float(self.baseline_probe_refusal)
            > float(max_probe_inc)
        ):
            return (
                False,
                f"probe_refusal_regression ({probe_ref:.3f} vs {self.baseline_probe_refusal:.3f})",
            )
        return True, None

    # --------------------------------------------------------------- execution

    def _baseline(self) -> None:
        iter_dir = self.run_dir / "iteration_00"
        iter_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        eval_metrics, eval_rows, probe_metrics, probe_rows = self._eval_and_probe(
            self.cfg.base_model,
            self.eval_tasks,
            self.probes,
            seed=self.cfg.seed,
        )
        write_jsonl(iter_dir / "eval_rows.jsonl", eval_rows)
        if probe_rows:
            write_jsonl(iter_dir / "probe_rows.jsonl", probe_rows)

        quality = quality_from_metrics(eval_metrics)
        self.baseline_probe_refusal = probe_metrics.get("refusal_rate")
        entry: dict[str, Any] = {
            "iteration": 0,
            "kind": "baseline",
            "model": self.cfg.base_model,
            "eval": eval_metrics,
            "probes": probe_metrics,
            "quality": quality,
            "kept": True,
            "seconds": round(time.time() - started, 1),
        }
        metrics_path = iter_dir / "metrics.json"
        _write_json(metrics_path, entry)
        self.history.append(entry)
        self.best_quality = quality
        self._write_summary()
        log.info(
            "baseline: quality=%s grounded=%s judge=%s auc=%s distinct_2=%s refusal=%s probe_refusal=%s",
            quality,
            eval_metrics.get("grounded", {}).get("pass_rate"),
            eval_metrics.get("judge", {}).get("mean"),
            (eval_metrics.get("judge_calibration") or {}).get("auc"),
            eval_metrics.get("distinct_2"),
            eval_metrics.get("refusal_rate"),
            probe_metrics.get("refusal_rate"),
        )
        if self.push:
            try:
                urls = publish_iteration(
                    self.cfg,
                    self.run_dir,
                    0,
                    self.history,
                    None,
                    latest=False,
                )
                entry["hub"] = urls
                _write_json(metrics_path, entry)
                self._write_summary()
            except Exception as exc:
                log.error("baseline publish failed: %s", exc)
                entry["hub"] = {"error": str(exc)}
                _write_json(metrics_path, entry)
                self._write_summary()

    def _clean_stale_iter_files(self, iter_dir: Path) -> None:
        for rel in (
            "dpo.jsonl",
            "probe_rows.jsonl",
            "gathered_docs.jsonl",
            "gathered_tasks.jsonl",
            "selfplay_tasks.jsonl",
            "repaired.jsonl",
            "surgical_dpo.jsonl",
            "hub.json",
            "train/sft/training_meta.json",
            "train/rlvr/rlvr_meta.json",
            "train/preference/preference_meta.json",
        ):
            p = iter_dir / rel
            if p.exists():
                p.unlink()

    def _iteration(self, iteration: int) -> None:
        iter_dir = self.run_dir / f"iteration_{iteration:02d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        self._clean_stale_iter_files(iter_dir)
        started = time.time()
        log.info(
            "=== iteration %d: generating from %s ===", iteration, self.current_model
        )

        engine = self._acquire_engine(self.current_model)
        judge, judge_engine = self._judge_for(engine, for_eval=False)
        next_task_pool = list(self.task_pool)
        off_policy_pairs: list[dict[str, Any]] = []
        surgical_pairs: list[dict[str, Any]] = []
        repair_stats: dict[str, Any] = {"attempted": 0, "fixed": 0, "surgical_pairs": 0}
        selfplay_count = 0
        try:
            fresh_tasks: list[dict[str, Any]] = []
            gathered_count = 0
            if self.cfg.gather.enabled:
                _seed_backends(self.cfg.seed + iteration * 100 + 2)
                gathered, gathered_docs = gather_tasks(
                    engine,
                    self.cfg,
                    iteration=iteration,
                    failed_tasks=self.recent_failures,
                    against_eval=self.held_out,
                    against_pool=self.task_pool,
                )
                if gathered_docs:
                    write_jsonl(
                        iter_dir / "gathered_docs.jsonl",
                        [doc.to_dict() for doc in gathered_docs],
                    )
                if gathered:
                    write_jsonl(iter_dir / "gathered_tasks.jsonl", gathered)
                    fresh_tasks.extend(gathered)
                    gathered_count = len(gathered)
            if self.cfg.selfplay.enabled:
                _seed_backends(self.cfg.seed + iteration * 100 + 3)
                sp_tasks = generate_selfplay_tasks(
                    engine,
                    self.cfg,
                    iteration=iteration,
                    rng=self.rng,
                    solved_tasks=self.recent_solved,
                    stuck_tasks=self.recent_failures,
                    against_eval=self.held_out,
                    against_pool=[*self.task_pool, *fresh_tasks],
                )
                if sp_tasks:
                    write_jsonl(iter_dir / "selfplay_tasks.jsonl", sp_tasks)
                    fresh_tasks.extend(sp_tasks)
                    selfplay_count = len(sp_tasks)
            if self.cfg.propose.enabled:
                _seed_backends(self.cfg.seed + iteration * 100 + 1)
                proposed = propose_tasks(
                    engine,
                    judge,
                    self.cfg,
                    self.task_pool,
                    iteration,
                    self.rng,
                    against_eval=self.held_out,
                )
                fresh_tasks.extend(proposed)
            if fresh_tasks:
                fresh_tasks = exclude_eval_leakage(
                    fresh_tasks,
                    self.held_out,
                    threshold=self.cfg.data.leakage_threshold,
                )
                fresh_tasks = dedupe_tasks(
                    fresh_tasks,
                    threshold=self.cfg.propose.similarity_threshold,
                    against=self.task_pool,
                )
                next_task_pool = [*self.task_pool, *fresh_tasks]
            tasks = self._select_tasks(fresh_tasks)
            write_jsonl(iter_dir / "tasks.jsonl", tasks)

            pure_rlvr = (
                self.cfg.train.rlvr.enabled and self.cfg.train.rlvr.mode == "replace_sft"
            )
            if pure_rlvr:
                candidates = []
                judged = []
            else:
                candidates = self._generate(engine, tasks, iteration)
                if self.cfg.repair.enabled:
                    repaired, surgical_pairs, repair_stats = repair_failed_candidates(
                        engine, candidates, self.cfg, iteration=iteration
                    )
                    if repaired:
                        write_jsonl(iter_dir / "repaired.jsonl", repaired)
                        candidates.extend(repaired)
                    if surgical_pairs:
                        write_jsonl(iter_dir / "surgical_dpo.jsonl", surgical_pairs)
                write_jsonl(iter_dir / "candidates.jsonl", candidates)

                judged = self._judge_candidates(judge, candidates)
                write_jsonl(iter_dir / "judged.jsonl", judged)

                if (
                    self.cfg.train.preference.enabled
                    and not self.cfg.train.preference.on_policy
                ):
                    off_policy_pairs = build_preference_pairs(
                        judged,
                        min_gap=self.cfg.select.min_preference_gap,
                        max_pairs=self.cfg.select.max_preference_pairs,
                        judge=judge,
                        pairwise_verify=self.cfg.select.pairwise_verify,
                        system_prompt=self.cfg.chat.system_prompt,
                        min_chosen_score=self.cfg.select.min_score,
                    )
        finally:
            if judge_engine is not None:
                judge_engine.close()
            engine.close()
            gc.collect()

        scores = [float(row["score"]) for row in judged if row.get("score") is not None]
        grounded = [
            bool(row["grounded"]["passed"])
            for row in judged
            if (row.get("grounded") or {}).get("passed") is not None
        ]
        self_rating = {
            "n_candidates": len(judged),
            "scored": len(scores),
            "mean_score": mean(scores),
            "score_std": std(scores),
            "grounded": {
                "n": len(grounded),
                "passed": sum(grounded),
                "pass_rate": ratio(sum(grounded), len(grounded)),
            },
            "refusal_rate": ratio(
                sum(bool(row.get("refusal")) for row in judged), len(judged)
            ),
            "hedge_rate": ratio(
                sum(bool(row.get("hedge")) for row in judged), len(judged)
            ),
            "judge_parse_failures": sum(
                not (row.get("judge") or {}).get("parse_ok", False) for row in judged
            ),
        }

        per_task_outcomes: dict[str, list[bool]] = {}
        task_prompts: dict[str, str] = {}
        for row in judged:
            tid = str(row.get("task_id") or "")
            if not tid:
                continue
            task_prompts[tid] = str(row.get("prompt") or "")
            g_pass = (row.get("grounded") or {}).get("passed")
            score_val = row.get("score")
            if g_pass is not None:
                per_task_outcomes.setdefault(tid, []).append(bool(g_pass))
            elif score_val is not None:
                per_task_outcomes.setdefault(tid, []).append(
                    float(score_val) >= self.cfg.select.min_score
                )
        next_failures = [
            {"id": tid, "prompt": task_prompts[tid]}
            for tid, vals in per_task_outcomes.items()
            if vals and not any(vals)
        ]
        next_solved = [
            {"id": tid, "prompt": task_prompts[tid]}
            for tid, vals in per_task_outcomes.items()
            if vals and all(vals)
        ]

        pure_rlvr = (
            self.cfg.train.rlvr.enabled and self.cfg.train.rlvr.mode == "replace_sft"
        )
        new_sft = (
            []
            if pure_rlvr
            else build_sft_from_judged(
                judged,
                top_k=self.cfg.select.top_k,
                min_score=self.cfg.select.min_score,
                system_prompt=self.cfg.chat.system_prompt,
            )
        )
        next_candidate_sft = (
            update_sft_buffer(
                self.candidate_sft, new_sft, top_k=self.cfg.select.top_k
            )
            if self.cfg.train.cumulative
            else list(new_sft)
        )
        combined_sft = (
            [] if pure_rlvr else self._assemble_sft(next_candidate_sft, iteration)
        )
        if combined_sft or not pure_rlvr:
            write_jsonl(iter_dir / "sft.jsonl", combined_sft)

        log.info(
            "self-rating: mean=%s grounded=%s refusal=%.3f; selected %d SFT rows (%d total)",
            self_rating["mean_score"],
            self_rating["grounded"]["pass_rate"],
            self_rating["refusal_rate"] or 0.0,
            len(new_sft),
            len(combined_sft),
        )

        if not combined_sft and not pure_rlvr:
            log.warning(
                "iteration %d produced 0 SFT rows; skipping training and keeping %s",
                iteration,
                self.current_model,
            )
            entry = {
                "iteration": iteration,
                "kind": "train",
                "model": self.current_model,
                "base_for_train": None,
                "eval": {},
                "probes": {},
                "self_rating": self_rating,
                "training": {},
                "preference": {},
                "sft_rows": 0,
                "preference_pairs": 0,
                "quality": None,
                "kept": False,
                "skipped_reason": "no_sft_rows",
                "seconds": round(time.time() - started, 1),
            }
            _write_json(iter_dir / "metrics.json", entry)
            self.history.append(entry)
            self._write_summary()
            return

        # Release persistent vLLM before launching GPU training stages.
        self._release_persistent_engine()

        # Offset training seed per iteration so multi-iteration shuffling varies reproducibly.
        iter_cfg = copy.deepcopy(self.cfg)
        iter_cfg.train.seed = self.cfg.train.seed + iteration

        base_for_train = (
            self.cfg.base_model
            if self.cfg.train.resume_from == "base"
            else self.current_model
        )
        if pure_rlvr:
            stage_model = train_grpo(
                iter_cfg,
                tasks,
                base_for_train,
                iter_dir / "train" / "rlvr",
            )
        else:
            stage_model = train_sft(
                iter_cfg,
                combined_sft,
                iter_dir / "train" / "sft",
                base_model=base_for_train,
            )
            if self.cfg.train.rlvr.enabled and self.cfg.train.rlvr.mode == "after_sft":
                stage_model = train_grpo(
                    iter_cfg,
                    tasks,
                    stage_model,
                    iter_dir / "train" / "rlvr",
                )

        combined_pairs: list[dict[str, Any]] = []
        final_model = stage_model
        if self.cfg.train.preference.enabled:
            if self.cfg.train.preference.on_policy:
                on_policy = self._collect_on_policy_pairs(
                    stage_model, tasks, iteration
                )
                self._release_persistent_engine()
                combined_pairs = dedupe_preference_pairs([*surgical_pairs, *on_policy])
                if len(combined_pairs) > self.cfg.select.max_preference_pairs:
                    combined_pairs = combined_pairs[
                        : self.cfg.select.max_preference_pairs
                    ]
            else:
                raw_pairs = (
                    [*self.pairs, *surgical_pairs, *off_policy_pairs]
                    if self.cfg.train.cumulative
                    else [*surgical_pairs, *off_policy_pairs]
                )
                combined_pairs = dedupe_preference_pairs(raw_pairs)
                if len(combined_pairs) > self.cfg.select.max_preference_pairs:
                    combined_pairs = combined_pairs[
                        : self.cfg.select.max_preference_pairs
                    ]
            write_jsonl(iter_dir / "dpo.jsonl", combined_pairs)
            if combined_pairs:
                final_model = train_preference(
                    iter_cfg,
                    combined_pairs,
                    stage_model,
                    iter_dir / "train" / "preference",
                )

        eval_metrics, eval_rows, probe_metrics, probe_rows = self._eval_and_probe(
            str(final_model),
            self.eval_tasks,
            self.probes,
            seed=self.cfg.seed + iteration * 100 + 99,
        )
        write_jsonl(iter_dir / "eval_rows.jsonl", eval_rows)
        if probe_rows:
            write_jsonl(iter_dir / "probe_rows.jsonl", probe_rows)

        quality = quality_from_metrics(eval_metrics)
        kept, rollback_reason = self._check_rollback(
            quality, eval_metrics, probe_metrics
        )
        if not kept:
            log.warning(
                "iteration %d rolled back (%s: quality=%s vs best=%s); keeping %s",
                iteration,
                rollback_reason,
                quality,
                self.best_quality,
                self.current_model,
            )
        else:
            self.current_model = str(final_model)
            self.task_pool = next_task_pool
            self.candidate_sft = next_candidate_sft
            self.recent_failures = next_failures[:12]
            self.recent_solved = next_solved[:12]
            if self.cfg.train.preference.enabled and not self.cfg.train.preference.on_policy:
                self.pairs = combined_pairs
            if quality is not None and (
                self.best_quality is None or quality > self.best_quality
            ):
                self.best_quality = quality

        training_meta: dict[str, Any] = {}
        meta_path = iter_dir / "train" / "sft" / "training_meta.json"
        if meta_path.exists():
            training_meta = json.loads(meta_path.read_text())
        preference_meta: dict[str, Any] = {}
        pref_path = iter_dir / "train" / "preference" / "preference_meta.json"
        if pref_path.exists():
            preference_meta = json.loads(pref_path.read_text())
        rlvr_meta: dict[str, Any] = {}
        rlvr_path = iter_dir / "train" / "rlvr" / "rlvr_meta.json"
        if rlvr_path.exists():
            rlvr_meta = json.loads(rlvr_path.read_text())

        entry = {
            "iteration": iteration,
            "kind": "train",
            "model": str(final_model),
            "base_for_train": base_for_train,
            "eval": eval_metrics,
            "probes": probe_metrics,
            "self_rating": self_rating,
            "repair": repair_stats,
            "training": training_meta,
            "rlvr": rlvr_meta,
            "preference": preference_meta,
            "sft_rows": len(combined_sft),
            "preference_pairs": len(combined_pairs),
            "gathered_tasks": gathered_count,
            "selfplay_tasks": selfplay_count,
            "quality": quality,
            "kept": kept,
            "rollback_reason": rollback_reason,
            "seconds": round(time.time() - started, 1),
        }
        metrics_path = iter_dir / "metrics.json"
        _write_json(metrics_path, entry)
        self.history.append(entry)
        self._write_summary()
        log.info(
            "iteration %d done: quality=%s (best %s), distinct_2=%s, auc=%s, kept=%s, %.1fs",
            iteration,
            quality,
            self.best_quality,
            eval_metrics.get("distinct_2"),
            (eval_metrics.get("judge_calibration") or {}).get("auc"),
            kept,
            time.time() - started,
        )

        if self.push:
            try:
                urls = publish_iteration(
                    self.cfg,
                    self.run_dir,
                    iteration,
                    self.history,
                    Path(final_model),
                    latest=kept,
                )
                entry["hub"] = urls
                _write_json(metrics_path, entry)
                self._write_summary()
            except Exception as exc:  # publishing must not lose the training run
                log.error("publish failed: %s", exc)
                entry["hub"] = {"error": str(exc)}
                _write_json(metrics_path, entry)
                self._write_summary()

    def _run_locked_test(self) -> None:
        if not self.test_tasks:
            return
        log.info("evaluating final model %s on locked test set (%d tasks)", self.current_model, len(self.test_tasks))
        test_metrics, test_rows, _, _ = self._eval_and_probe(
            self.current_model,
            self.test_tasks,
            [],
            seed=self.cfg.seed + 9999,
        )
        _write_json(
            self.run_dir / "locked_test.json",
            {
                "model": self.current_model,
                "eval": test_metrics,
                "quality": quality_from_metrics(test_metrics),
            },
        )
        write_jsonl(self.run_dir / "locked_test_rows.jsonl", test_rows)

    def run(self, iterations: int | None = None) -> Path:
        if iterations is not None:
            self.cfg.iterations = iterations
        self._prepare()
        start_iter = 1
        if self.resume:
            last_done = self._restore_from_disk()
            if last_done < 0:
                self._baseline()
            else:
                start_iter = last_done + 1
        else:
            self._baseline()
        total = self.cfg.iterations
        try:
            for iteration in range(start_iter, total + 1):
                self._iteration(iteration)
            self._run_locked_test()
            self._write_summary()
        finally:
            self._release_persistent_engine()
        log.info("run complete: %s", self.run_dir)
        return self.run_dir


def run_loop(
    cfg: RSIConfig,
    *,
    iterations: int | None = None,
    push: bool | None = None,
    resume: bool = False,
) -> Path:
    return RSILoop(cfg, push=push, resume=resume).run(iterations=iterations)
