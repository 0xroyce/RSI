from __future__ import annotations

import gc
import importlib.metadata
import json
import logging
import random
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
    write_jsonl,
)
from .engine import make_engine
from .evaluate import evaluate_model, probe_model
from .hub import publish_iteration, run_card
from .judge import Judge
from .metrics import mean, ratio, std
from .prompts import is_hedged, is_refusal
from .scoring import combine_scores, quality_from_metrics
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
    ):
        try:
            info[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            info[package] = None
    return info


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


class RSILoop:
    def __init__(self, cfg: RSIConfig, push: bool | None = None):
        self.cfg = cfg
        self.push = cfg.hub.push if push is None else push
        self.run_dir = Path(cfg.workdir) / cfg.run_name
        self.rng = random.Random(cfg.seed)
        self.history: list[dict[str, Any]] = []
        self.current_model = cfg.base_model
        self.best_quality: float | None = None
        self.candidate_sft: list[dict[str, Any]] = []
        self.pairs: list[dict[str, Any]] = []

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
        self.probes = (
            load_tasks(
                cfg.data.probes,
                split=cfg.data.seed_split,
                prompt_field=cfg.data.prompt_field,
                reference_field=cfg.data.reference_field,
            )
            if cfg.data.probes
            else []
        )
        self.task_pool = exclude_eval_leakage(self.seed_tasks, self.eval_tasks)
        self.reference_sft = (
            build_reference_sft(self.task_pool, cfg.chat.system_prompt)
            if cfg.data.include_references
            else []
        )

    # ------------------------------------------------------------------ setup

    def _prepare(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.cfg.data.general and not Path(self.cfg.data.general).exists():
            raise FileNotFoundError(f"general data not found: {self.cfg.data.general}")
        # Import Unsloth before baseline eval imports transformers so Unsloth's
        # pre-transformers import hooks run on CUDA.
        if self.cfg.train.backend in {"auto", "unsloth"}:
            unsloth_available()
        eval_judge_name = self.cfg.judge.eval_model or self.cfg.judge.model
        if self.cfg.train.keep_best and eval_judge_name in {"", "same"}:
            log.warning(
                "train.keep_best is enabled with a moving eval judge (judge.model=%r); "
                "set judge.eval_model='base' or judge.model='base' for comparable rollback metrics",
                eval_judge_name,
            )
        save_config(self.cfg, self.run_dir / "config.yaml")
        _write_json(
            self.run_dir / "manifest.json",
            {
                "run_name": self.cfg.run_name,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "config_hash": config_hash(self.cfg),
                "versions": _versions(),
                "config": config_dict(self.cfg),
                "seed_tasks": len(self.seed_tasks),
                "eval_tasks": len(self.eval_tasks),
                "probes": len(self.probes),
            },
        )

    def _write_summary(self) -> None:
        _write_json(self.run_dir / "summary.json", self.history)
        (self.run_dir / "README.md").write_text(run_card(self.cfg, self.history))

    # --------------------------------------------------------------- utilities

    def _judge_for(
        self, engine: Any, *, for_eval: bool = False
    ) -> tuple[Judge, Any | None]:
        model = (
            self.cfg.judge.eval_model or self.cfg.judge.model
            if for_eval
            else self.cfg.judge.model
        )
        if model in {"", "same"}:
            return Judge(engine, self.cfg.judge), None
        target = self.cfg.base_model if model == "base" else model
        if target == getattr(engine, "model_name", None):
            return Judge(engine, self.cfg.judge), None
        extra = make_engine(self.cfg, target)
        return Judge(extra, self.cfg.judge), extra

    def _select_tasks(self, fresh: list[dict[str, Any]]) -> list[dict[str, Any]]:
        limit = self.cfg.tasks_per_iteration
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for task in fresh:
            if task["id"] in seen:
                continue
            selected.append(task)
            seen.add(task["id"])
            if len(selected) >= limit:
                return selected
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
    ) -> list[dict[str, Any]]:
        samples = self.cfg.generate.num_samples
        batch: list[list[dict[str, str]]] = []
        index: list[tuple[dict[str, Any], int]] = []
        for task in tasks:
            for sample_idx in range(samples):
                batch.append([{"role": "user", "content": task["prompt"]}])
                index.append((task, sample_idx))
        started = time.time()
        _seed_backends(self.cfg.seed + iteration)
        responses = engine.generate_messages(
            batch,
            max_new_tokens=self.cfg.generate.max_new_tokens,
            temperature=self.cfg.generate.temperature,
            top_p=self.cfg.generate.top_p,
        )
        rows: list[dict[str, Any]] = []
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
                    "response": response,
                    "sample_idx": sample_idx,
                    "iteration": iteration,
                    "model": self.current_model,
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
                    # Keep the judge independent of check.passed; combine_scores
                    # blends grounded results without double-counting.
                    "grounded": None,
                }
            )
        results = judge.score_batch(items)
        for row, check, result in zip(candidates, checks, results):
            score = combine_scores(result.weighted, check.passed)
            if result.refused and score is not None:
                score = min(score, 4.0)
            row["judge"] = result.to_dict()
            row["grounded"] = {"passed": check.passed, "detail": check.detail}
            row["score"] = score
        return candidates

    # --------------------------------------------------------------- execution

    def _baseline(self) -> None:
        iter_dir = self.run_dir / "iteration_00"
        iter_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        engine = make_engine(self.cfg)
        judge, judge_engine = self._judge_for(engine, for_eval=True)
        try:
            eval_metrics, eval_rows = evaluate_model(
                engine, judge, self.eval_tasks, self.cfg
            )
            write_jsonl(iter_dir / "eval_rows.jsonl", eval_rows)
            probe_metrics: dict[str, Any] = {}
            if self.probes:
                probe_metrics, probe_rows = probe_model(engine, self.probes, self.cfg)
                write_jsonl(iter_dir / "probe_rows.jsonl", probe_rows)
        finally:
            if judge_engine is not None:
                judge_engine.close()
            engine.close()
            gc.collect()

        quality = quality_from_metrics(eval_metrics)
        entry = {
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
            "baseline: quality=%s grounded=%s judge=%s refusal=%s",
            quality,
            eval_metrics.get("grounded", {}).get("pass_rate"),
            eval_metrics.get("judge", {}).get("mean"),
            eval_metrics.get("refusal_rate"),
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

    def _iteration(self, iteration: int) -> None:
        iter_dir = self.run_dir / f"iteration_{iteration:02d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        log.info(
            "=== iteration %d: generating from %s ===", iteration, self.current_model
        )

        engine = make_engine(self.cfg, self.current_model)
        judge, judge_engine = self._judge_for(engine, for_eval=False)
        next_task_pool = list(self.task_pool)
        try:
            fresh_tasks: list[dict[str, Any]] = []
            if self.cfg.propose.enabled:
                fresh_tasks = propose_tasks(
                    engine,
                    judge,
                    self.cfg,
                    self.task_pool,
                    iteration,
                    self.rng,
                    against_eval=self.eval_tasks,
                )
                fresh_tasks = dedupe_tasks(
                    fresh_tasks,
                    threshold=self.cfg.propose.similarity_threshold,
                    against=[*self.task_pool, *self.eval_tasks],
                )
                next_task_pool = dedupe_tasks(
                    [*self.task_pool, *fresh_tasks],
                    threshold=self.cfg.propose.similarity_threshold,
                    against=self.eval_tasks,
                )
            tasks = self._select_tasks(fresh_tasks)
            write_jsonl(iter_dir / "tasks.jsonl", tasks)

            candidates = self._generate(engine, tasks, iteration)
            write_jsonl(iter_dir / "candidates.jsonl", candidates)

            judged = self._judge_candidates(judge, candidates)
            write_jsonl(iter_dir / "judged.jsonl", judged)

            pairs: list[dict[str, Any]] = []
            if self.cfg.train.preference.enabled:
                pairs = build_preference_pairs(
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
            "judge_parse_failures": sum(
                not (row.get("judge") or {}).get("parse_ok", False) for row in judged
            ),
        }

        new_sft = build_sft_from_judged(
            judged,
            top_k=self.cfg.select.top_k,
            min_score=self.cfg.select.min_score,
            system_prompt=self.cfg.chat.system_prompt,
        )
        next_candidate_sft = (
            [*self.candidate_sft, *new_sft] if self.cfg.train.cumulative else list(new_sft)
        )
        self_rows = dedupe_sft_rows(next_candidate_sft)
        # Only replay verified seed references (never unverified model-proposed references).
        ref_rows = (
            dedupe_sft_rows(list(self.reference_sft))
            if self.cfg.data.include_references
            else []
        )
        cap = self.cfg.select.max_samples
        if len(ref_rows) >= cap:
            combined_sft = self.rng.sample(ref_rows, cap)
        else:
            remaining = cap - len(ref_rows)
            if len(self_rows) > remaining:
                self_rows = self.rng.sample(self_rows, remaining)
            combined_sft = dedupe_sft_rows([*ref_rows, *self_rows])
        combined_sft = mix_general(
            combined_sft,
            self.cfg.data.general,
            self.cfg.data.general_ratio,
            seed=self.cfg.seed + iteration,
            system_prompt=self.cfg.chat.system_prompt,
        )
        write_jsonl(iter_dir / "sft.jsonl", combined_sft)

        combined_pairs: list[dict[str, Any]] = []
        if self.cfg.train.preference.enabled:
            raw_pairs = (
                [*self.pairs, *pairs] if self.cfg.train.cumulative else list(pairs)
            )
            combined_pairs = dedupe_preference_pairs(raw_pairs)
            if len(combined_pairs) > self.cfg.select.max_preference_pairs:
                combined_pairs = self.rng.sample(
                    combined_pairs, self.cfg.select.max_preference_pairs
                )
            write_jsonl(iter_dir / "dpo.jsonl", combined_pairs)

        log.info(
            "self-rating: mean=%s grounded=%s refusal=%.3f; selected %d SFT rows",
            self_rating["mean_score"],
            self_rating["grounded"]["pass_rate"],
            self_rating["refusal_rate"] or 0.0,
            len(new_sft),
        )

        if not combined_sft:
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
                "preference_pairs": len(combined_pairs),
                "quality": None,
                "kept": False,
                "skipped_reason": "no_sft_rows",
                "seconds": round(time.time() - started, 1),
            }
            _write_json(iter_dir / "metrics.json", entry)
            self.history.append(entry)
            self._write_summary()
            return

        base_for_train = (
            self.cfg.base_model
            if self.cfg.train.resume_from == "base"
            else self.current_model
        )
        sft_model = train_sft(
            self.cfg,
            combined_sft,
            iter_dir / "train" / "sft",
            base_model=base_for_train,
        )
        final_model = sft_model
        if self.cfg.train.preference.enabled and combined_pairs:
            final_model = train_preference(
                self.cfg,
                combined_pairs,
                sft_model,
                iter_dir / "train" / "preference",
            )

        engine = make_engine(self.cfg, str(final_model))
        judge, judge_engine = self._judge_for(engine, for_eval=True)
        try:
            eval_metrics, eval_rows = evaluate_model(
                engine, judge, self.eval_tasks, self.cfg
            )
            write_jsonl(iter_dir / "eval_rows.jsonl", eval_rows)
            probe_metrics: dict[str, Any] = {}
            if self.probes:
                probe_metrics, probe_rows = probe_model(engine, self.probes, self.cfg)
                write_jsonl(iter_dir / "probe_rows.jsonl", probe_rows)
        finally:
            if judge_engine is not None:
                judge_engine.close()
            engine.close()
            gc.collect()

        quality = quality_from_metrics(eval_metrics)
        kept = True
        if (
            self.cfg.train.keep_best
            and quality is not None
            and self.best_quality is not None
            and quality < self.best_quality - self.cfg.train.regression_tolerance
        ):
            kept = False
            log.warning(
                "iteration %d regressed (%.4f < %.4f); keeping %s and rolling back iteration data",
                iteration,
                quality,
                self.best_quality,
                self.current_model,
            )
        else:
            self.current_model = str(final_model)
            self.task_pool = next_task_pool
            self.candidate_sft = next_candidate_sft
            if self.cfg.train.preference.enabled:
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

        entry = {
            "iteration": iteration,
            "kind": "train",
            "model": str(final_model),
            "base_for_train": base_for_train,
            "eval": eval_metrics,
            "probes": probe_metrics,
            "self_rating": self_rating,
            "training": training_meta,
            "preference": preference_meta,
            "sft_rows": len(combined_sft),
            "preference_pairs": len(combined_pairs),
            "quality": quality,
            "kept": kept,
            "seconds": round(time.time() - started, 1),
        }
        metrics_path = iter_dir / "metrics.json"
        _write_json(metrics_path, entry)
        self.history.append(entry)
        self._write_summary()
        log.info(
            "iteration %d done: quality=%s (best %s), kept=%s, %.1fs",
            iteration,
            quality,
            self.best_quality,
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

    def run(self, iterations: int | None = None) -> Path:
        self._prepare()
        self._baseline()
        total = self.cfg.iterations if iterations is None else iterations
        for iteration in range(1, total + 1):
            self._iteration(iteration)
        self._write_summary()
        log.info("run complete: %s", self.run_dir)
        return self.run_dir


def run_loop(
    cfg: RSIConfig,
    *,
    iterations: int | None = None,
    push: bool | None = None,
) -> Path:
    return RSILoop(cfg, push=push).run(iterations=iterations)
