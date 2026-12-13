from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

from . import __version__
from .config import ConfigError, load_config, validate_config
from .data import load_tasks, read_jsonl, write_jsonl
from .engine import make_engine
from .env import load_dotenv
from .evaluate import evaluate_model, probe_model
from .judge import Judge
from .prompts import is_hedged, is_refusal
from .train import train_sft, unsloth_available

log = logging.getLogger("rsi")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _judge_for(
    cfg: Any, engine: Any, *, for_eval: bool = False
) -> tuple[Judge | None, Any | None]:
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


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _load_cfg(args: argparse.Namespace) -> Any:
    return load_config(args.config, env_file=getattr(args, "env_file", None))


def cmd_check(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    failures: list[str] = []
    for label, source, split in (
        ("seed", cfg.data.seed, cfg.data.seed_split),
        ("eval", cfg.data.eval, cfg.data.eval_split),
    ):
        try:
            tasks = load_tasks(
                source,
                split=split,
                prompt_field=cfg.data.prompt_field,
                reference_field=cfg.data.reference_field,
            )
            print(f"{label}: {len(tasks)} tasks from {source}")
            if not tasks:
                failures.append(f"{label} set is empty")
        except Exception as exc:
            failures.append(f"{label}: {exc}")
    if cfg.data.probes:
        try:
            probes = load_tasks(
                cfg.data.probes,
                split=cfg.data.seed_split,
                prompt_field=cfg.data.prompt_field,
                reference_field=cfg.data.reference_field,
            )
            buckets: dict[str, int] = {}
            for probe in probes:
                buckets[probe["bucket"]] = buckets.get(probe["bucket"], 0) + 1
            print(f"probes: {len(probes)} prompts, buckets={buckets}")
        except Exception as exc:
            failures.append(f"probes: {exc}")
    print(f"base_model: {cfg.base_model}")
    print(f"hf_token set: {bool(os.environ.get(cfg.hub.token_env))}")
    print(f"unsloth importable: {unsloth_available()}")
    if failures:
        print("\nFAILED:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print(
        "\nOK. Try: python -m rsi iterate --config "
        + str(args.config)
        + " --iterations 1"
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    tasks = load_tasks(
        args.data or cfg.data.eval,
        split=cfg.data.eval_split,
        prompt_field=cfg.data.prompt_field,
        reference_field=cfg.data.reference_field,
    )
    if args.limit:
        tasks = tasks[: args.limit]
    engine = make_engine(cfg, args.model)
    judge, judge_engine = (
        (None, None) if args.no_judge else _judge_for(cfg, engine, for_eval=True)
    )
    try:
        metrics, rows = evaluate_model(
            engine,
            judge,
            tasks,
            cfg,
            temperature=args.temperature,
        )
    finally:
        if judge_engine is not None:
            judge_engine.close()
        engine.close()
    _print_json(metrics)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2))
    write_jsonl(output.with_suffix(".rows.jsonl"), rows)
    print(f"\nwrote {output} and {output.with_suffix('.rows.jsonl')}")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    if not cfg.data.probes and not args.data:
        print("No probes configured (data.probes) and no --data given")
        return 1
    tasks = load_tasks(
        args.data or cfg.data.probes,
        split=cfg.data.seed_split,
        prompt_field=cfg.data.prompt_field,
        reference_field=cfg.data.reference_field,
    )
    if args.limit:
        tasks = tasks[: args.limit]
    engine = make_engine(cfg, args.model)
    try:
        metrics, rows = probe_model(
            engine,
            tasks,
            cfg,
            temperature=args.temperature,
        )
    finally:
        engine.close()
    _print_json(metrics)
    if rows:
        print(
            f"\nrefusal: {metrics.get('refusal_rate')}  "
            f"hedge: {metrics.get('hedge_rate')}  n={metrics.get('n')}"
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2))
    write_jsonl(output.with_suffix(".rows.jsonl"), rows)
    print(f"wrote {output} and {output.with_suffix('.rows.jsonl')}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    tasks = load_tasks(
        args.tasks,
        split=cfg.data.seed_split,
        prompt_field=cfg.data.prompt_field,
        reference_field=cfg.data.reference_field,
    )
    if args.limit:
        tasks = tasks[: args.limit]
    engine = make_engine(cfg, args.model)
    samples = args.samples or cfg.generate.num_samples
    temperature = (
        cfg.generate.temperature if args.temperature is None else args.temperature
    )
    batch = []
    index = []
    for task in tasks:
        for sample_idx in range(samples):
            batch.append([{"role": "user", "content": task["prompt"]}])
            index.append((task, sample_idx))
    try:
        responses = engine.generate_messages(
            batch,
            max_new_tokens=cfg.generate.max_new_tokens,
            temperature=temperature,
            top_p=cfg.generate.top_p,
        )
    finally:
        engine.close()
    rows = []
    for (task, sample_idx), response in zip(index, responses):
        rows.append(
            {
                "candidate_id": f"{task['id']}-s{sample_idx}",
                "prompt_id": task["id"],
                "task_id": task["id"],
                "prompt": task["prompt"],
                "reference": task.get("reference"),
                "checks": task.get("checks"),
                "bucket": task.get("bucket"),
                "response": response,
                "sample_idx": sample_idx,
                "refusal": is_refusal(response),
                "hedge": is_hedged(response),
            }
        )
    write_jsonl(args.output, rows)
    print(f"wrote {len(rows)} candidates to {args.output}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    rows = read_jsonl(args.data)
    path = train_sft(
        cfg,
        rows,
        args.output,
        base_model=args.base_model,
    )
    print(f"trained model: {path}")
    return 0


def cmd_iterate(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    if args.run_name:
        cfg.run_name = args.run_name
    if args.workdir:
        cfg.workdir = args.workdir
    if args.setup_only:
        cfg.iterations = 0
    push = args.push if args.push is not None else cfg.hub.push
    if push:
        cfg.hub.push = True
        validate_config(cfg)
    from .loop import run_loop

    iterations = 0 if args.setup_only else args.iterations
    run_dir = run_loop(
        cfg,
        iterations=iterations,
        push=push,
    )
    history = json.loads((run_dir / "summary.json").read_text())
    for entry in history:
        evaluation = entry.get("eval") or {}
        judge = evaluation.get("judge") or {}
        grounded = evaluation.get("grounded") or {}
        print(
            f"iter {entry['iteration']:>2}  quality={entry.get('quality')}  "
            f"grounded={grounded.get('pass_rate')}  judge={judge.get('mean')}  "
            f"refusal={evaluation.get('refusal_rate')}  kept={entry.get('kept')}"
        )
    print(f"\nrun: {run_dir}")
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    cfg.hub.push = True
    validate_config(cfg)
    from .hub import publish_run

    urls = publish_run(cfg, Path(args.run_dir))
    _print_json(urls)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rsi",
        description="Recursive self-improvement loop for Unsloth + Hugging Face",
    )
    parser.add_argument(
        "--version", action="version", version=f"rsi-loop {__version__}"
    )
    parser.add_argument("--verbose", action="store_true", help="debug logging")
    parser.add_argument(
        "--env-file",
        default=None,
        help="path to .env file (default: auto-discover .env or RSI_ENV_FILE)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="validate config and datasets")
    check.add_argument("--config", required=True)
    check.set_defaults(func=cmd_check)

    iterate = sub.add_parser("iterate", help="run the full loop")
    iterate.add_argument("--config", required=True)
    iterate.add_argument("--iterations", type=int, default=None)
    iterate.add_argument("--run-name", default=None)
    iterate.add_argument("--workdir", default=None)
    iterate.add_argument("--push", action="store_true", default=None)
    iterate.add_argument("--setup-only", action="store_true")
    iterate.set_defaults(func=cmd_iterate)

    evaluate = sub.add_parser("eval", help="evaluate a checkpoint on a task set")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--model", default=None)
    evaluate.add_argument("--data", default=None)
    evaluate.add_argument("--output", default="runs/manual_eval/metrics.json")
    evaluate.add_argument("--limit", type=int, default=None)
    evaluate.add_argument("--temperature", type=float, default=None)
    evaluate.add_argument("--no-judge", action="store_true")
    evaluate.set_defaults(func=cmd_eval)

    probe = sub.add_parser("probe", help="measure refusal/hedge rates")
    probe.add_argument("--config", required=True)
    probe.add_argument("--model", default=None)
    probe.add_argument("--data", default=None)
    probe.add_argument("--output", default="runs/manual_probe/metrics.json")
    probe.add_argument("--limit", type=int, default=None)
    probe.add_argument("--temperature", type=float, default=None)
    probe.set_defaults(func=cmd_probe)

    generate = sub.add_parser("generate", help="sample a checkpoint (debugging)")
    generate.add_argument("--config", required=True)
    generate.add_argument("--model", default=None)
    generate.add_argument("--tasks", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--samples", type=int, default=None)
    generate.add_argument("--limit", type=int, default=None)
    generate.add_argument("--temperature", type=float, default=None)
    generate.set_defaults(func=cmd_generate)

    train = sub.add_parser("train", help="train SFT from a JSONL file")
    train.add_argument("--config", required=True)
    train.add_argument("--data", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--base-model", default=None)
    train.set_defaults(func=cmd_train)

    publish = sub.add_parser("publish", help="push an existing run to HF")
    publish.add_argument("--config", required=True)
    publish.add_argument("--run-dir", required=True)
    publish.set_defaults(func=cmd_publish)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    try:
        if args.env_file:
            load_dotenv(args.env_file)
        return int(args.func(args))
    except ConfigError as exc:
        log.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        log.warning("interrupted")
        return 130
