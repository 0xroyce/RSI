from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

from . import __version__
from .config import ConfigError, load_config, validate_config
from .data import (
    exclude_eval_leakage,
    load_tasks,
    normalize_sft_rows,
    read_jsonl,
    write_jsonl,
)
from .engine import make_engine
from .env import load_dotenv
from .evaluate import evaluate_model, probe_model
from .gather import (
    WEB_PROVIDER_ENVS,
    available_web_providers,
    gather_documents,
    gather_tasks,
)
from .loop import _seed_backends, judge_for
from .prompts import is_hedged, is_refusal
from .rlvr import train_grpo
from .scoring import quality_from_metrics
from .selfplay import generate_selfplay_tasks
from .train import (
    resolve_masking_parts,
    train_preference,
    train_sft,
    unsloth_available,
)

log = logging.getLogger("rsi")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _load_cfg(args: argparse.Namespace) -> Any:
    return load_config(args.config, env_file=getattr(args, "env_file", None))


def cmd_check(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    failures: list[str] = []
    warnings: list[str] = []
    seed_tasks: list[dict[str, Any]] = []
    eval_tasks: list[dict[str, Any]] = []
    probe_tasks: list[dict[str, Any]] = []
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
            if label == "seed":
                seed_tasks = tasks
            else:
                eval_tasks = tasks
        except Exception as exc:
            failures.append(f"{label}: {exc}")
    if cfg.data.test:
        try:
            test_tasks = load_tasks(
                cfg.data.test,
                split=cfg.data.test_split,
                prompt_field=cfg.data.prompt_field,
                reference_field=cfg.data.reference_field,
            )
            print(f"test (locked): {len(test_tasks)} tasks from {cfg.data.test}")
        except Exception as exc:
            failures.append(f"test: {exc}")
    if cfg.data.probes:
        try:
            probe_tasks = load_tasks(
                cfg.data.probes,
                split=cfg.data.probes_split or cfg.data.seed_split,
                prompt_field=cfg.data.prompt_field,
                reference_field=cfg.data.reference_field,
            )
            buckets: dict[str, int] = {}
            for probe in probe_tasks:
                buckets[probe["bucket"]] = buckets.get(probe["bucket"], 0) + 1
            print(f"probes: {len(probe_tasks)} prompts, buckets={buckets}")
        except Exception as exc:
            failures.append(f"probes: {exc}")
    if cfg.data.general and not Path(cfg.data.general).exists():
        failures.append(f"general data not found: {cfg.data.general}")
    if seed_tasks and eval_tasks:
        clean_seeds = exclude_eval_leakage(
            seed_tasks, [*eval_tasks, *probe_tasks], threshold=cfg.data.leakage_threshold
        )
        if not clean_seeds:
            failures.append("all seed tasks removed by eval/probe leakage filter")
        elif len(clean_seeds) < len(seed_tasks):
            warnings.append(
                f"{len(seed_tasks) - len(clean_seeds)} seed task(s) overlap eval/probes and will be filtered"
            )
    try:
        resolve_masking_parts(cfg.base_model, cfg)
    except ValueError as exc:
        failures.append(str(exc))

    has_unsloth = unsloth_available()
    if cfg.train.backend == "unsloth" and not has_unsloth:
        failures.append("train.backend=unsloth but Unsloth is not importable")
    has_token = bool(os.environ.get(cfg.hub.token_env))
    if cfg.hub.push and not has_token:
        warnings.append(
            f"hub.push=true and {cfg.hub.token_env} is unset (will rely on cached `hf auth login`)"
        )

    web_apis = available_web_providers()
    if cfg.gather.enabled and cfg.gather.local_paths:
        for lp in cfg.gather.local_paths:
            if not Path(lp).exists():
                warnings.append(f"gather local path not found: {lp}")
    if (
        cfg.gather.enabled
        and "web" in cfg.gather.sources
        and cfg.gather.web_provider != "auto"
        and cfg.gather.web_provider not in web_apis
    ):
        env_name = WEB_PROVIDER_ENVS.get(cfg.gather.web_provider, "")
        warnings.append(
            f"gather.web_provider={cfg.gather.web_provider!r} is not configured ({env_name} unset); web search will be skipped"
        )

    print(f"base_model: {cfg.base_model}")
    print(f"hf_token set: {has_token}")
    print(
        f"web search APIs: {', '.join(web_apis) if web_apis else 'none (web search skipped)'}"
    )
    print(f"unsloth importable: {has_unsloth}")
    for warn in warnings:
        print(f"WARNING: {warn}")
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
    _seed_backends(cfg.seed)
    engine = make_engine(cfg, args.model)
    judge, judge_engine = (
        (None, None) if args.no_judge else judge_for(cfg, engine, for_eval=True)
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
    metrics["quality"] = quality_from_metrics(metrics)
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
        split=cfg.data.probes_split or cfg.data.seed_split,
        prompt_field=cfg.data.prompt_field,
        reference_field=cfg.data.reference_field,
    )
    if args.limit:
        tasks = tasks[: args.limit]
    _seed_backends(cfg.seed)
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
    _seed_backends(cfg.seed)
    model_name = args.model or cfg.base_model
    engine = make_engine(cfg, model_name)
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
                "iteration": 0,
                "model": model_name,
                "refusal": is_refusal(response),
                "hedge": is_hedged(response),
            }
        )
    write_jsonl(args.output, rows)
    print(f"wrote {len(rows)} candidates to {args.output}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    raw_rows = read_jsonl(args.data)
    if args.grpo:
        tasks = load_tasks(
            args.data,
            split=cfg.data.seed_split,
            prompt_field=cfg.data.prompt_field,
            reference_field=cfg.data.reference_field,
        )
        if not tasks:
            raise ConfigError(f"No valid tasks for GRPO in {args.data}")
        path = train_grpo(
            cfg,
            tasks,
            args.base_model or cfg.base_model,
            args.output,
        )
    elif args.preference:
        pairs = [
            r
            for r in raw_rows
            if isinstance(r.get("prompt"), str)
            and isinstance(r.get("chosen"), str)
            and isinstance(r.get("rejected"), str)
        ]
        if not pairs:
            raise ConfigError(
                f"No valid preference pairs (prompt/chosen/rejected) in {args.data}"
            )
        path = train_preference(
            cfg,
            pairs,
            args.base_model or cfg.base_model,
            args.output,
        )
    else:
        rows = normalize_sft_rows(raw_rows, cfg.chat.system_prompt)
        if not rows:
            raise ConfigError(
                f"No usable SFT rows (messages, prompt/response, or prompt/reference) in {args.data}"
            )
        path = train_sft(
            cfg,
            rows,
            args.output,
            base_model=args.base_model,
        )
    print(f"trained model: {path}")
    return 0


def cmd_selfplay(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    if args.num_tasks:
        cfg.selfplay.num_tasks = args.num_tasks
    if args.modes:
        cfg.selfplay.modes = args.modes
    validate_config(cfg)

    eval_tasks = load_tasks(
        cfg.data.eval,
        split=cfg.data.eval_split,
        prompt_field=cfg.data.prompt_field,
        reference_field=cfg.data.reference_field,
    )
    probe_tasks = (
        load_tasks(
            cfg.data.probes,
            split=cfg.data.probes_split or cfg.data.seed_split,
            prompt_field=cfg.data.prompt_field,
            reference_field=cfg.data.reference_field,
        )
        if cfg.data.probes
        else []
    )
    existing = read_jsonl(args.output) if args.append and Path(args.output).exists() else []
    _seed_backends(cfg.seed)
    engine = make_engine(cfg, args.model or cfg.base_model)
    try:
        tasks = generate_selfplay_tasks(
            engine,
            cfg,
            iteration=0,
            against_eval=[*eval_tasks, *probe_tasks],
            against_pool=existing,
        )
    finally:
        engine.close()

    out_rows = [*existing, *tasks] if args.append else tasks
    write_jsonl(args.output, out_rows)
    print(f"wrote {len(out_rows)} Python-verified self-play tasks to {args.output}")
    return 0


def cmd_iterate(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    if args.run_name:
        cfg.run_name = args.run_name
    if args.workdir:
        cfg.workdir = args.workdir
    if args.setup_only:
        cfg.iterations = 0
    elif args.iterations is not None:
        cfg.iterations = args.iterations
    if args.no_push:
        cfg.hub.push = False
        push = False
    elif args.push:
        cfg.hub.push = True
        push = True
    else:
        push = cfg.hub.push
    validate_config(cfg)
    from .loop import run_loop

    run_dir = run_loop(
        cfg,
        iterations=cfg.iterations,
        push=push,
        resume=bool(args.resume),
    )
    history = json.loads((run_dir / "summary.json").read_text())
    for entry in history:
        evaluation = entry.get("eval") or {}
        probes = entry.get("probes") or {}
        judge = evaluation.get("judge") or {}
        grounded = evaluation.get("grounded") or {}
        cal = evaluation.get("judge_calibration") or {}
        print(
            f"iter {entry['iteration']:>2}  quality={entry.get('quality')}  "
            f"grounded={grounded.get('pass_rate')}  judge={judge.get('mean')}  "
            f"auc={cal.get('auc')}  d2={evaluation.get('distinct_2')}  "
            f"refusal={evaluation.get('refusal_rate')}  "
            f"probe_ref={probes.get('refusal_rate')}  kept={entry.get('kept')}"
        )
    print(f"\nrun: {run_dir}")
    return 0


def cmd_gather(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    if args.provider:
        cfg.gather.web_provider = args.provider
    if args.max_docs:
        cfg.gather.max_docs = args.max_docs
    if args.max_tasks:
        cfg.gather.max_tasks = args.max_tasks
    if args.tasks_per_doc:
        cfg.gather.tasks_per_doc = args.tasks_per_doc
    if args.fetch_pages:
        cfg.gather.fetch_web_pages = True
    validate_config(cfg)

    sources = args.sources or list(cfg.gather.sources)
    topics = args.topics or list(cfg.gather.topics)
    urls = args.urls or list(cfg.gather.urls)
    local_paths = args.local or list(cfg.gather.local_paths)
    github_repos = args.github or list(cfg.gather.github_repos)

    if args.docs_only:
        docs = gather_documents(
            cfg,
            queries=topics,
            sources=sources,
            local_paths=local_paths,
            urls=urls,
            github_repos=github_repos,
        )
        rows = [doc.to_dict() for doc in docs]
        if args.append and Path(args.output).exists():
            rows = [*read_jsonl(args.output), *rows]
        write_jsonl(args.output, rows)
        print(f"wrote {len(rows)} source docs to {args.output}")
        return 0

    eval_tasks = load_tasks(
        cfg.data.eval,
        split=cfg.data.eval_split,
        prompt_field=cfg.data.prompt_field,
        reference_field=cfg.data.reference_field,
    )
    probe_tasks = (
        load_tasks(
            cfg.data.probes,
            split=cfg.data.probes_split or cfg.data.seed_split,
            prompt_field=cfg.data.prompt_field,
            reference_field=cfg.data.reference_field,
        )
        if cfg.data.probes
        else []
    )
    test_tasks = (
        load_tasks(
            cfg.data.test,
            split=cfg.data.test_split,
            prompt_field=cfg.data.prompt_field,
            reference_field=cfg.data.reference_field,
        )
        if cfg.data.test
        else []
    )
    existing_out = read_jsonl(args.output) if args.append and Path(args.output).exists() else []
    _seed_backends(cfg.seed)
    engine = make_engine(cfg, args.model or cfg.base_model)
    try:
        tasks, docs = gather_tasks(
            engine,
            cfg,
            iteration=0,
            against_eval=[*eval_tasks, *test_tasks, *probe_tasks],
            against_pool=existing_out,
            topics=topics,
            sources=sources,
            local_paths=local_paths,
            urls=urls,
            github_repos=github_repos,
        )
    finally:
        engine.close()

    out_rows = [*existing_out, *tasks] if args.append else tasks
    write_jsonl(args.output, out_rows)
    docs_path = Path(args.output).with_suffix(".docs.jsonl")
    write_jsonl(docs_path, [doc.to_dict() for doc in docs])
    print(f"wrote {len(out_rows)} tasks to {args.output} ({len(docs)} source docs -> {docs_path})")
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
    iterate.add_argument("--push", action="store_true", default=False)
    iterate.add_argument("--no-push", action="store_true", default=False)
    iterate.add_argument("--resume", action="store_true", default=False)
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

    train = sub.add_parser("train", help="train SFT, GRPO (RLVR), or DPO/ORPO from JSONL")
    train.add_argument("--config", required=True)
    train.add_argument("--data", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--base-model", default=None)
    train.add_argument(
        "--preference",
        action="store_true",
        help="run preference training (DPO/ORPO) instead of SFT",
    )
    train.add_argument(
        "--grpo",
        action="store_true",
        help="run online GRPO/DAPO (RLVR) on verifier rewards instead of SFT",
    )
    train.set_defaults(func=cmd_train)

    selfplay = sub.add_parser(
        "selfplay",
        help="generate 100%-Python-verified Absolute Zero self-play tasks",
    )
    selfplay.add_argument("--config", required=True)
    selfplay.add_argument("--model", default=None)
    selfplay.add_argument("--output", required=True)
    selfplay.add_argument("--num-tasks", type=int, default=None)
    selfplay.add_argument(
        "--modes",
        nargs="*",
        default=None,
        help="subset of: deduction abduction induction",
    )
    selfplay.add_argument("--append", action="store_true")
    selfplay.set_defaults(func=cmd_selfplay)

    gather = sub.add_parser(
        "gather",
        help="build source-grounded tasks from web search APIs and/or keyless sources",
    )
    gather.add_argument("--config", required=True)
    gather.add_argument("--model", default=None)
    gather.add_argument("--output", required=True, help="output JSONL path")
    gather.add_argument("--topics", nargs="*", default=None, help="search topics/queries")
    gather.add_argument(
        "--sources",
        nargs="*",
        default=None,
        help="subset of: web arxiv wikipedia github urls local",
    )
    gather.add_argument(
        "--provider",
        default=None,
        help="web search provider: auto | serpapi | tavily | brave | exa | serper | searxng",
    )
    gather.add_argument("--url", dest="urls", action="append", default=None, help="direct URL to fetch (repeatable)")
    gather.add_argument("--local", action="append", default=None, help="local file or directory (repeatable)")
    gather.add_argument("--github", action="append", default=None, help="GitHub owner/repo (repeatable)")
    gather.add_argument("--max-docs", type=int, default=None)
    gather.add_argument("--max-tasks", type=int, default=None)
    gather.add_argument("--tasks-per-doc", type=int, default=None)
    gather.add_argument("--fetch-pages", action="store_true", help="also fetch full HTML pages for short web snippets")
    gather.add_argument("--docs-only", action="store_true", help="only fetch source docs without loading a model")
    gather.add_argument("--append", action="store_true", help="append deduplicated rows to --output")
    gather.set_defaults(func=cmd_gather)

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
