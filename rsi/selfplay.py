from __future__ import annotations

import ast
import hashlib
import json
import logging
import random
import subprocess
import sys
from typing import Any

from .checks import grade_task
from .config import RSIConfig
from .curriculum import _clean_checks
from .data import dedupe_tasks, exclude_eval_leakage
from .prompts import parse_json_lines

log = logging.getLogger(__name__)

_NONDETERMINISTIC_MODULES = frozenset(
    {"random", "time", "datetime", "os", "sys", "pathlib", "socket", "urllib", "http", "subprocess", "uuid", "secrets"}
)

_ORACLE_RUNNER = """
import ast, json, sys, types

payload = json.loads(sys.stdin.read())
code = payload["code"]
fn_name = payload["name"]
arg_list = payload["args"]

mod = types.ModuleType("azr_prog")
sys.modules["azr_prog"] = mod
exec(compile(code, "azr_prog.py", "exec"), mod.__dict__)
fn = mod.__dict__.get(fn_name)
if not callable(fn):
    raise SystemExit("target function not found")

results = []
for raw_args in arg_list:
    args_tuple = tuple(raw_args) if isinstance(raw_args, list) else (raw_args,)
    out1 = fn(*args_tuple)
    out2 = fn(*args_tuple)
    r1, r2 = repr(out1), repr(out2)
    if r1 != r2 or len(r1) > 200:
        continue
    try:
        rt = ast.literal_eval(r1)
    except Exception:
        continue
    if rt != out1:
        continue
    results.append({"args_repr": repr(args_tuple), "out_repr": r1, "is_int": type(out1) is int, "is_bool": type(out1) is bool})

print(json.dumps(results))
"""


def _is_pure_python_program(code: str, fn_name: str) -> tuple[bool, str]:
    """Verify valid AST, target def exists, and no I/O or nondeterministic imports."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, ""
    sig_line = ""
    found_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _NONDETERMINISTIC_MODULES:
                    return False, ""
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _NONDETERMINISTIC_MODULES:
                return False, ""
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"open", "input", "eval", "exec", "__import__"}:
                return False, ""
        elif isinstance(node, ast.FunctionDef) and node.name == fn_name:
            found_fn = True
            args = [a.arg for a in node.args.args]
            sig_line = f"def {fn_name}({', '.join(args)}):"
    return found_fn, sig_line


def execute_program_oracle(
    code: str,
    fn_name: str,
    args_list: list[Any],
    *,
    timeout: float = 4.0,
) -> tuple[str, list[dict[str, Any]]] | None:
    """Execute a pure Python program twice per input and return deterministic I/O pairs."""
    ok, sig_line = _is_pure_python_program(code, fn_name)
    if not ok or not args_list:
        return None
    payload = json.dumps({"code": code, "name": fn_name, "args": args_list[:8]})
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _ORACLE_RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        rows = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return None
    if not isinstance(rows, list) or len(rows) < 2:
        return None
    # Require at least two distinct outputs so trivial constant functions are rejected.
    distinct_outs = {row["out_repr"] for row in rows if isinstance(row, dict) and "out_repr" in row}
    if len(distinct_outs) < 2:
        return None
    return sig_line, rows


def _program_proposal_messages(n: int, domain: str) -> list[dict[str, str]]:
    system = (
        "You design compact, self-contained, deterministic Python functions with diverse "
        "algorithmic behavior (combinatorics, strings, graphs, DP, bit ops, parsing, math). "
        "Output JSON Lines only: one JSON object per line, no prose, no fences."
    )
    user = f"""Domain focus: {domain}

Propose {n} pure deterministic Python functions and 4-5 diverse test inputs per function.
Rules:
- Pure standard Python only (math, collections, itertools, heapq, bisect allowed; NO random/time/os/file I/O).
- Functions must return standard JSON/literal values (int, bool, str, list, tuple, dict).
- Inputs must be a list of argument lists, e.g. [[1, 2], [5, 0], [-3, 4], [10, 10]].
- Outputs across the inputs must be non-trivial and varied (not constant).

Output exactly {n} JSON lines:
{{"name": "fn_name", "code": "def fn_name(a, b):\\n    ...", "args": [[...], [...], [...], [...]]}}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _make_deduction_task(
    code: str, fn_name: str, io_row: dict[str, Any], iteration: int
) -> dict[str, Any]:
    args_repr = io_row["args_repr"]
    out_repr = io_row["out_repr"]
    # Strip trailing comma formatting for clean display of single-arg calls.
    call_expr = f"{fn_name}{args_repr[:-2]})" if args_repr.endswith(",)") else f"{fn_name}{args_repr}"
    if io_row.get("is_int") and not io_row.get("is_bool"):
        prompt = (
            f"Given this Python function:\n```python\n{code}\n```\n"
            f"What exact integer does `{call_expr}` return? Answer with just the number."
        )
        checks: dict[str, Any] = {"type": "exact", "answer": out_repr}
        reference = out_repr
    else:
        prompt = (
            f"Given this Python function:\n```python\n{code}\n```\n"
            f"What exact Python value does `{call_expr}` return? "
            f"Return a Python code block setting `RESULT = <exact value>`."
        )
        checks = {"type": "python", "test": f"assert RESULT == {out_repr}"}
        reference = f"```python\nRESULT = {out_repr}\n```"
    digest = hashlib.sha1(prompt.encode()).hexdigest()[:10]
    return {
        "id": f"azr-ded-{iteration:02d}-{digest}",
        "prompt": prompt,
        "reference": reference,
        "checks": checks,
        "bucket": "selfplay_deduction",
        "source": "selfplay",
        "meta": {"selfplay_mode": "deduction", "iteration": iteration},
    }


def _make_abduction_task(
    code: str, fn_name: str, io_row: dict[str, Any], iteration: int
) -> dict[str, Any]:
    args_repr = io_row["args_repr"]
    out_repr = io_row["out_repr"]
    prompt = (
        f"Given this Python function:\n```python\n{code}\n```\n"
        f"Find any tuple of positional arguments `ARGS` such that `{fn_name}(*ARGS) == {out_repr}`. "
        f"Return a Python code block defining `ARGS = (...)`."
    )
    test_code = (
        f"{code}\n"
        f"assert isinstance(ARGS, tuple), 'ARGS must be a tuple'\n"
        f"assert {fn_name}(*ARGS) == {out_repr}"
    )
    digest = hashlib.sha1(prompt.encode()).hexdigest()[:10]
    return {
        "id": f"azr-abd-{iteration:02d}-{digest}",
        "prompt": prompt,
        "reference": f"```python\nARGS = {args_repr}\n```",
        "checks": {"type": "python", "test": test_code},
        "bucket": "selfplay_abduction",
        "source": "selfplay",
        "meta": {"selfplay_mode": "abduction", "iteration": iteration},
    }


def _make_induction_task(
    code: str, fn_name: str, sig_line: str, io_rows: list[dict[str, Any]], iteration: int
) -> dict[str, Any] | None:
    if len(io_rows) < 3:
        return None
    # Show all but one example if >=4 verified I/O pairs exist (hidden generalization test).
    shown = io_rows[:-1] if len(io_rows) >= 4 else io_rows
    example_lines = []
    for row in shown:
        ar = row["args_repr"]
        call = f"{fn_name}{ar[:-2]})" if ar.endswith(",)") else f"{fn_name}{ar}"
        example_lines.append(f"- `{call} == {row['out_repr']}`")
    assert_lines = [
        f"assert {fn_name}(*{row['args_repr']}) == {row['out_repr']}"
        for row in io_rows
    ]
    prompt = (
        f"Write a Python function with signature `{sig_line}` that matches these input/output examples "
        f"and generalizes cleanly to similar inputs:\n"
        + "\n".join(example_lines)
        + "\nReturn a single Python code block defining the function."
    )
    digest = hashlib.sha1(prompt.encode()).hexdigest()[:10]
    return {
        "id": f"azr-ind-{iteration:02d}-{digest}",
        "prompt": prompt,
        "reference": f"```python\n{code}\n```",
        "checks": {"type": "python", "test": "\n".join(assert_lines)},
        "bucket": "selfplay_induction",
        "source": "selfplay",
        "meta": {"selfplay_mode": "induction", "iteration": iteration},
    }


def build_selfplay_tasks_from_program(
    code: str,
    fn_name: str,
    args_list: list[Any],
    *,
    modes: list[str],
    iteration: int,
    timeout: float = 4.0,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Verify a program via Python execution and derive AZR deduction/abduction/induction tasks."""
    oracle = execute_program_oracle(code, fn_name, args_list, timeout=timeout)
    if oracle is None:
        return []
    sig_line, io_rows = oracle
    rng = rng or random.Random(0)
    active_modes = [m.strip().lower() for m in modes]
    tasks: list[dict[str, Any]] = []

    if "deduction" in active_modes:
        picked = rng.choice(io_rows)
        task = _make_deduction_task(code, fn_name, picked, iteration)
        if grade_task(task, str(task["reference"])).passed is True:
            tasks.append(task)
    if "abduction" in active_modes:
        picked = rng.choice(io_rows)
        task = _make_abduction_task(code, fn_name, picked, iteration)
        if grade_task(task, str(task["reference"])).passed is True:
            tasks.append(task)
    if "induction" in active_modes:
        task = _make_induction_task(code, fn_name, sig_line, io_rows, iteration)
        if task is not None and grade_task(task, str(task["reference"])).passed is True:
            tasks.append(task)
    return tasks


def mutate_frontier_tasks(
    engine: Any,
    cfg: RSIConfig,
    *,
    solved_tasks: list[dict[str, Any]],
    stuck_tasks: list[dict[str, Any]],
    iteration: int,
    against_eval: list[dict[str, Any]] | None = None,
    against_pool: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Harden tasks at 100% pass rate and create stepping stones for tasks stuck at 0%."""
    if not cfg.selfplay.mutate_frontier or (not solved_tasks and not stuck_tasks):
        return []
    limit = max(1, int(cfg.selfplay.frontier_mutations))
    batch: list[list[dict[str, str]]] = []
    kinds: list[str] = []

    if solved_tasks:
        n_hard = max(1, limit // 2 if stuck_tasks else limit)
        sample = "\n".join(
            f"- {t.get('prompt', '')[:240]}" for t in solved_tasks[:6]
        )
        batch.append(
            [
                {
                    "role": "system",
                    "content": "You design harder, checkable follow-up tasks. Output JSON Lines only.",
                },
                {
                    "role": "user",
                    "content": (
                        f"The model solved these tasks at 100%:\n{sample}\n\n"
                        f"Create {n_hard} HARDER self-contained tasks that add edge cases, "
                        f"constraints, or multi-step reasoning, each with a verified exact or python check.\n"
                        f'Output JSONL: {{"prompt": "...", "reference": "...", "checks": {{...}}}}'
                    ),
                },
            ]
        )
        kinds.append("harder")

    if stuck_tasks:
        n_step = max(1, limit - (limit // 2 if solved_tasks else 0))
        sample = "\n".join(
            f"- {t.get('prompt', '')[:240]}" for t in stuck_tasks[:6]
        )
        batch.append(
            [
                {
                    "role": "system",
                    "content": "You design simpler stepping-stone training tasks. Output JSON Lines only.",
                },
                {
                    "role": "user",
                    "content": (
                        f"The model failed these tasks 0% of the time:\n{sample}\n\n"
                        f"Create {n_step} slightly simpler stepping-stone tasks teaching the core "
                        f"sub-skills, each with a verified exact or python check.\n"
                        f'Output JSONL: {{"prompt": "...", "reference": "...", "checks": {{...}}}}'
                    ),
                },
            ]
        )
        kinds.append("stepping_stone")

    outputs = engine.generate_messages(
        batch,
        max_new_tokens=cfg.propose.max_new_tokens,
        temperature=0.8,
        top_p=0.95,
    )
    mutated: list[dict[str, Any]] = []
    for kind, raw in zip(kinds, outputs):
        for obj in parse_json_lines(raw):
            prompt = str(obj.get("prompt") or "").strip()
            ref = str(obj.get("reference") or "").strip()
            checks = _clean_checks(obj.get("checks"))
            if len(prompt.split()) < 4 or not checks or not ref:
                continue
            # Keep ONLY mutations whose reference passes their own check!
            if grade_task({"checks": checks}, ref).passed is not True:
                continue
            digest = hashlib.sha1(prompt.encode()).hexdigest()[:10]
            mutated.append(
                {
                    "id": f"frontier-{kind[:4]}-{iteration:02d}-{digest}",
                    "prompt": prompt,
                    "reference": None,  # never trust unverified model prose as gold reference
                    "checks": checks,
                    "bucket": f"frontier_{kind}",
                    "source": "selfplay",
                    "meta": {"frontier_mutation": kind, "iteration": iteration},
                }
            )
    if against_eval:
        mutated = exclude_eval_leakage(
            mutated, against_eval, threshold=cfg.data.leakage_threshold
        )
    mutated = dedupe_tasks(
        mutated, threshold=cfg.propose.similarity_threshold, against=against_pool or ()
    )
    return mutated[:limit]


def generate_selfplay_tasks(
    engine: Any,
    cfg: RSIConfig,
    *,
    iteration: int = 1,
    rng: random.Random | None = None,
    solved_tasks: list[dict[str, Any]] | None = None,
    stuck_tasks: list[dict[str, Any]] | None = None,
    against_eval: list[dict[str, Any]] | None = None,
    against_pool: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Generate 100%-Python-verified Absolute Zero self-play + frontier mutation tasks."""
    rng = rng or random.Random(cfg.seed + iteration)
    want = max(1, int(cfg.selfplay.num_tasks))
    modes = list(cfg.selfplay.modes) or ["deduction", "abduction", "induction"]
    n_programs = max(2, (want + len(modes) - 1) // max(1, len(modes)) + 2)

    raw_out = engine.generate_messages(
        [_program_proposal_messages(n_programs, cfg.propose.domain)],
        max_new_tokens=cfg.propose.max_new_tokens,
        temperature=cfg.selfplay.temperature,
        top_p=0.95,
    )[0]
    programs = parse_json_lines(raw_out, required_key="code")
    tasks: list[dict[str, Any]] = []
    for prog in programs:
        code = str(prog.get("code") or "").strip()
        fn_name = str(prog.get("name") or "").strip()
        args_list = prog.get("args")
        if not code or not fn_name or not isinstance(args_list, list):
            continue
        derived = build_selfplay_tasks_from_program(
            code,
            fn_name,
            args_list,
            modes=modes,
            iteration=iteration,
            timeout=cfg.selfplay.timeout,
            rng=rng,
        )
        tasks.extend(derived)

    if solved_tasks or stuck_tasks:
        tasks.extend(
            mutate_frontier_tasks(
                engine,
                cfg,
                solved_tasks=solved_tasks or [],
                stuck_tasks=stuck_tasks or [],
                iteration=iteration,
                against_eval=against_eval,
                against_pool=[*(against_pool or ()), *tasks],
            )
        )

    if against_eval:
        tasks = exclude_eval_leakage(
            tasks, against_eval, threshold=cfg.data.leakage_threshold
        )
    tasks = dedupe_tasks(
        tasks, threshold=cfg.propose.similarity_threshold, against=against_pool or ()
    )
    tasks = tasks[:want]
    log.info(
        "Absolute Zero self-play: %d Python-verified tasks from %d proposed programs",
        len(tasks),
        len(programs),
    )
    return tasks
