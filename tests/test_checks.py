from __future__ import annotations

from rsi.checks import (
    exact_check,
    extract_solution_code,
    grade_task,
    regex_check,
    run_python_check,
)


def test_extract_solution_code_prefers_longest_block():
    text = "Try this:\n```python\nx = 1\n```\nOr:\n```python\ndef add(a, b):\n    return a + b\n```"
    code = extract_solution_code(text)
    assert "def add" in code
    assert "x = 1" not in code


def test_python_check_pass_and_fail():
    code = "def add(a, b):\n    return a + b\n"
    assert run_python_check(code, "assert add(2, 3) == 5").passed is True
    result = run_python_check(code, "assert add(2, 3) == 6")
    assert result.passed is False
    assert "AssertionError" in result.detail


def test_python_check_timeout():
    code = "def spin():\n    while True:\n        pass\n"
    result = run_python_check(code, "spin()", timeout=0.5)
    assert result.passed is False
    assert "timed out" in result.detail


def test_exact_check_numbers():
    assert exact_check("The answer is 391.", "391").passed is True
    assert exact_check("x = 6", "6").passed is True
    assert exact_check("1.375", "11/8").passed is True
    assert exact_check("392", "391").passed is False


def test_exact_check_text():
    assert exact_check("Canberra.", "Canberra").passed is True
    assert exact_check("Au", "Au").passed is True
    assert exact_check("Canberra is the capital", "Sydney").passed is False


def test_regex_check():
    assert regex_check("def foo(): pass", r"def\s+foo").passed is True
    assert regex_check("class Foo", r"def\s+foo").passed is False


def test_grade_task_dispatch():
    task = {"checks": {"type": "python", "test": "assert double(4) == 8"}}
    assert (
        grade_task(task, "```python\ndef double(x):\n    return 2 * x\n```").passed
        is True
    )
    assert grade_task({"checks": None}, "anything").passed is None
    assert grade_task({"checks": {"type": "exact", "answer": "7"}}, "7").passed is True


def test_exact_check_does_not_coerce_alphanumeric_as_number():
    assert exact_check("2024-01-01", "2024-01-01").passed is True
    assert exact_check("UTF-16, version 8", "UTF-8").passed is False
    assert exact_check("H2SO4 has 2 hydrogens", "H2O").passed is False
    assert exact_check("1e5", "100000").passed is True


def test_exact_check_word_boundaries():
    assert exact_check("Because it shines.", "Au").passed is False
    assert exact_check("The symbol is Au.", "Au").passed is True
    assert exact_check("I cannot tell.", "No").passed is False
    assert exact_check("No, 91 = 7 * 13.", "No").passed is True


def test_python_check_empty_test_and_python3_fence():
    assert run_python_check("def f(): return 1", "   ").passed is None
    code = extract_solution_code("```python3\ndef f():\n    return 42\n```")
    assert run_python_check(code, "assert f() == 42").passed is True


def test_checks_strip_thinking_traces():
    assert exact_check("<think>Maybe 999?</think>\n391", "391").passed is True
    text = (
        "<think>```python\ndef f(): return 0\n```</think>\n"
        "```python\ndef f():\n    return 1\n```"
    )
    assert grade_task({"checks": {"type": "python", "test": "assert f() == 1"}}, text).passed is True


def test_exact_check_latex_fractions_unicode_negation_and_dates():
    assert exact_check(r"Therefore \boxed{391}.", "391").passed is True
    assert exact_check(r"The value is \frac{11}{8}.", "11/8").passed is True
    assert exact_check("1 3/8", "11/8").passed is True
    assert exact_check("−42", "-42").passed is True
    assert exact_check(".5", "0.5").passed is True
    assert exact_check("50%", "0.5").passed is True
    assert exact_check("0.3333", "1/3").passed is True
    # Invalid / zero-denominator fractions don't crash or falsely match
    assert exact_check("divide by 1/0 or 1.5/2", "1.5").passed is False
    # Date hyphen is not treated as unary negative (-1)
    assert exact_check("Released on 2024-01-01.", "-1").passed is False
    # Explicit negations must not pass exact match
    assert exact_check("The answer is not 391.", "391").passed is False
    assert exact_check("No, definitely not Yes.", "Yes").passed is False
    # Empty/None answers or patterns return None (unchecked), never vacuously True
    assert exact_check("anything", "").passed is None
    assert exact_check("anything", None).passed is None
    assert regex_check("anything", "").passed is None
    assert regex_check("anything", None).passed is None


def test_python_check_dataclass_future_annotations_and_sys_exit_guard():
    code = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Node:\n"
        "    val: int\n"
    )
    assert run_python_check(code, "assert Node(3).val == 3").passed is True

    # Solution calling sys.exit(0) must NOT pass the sentinel check
    cheat = "import sys\ndef solve():\n    sys.exit(0)\n"
    res = run_python_check(cheat, "assert solve() == 42")
    assert res.passed is False


def test_extract_solution_code_crlf_dedent_unclosed_and_prefer_python():
    text = (
        "Output:\r\n```\r\n42\r\n```\r\n"
        "Code:\r\n```python\r\n    def f(x):\r\n        return x + 1\r\n```\r\n"
    )
    code = extract_solution_code(text)
    assert code.startswith("def f(x):")
    assert run_python_check(code, "assert f(4) == 5").passed is True

    unclosed = "```python\ndef g():\n    return 9\n"
    assert run_python_check(extract_solution_code(unclosed), "assert g() == 9").passed is True


def test_builtin_datasets_references_pass_checks_and_no_split_leakage():
    from pathlib import Path
    from rsi.data import exclude_eval_leakage, load_tasks

    root = Path(__file__).parents[1]
    seed = load_tasks(root / "data" / "seed.jsonl")
    eval_tasks = load_tasks(root / "data" / "eval.jsonl")
    probes = load_tasks(root / "data" / "probes.jsonl")

    for name, rows in (("seed", seed), ("eval", eval_tasks)):
        for task in rows:
            if task.get("checks") and task.get("reference") is not None:
                res = grade_task(task, str(task["reference"]))
                assert res.passed is True, (
                    f"{name}:{task['id']} reference failed check: {res.detail}"
                )

    kept_seed = exclude_eval_leakage(seed, [*eval_tasks, *probes], threshold=0.70)
    assert len(kept_seed) == len(seed)
    kept_eval = exclude_eval_leakage(eval_tasks, probes, threshold=0.70)
    assert len(kept_eval) == len(eval_tasks)
