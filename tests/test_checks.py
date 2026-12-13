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
