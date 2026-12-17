import random

import pytest

from mini_rlvr.config import read_test_set
from mini_rlvr.tasks.countdown import Problem, messages, sample_problem, verify


def test_think_format_and_fixed_holdout():
    problems = read_test_set()
    keys = {p.key for p in problems}
    assert len(keys) == len(problems) >= 100
    assert problems == read_test_set()
    assert Problem((2, 4, 5), 18).key not in keys
    assert {len(p.numbers) for p in problems} == {3, 4}
    assert "<think>" in messages(problems[0])[0]["content"]
    text = "<think>4+5=9, 2*9=18</think><answer>2*(4+5)</answer>"
    assert verify(Problem((2, 4, 5), 18), text).reward == 1.3


def test_exact_rational_arithmetic_and_multiplicity():
    problem = Problem((3, 3, 8, 8), 24)
    assert verify(problem, "Use a fraction.\n<answer>8 / (3 - 8 / 3)</answer>").reward == 1.3
    assert verify(problem, "<answer>8 * 3</answer>").reward == 0.1
    assert verify(problem, "<answer>3 + 3 + 8 + 8</answer>").reward == 0.3


@pytest.mark.parametrize("expression", [
    "__import__('os').getcwd()", "(1).__class__", "[1][0]", "True", "1e3",
    "1//2", "2**10000000", "1 << 8", "x", "-1 + 2", "2 # + 3",
    "2" * 300, "("*240 + "1" + ")"*240,
])
def test_unsafe_or_unsupported_syntax(expression):
    assert verify(Problem((1, 2, 3), 6), f"<answer>{expression}</answer>").reward == 0


@pytest.mark.parametrize("text", ["1+2+3", "<answer></answer>",
    "<answer>1+2+3</answer> after", "<answer>0</answer><answer>1+2+3</answer>"])
def test_format(text):
    assert verify(Problem((1, 2, 3), 6), text).reward == 0


def test_division_by_zero():
    score = verify(Problem((1, 2, 2), 1), "<answer>1/(2-2)</answer>")
    assert score.used_exact_numbers and not score.exact and score.reward == 0.3


def test_multiset_reward_and_course():
    p = Problem((2, 2, 5), 9)
    assert verify(p, "<answer>5+2+2</answer>").reward == 1.3
    assert verify(p, "<answer>2*2+5</answer>").used_exact_numbers
    assert verify(p, "<answer>2*5-2</answer>").reward == .3
    assert verify(p, "<answer>5+4</answer>").reward == .1
    assert verify(p, "<answer>5+5-2</answer>").reward == .1
    assert verify(p, "<answer>2**2+5</answer>").reward == 0
    rng = random.Random(4060)
    assert all(len(sample_problem(rng, 3).numbers) == 3 for _ in range(100))


def test_seeded_problem_stream():
    left, right = random.Random(123), random.Random(123)
    problems = [sample_problem(left) for _ in range(50)]
    assert problems == [sample_problem(right) for _ in range(50)]
    assert {len(p.numbers) for p in problems} == {3, 4}
