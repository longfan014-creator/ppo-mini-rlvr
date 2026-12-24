import ast
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import operator
import random
import re


@dataclass(frozen=True)
class Problem:
    numbers: tuple[int, ...]
    target: int

    def messages(self):
        return messages(self)

    def verify(self, text):
        return verify(self, text)

    @property
    def key(self):
        return tuple(sorted(self.numbers)), self.target


@dataclass(frozen=True)
class Score:
    formatted: bool = False
    exact: bool = False
    arithmetic: tuple[str, ...] = ()
    used_exact_numbers: bool = False

    @property
    def reward(self):
        return (self.formatted + 2 * self.used_exact_numbers + 10 * self.exact) / 10


OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
       ast.Mult: operator.mul, ast.Div: operator.truediv}


def verify(problem: Problem, response: str) -> Score:
    if len(response) > 8192 or response.count("<answer>") != 1 or response.count("</answer>") != 1:
        return Score()
    match = re.search(r"<answer>([^<>]{1,128})</answer>\s*\Z", response)
    if not match:
        return Score()
    expr = match[1].strip()
    if not re.fullmatch(r"[0-9+*/() \t-]+", expr):
        return Score()
    try:
        root = ast.parse(expr, mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return Score()
    nodes = list(ast.walk(root))
    allowed = (ast.BinOp, ast.Constant, *OPS)
    if len(nodes) > 48 or any(type(n) not in allowed for n in nodes):
        return Score()
    leaves = [n.value for n in nodes if isinstance(n, ast.Constant)]
    if any(type(n) is not int or n.bit_length() > 32 for n in leaves):
        return Score()
    matched = Counter(leaves) == Counter(problem.numbers)
    steps = []

    def compute(node):
        if isinstance(node, ast.Constant):
            return Fraction(node.value)
        left, right = compute(node.left), compute(node.right)
        result = OPS[type(node.op)](left, right)
        steps.append(f"{ast.unparse(node)} = {result}")
        return result

    try:
        value = compute(root)
        return Score(formatted=True, used_exact_numbers=matched,
                     exact=matched and value == problem.target, arithmetic=tuple(steps))
    except ZeroDivisionError:
        return Score(formatted=True, used_exact_numbers=matched)


def sample_problem(rng: random.Random, number_count: int | None = None) -> Problem:
    """Construct a solvable positive target from a random binary expression."""
    if number_count not in (None, 3, 4):
        raise ValueError("Countdown requires three or four numbers")
    while True:
        count = number_count or rng.choice((3, 4))
        numbers = tuple(rng.randint(1, 9) for _ in range(count))
        pool = list(numbers)
        while len(pool) > 1:
            rng.shuffle(pool)
            a, b = pool.pop(), pool.pop()
            choices = [a + b, a * b, abs(a - b)]
            if b and a % b == 0:
                choices.append(a // b)
            pool.append(rng.choice(choices))
        if 1 <= pool[0] <= 99:
            return Problem(numbers, pool[0])


def messages(problem: Problem):
    nums = ", ".join(map(str, problem.numbers))
    return [
        {"role": "system", "content": "Solve arithmetic puzzles. Use every given number exactly once. "
         "Use only +, -, *, / and parentheses. You may show short calculations in <think>...</think>. "
         "Finish with one expression in <answer>...</answer>, without an equals sign."},
        {"role": "user", "content": "Numbers: 2, 4, 5. Target: 18."},
        {"role": "assistant", "content": "<think>4+5=9, 2*9=18</think><answer>2*(4+5)</answer>"},
        {"role": "user", "content": f"Numbers: {nums}. Target: {problem.target}."},
    ]

def difficulty(problem):
    """All expressions built only from +/- reduce to a signed sum."""
    nums = problem.numbers
    if sum(nums) == problem.target:
        return "sum"
    if any(sum(x * sign for x, sign in zip(nums, signs)) == problem.target
           for signs in product((1, -1), repeat=len(nums))):
        return "add_sub"
    return "needs_mul_div"
