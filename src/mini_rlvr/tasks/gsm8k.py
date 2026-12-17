"""Reserved task interface for future GSM8K integration."""
from dataclasses import dataclass

from .countdown import Score


@dataclass(frozen=True)
class Problem:
    question: str
    answer: str


def messages(problem: Problem):
    return [{"role": "user", "content": problem.question}]


def verify(problem: Problem, response: str) -> Score:
    raise NotImplementedError("GSM8K answer normalization and scoring are pending.")
