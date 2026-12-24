"""Numeric GSM8K subset. Accept either canonical #### labels or plain numbers."""
from dataclasses import dataclass
from decimal import Decimal
import re

from .countdown import Score


def number(text):
    if not isinstance(text, str) or len(text) > 128:
        return None
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", text):
        return None
    return Decimal(text.replace(",", ""))


@dataclass(frozen=True)
class Problem:
    question: str
    answer: str

    def __post_init__(self):
        if not self.key or number(self.answer.rsplit("####", 1)[-1].strip()) is None:
            raise ValueError("Expected a question and numeric GSM8K label")

    @property
    def key(self):
        return " ".join(self.question.casefold().split())

    def messages(self):
        return messages(self)

    def verify(self, response):
        return verify(self, response)


def messages(problem):
    return [{"role": "user", "content": problem.question +
             "\nFinish with the numeric answer alone in <answer>...</answer>."}]


def verify(problem, response):
    if len(response) > 8192 or response.count("<answer>") != 1 or response.count("</answer>") != 1:
        return Score()
    match = re.search(r"<answer>([^<>]{1,128})</answer>\s*\Z", response)
    value = number(match[1].strip()) if match else None
    if value is None:
        return Score()
    return Score(formatted=True, exact=value == number(problem.answer.rsplit("####", 1)[-1].strip()))
