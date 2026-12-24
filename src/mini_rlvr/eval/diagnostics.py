"""Metrics computed from final answers only, independent of training reward."""
from collections import Counter
from math import comb
from fractions import Fraction
import operator
import re

from ..tasks.countdown import difficulty, verify


def template(text):
    match = re.search(r"<answer>([^<>]+)</answer>", text)
    if not match:
        return "MISSING"
    return re.sub(r"\d+", "N", re.sub(r"\s+", "", match[1]))


def paired(left, right):
    pairs = Counter(zip(left, right, strict=True))
    gained, lost = pairs[False, True], pairs[True, False]
    n = gained + lost
    p = min(1., 2 * sum(comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n)
    return {"gained": gained, "lost": lost, "mcnemar_exact_two_sided": p}


def baselines(problems):
    result = {}
    for name, n, pattern in (("sum", None, None), ("a+b-c", 3, "{}+{}-{}")):
        for count in ([n] if n else [3, 4, None]):
            rows = [p for p in problems if count is None or len(p.numbers) == count]
            hits = 0
            for p in rows:
                expr = pattern.format(*p.numbers) if pattern else "+".join(map(str, p.numbers))
                hits += verify(p, f"<answer>{expr}</answer>").exact
            result[f"{name}_{count or 'all'}"] = {"correct": hits, "total": len(rows)}
    # A target-aware search baseline. Each feasible signed sum can be written
    # with positive terms first, followed by subtractions (targets are positive).
    result["signed_sum_search"] = {"correct": sum(difficulty(p) != "needs_mul_div" for p in problems),
                                   "total": len(problems)}
    return result


def trace_flags(text, target):
    """Only audit complete binary integer equations. Never use them to pay reward."""
    match = re.search(r"<think>(.*?)</think>", text, re.S)
    checked = wrong = 0
    last = None
    if match:
        for part in re.split(r"[,;，；\n]", match[1]):
            claim = re.fullmatch(r"\s*(-?\d{1,12})\s*([+*/-])\s*(-?\d{1,12})\s*=\s*(-?\d{1,12})\s*", part)
            if not claim:
                last = None
                continue
            a, op, b, rhs = claim.groups()
            left, right, last = Fraction(a), Fraction(b), Fraction(rhs)
            fn = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}[op]
            wrong += (op == "/" and not right) or fn(left, right) != last
            checked += 1
    return checked, wrong, last is not None and last != target


def diagnostics(problems, responses, scores):
    rows = [(difficulty(p), template(text), score)
            for p, text, score in zip(problems, responses, scores, strict=True)]
    traces = [trace_flags(t, p.target) for p, t in zip(problems, responses)]
    templates = Counter(t for _, t, _ in rows)
    levels = {}
    for level in ("sum", "add_sub", "needs_mul_div"):
        subset = [s for d, _, s in rows if d == level]
        levels[level] = {"total": len(subset), "correct": sum(s.exact for s in subset)}
    return {
        "difficulty": levels,
        "trace": {
            "checked_equations": sum(x[0] for x in traces),
            "wrong_equations": sum(x[1] for x in traces),
            "correct_with_wrong_equation": sum(s.exact and wrong > 0 for s, (_, wrong, _) in zip(scores, traces)),
            "correct_last_claim_off_target": sum(s.exact and mismatch for s, (_, _, mismatch) in zip(scores, traces)),
        },
        "template_count": len(templates),
        "top3_fraction": sum(n for _, n in templates.most_common(3)) / len(rows),
        "templates": dict(templates.most_common()),
        "operators": {op: sum(op in t for t in templates.elements()) for op in ("(", "*", "/")},
        "correct_without_mul_div": sum(s.exact and "*" not in t and "/" not in t for _, t, s in rows),
    }
