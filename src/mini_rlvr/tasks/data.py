from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from ..config import ROOT, read_test_set
from . import gsm8k
from .countdown import difficulty


def load_splits(cfg):
    if cfg.task == "gsm8k":
        splits = {}
        for name in ("train", "dev", "final"):
            path = ROOT / Path(cfg.data_dir) / (name + ".jsonl")
            splits[name] = [gsm8k.Problem(**json.loads(line))
                            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        splits = {name: read_test_set(name) for name in ("dev", "final")}
    seen = set()
    for name, rows in splits.items():
        keys = {p.key for p in rows}
        if not keys or len(keys) != len(rows) or keys & seen:
            raise ValueError(f"Empty, duplicate or overlapping {name} split")
        seen.update(keys)
    return splits


def fingerprint(rows):
    data = json.dumps([asdict(p) for p in rows], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def draw_batch(cfg, rng, splits, held, sampler):
    problems = []
    for i in range(cfg.prompts_per_rollout):
        if cfg.task == "gsm8k":
            problem = rng.choice(splits["train"])
        else:
            for _ in range(10000):
                problem = sampler(rng, cfg.number_count)
                if problem.key in held:
                    continue
                if not cfg.balanced or (difficulty(problem) == "needs_mul_div") == bool(i % 2):
                    break
            else:
                raise RuntimeError("Unable to sample a non-held-out problem for this curriculum")
        problems.extend([problem] * cfg.group_size)
    return problems


def training_reward(score, mode):
    if mode == "exact":
        return float(score.exact)
    if mode == "format":
        return (int(score.formatted) + 10 * score.exact) / 10
    if mode == "shaped":
        return score.reward
    raise ValueError(mode)
