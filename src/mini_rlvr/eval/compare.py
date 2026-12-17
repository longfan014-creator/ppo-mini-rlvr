from contextlib import nullcontext
import hashlib
import json
import time

import torch

from ..config import Config, ROOT, read_test_set
from ..models.policy import generate, load_policy
from ..tasks.countdown import verify


@torch.no_grad()
def compare(run, destination, batch_size=None):
    cfg = Config(**json.loads((run / "config.json").read_text()))
    if batch_size is None:
        batch_size = cfg.rollout_batch_size
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    model, tokenizer = load_policy(cfg, adapter=run / "adapter")
    problems = read_test_set()
    cases = [{"numbers": list(p.numbers), "target": p.target} for p in problems]
    summary = {}
    for label in ("base", "tuned"):
        started = time.perf_counter()
        with model.disable_adapter() if label == "base" else nullcontext():
            rollout = generate(model, tokenizer, problems, cfg.max_new_tokens, sample=False,
                               rollout_batch_size=batch_size)
            for case, p, response in zip(cases, problems, rollout.text, strict=True):
                score = verify(p, response)
                case[label] = {"response": response, "formatted": score.formatted,
                               "used_exact_numbers": score.used_exact_numbers,
                               "exact": score.exact, "reward": score.reward,
                               "verifier_steps": score.arithmetic}
        correct = sum(c[label]["exact"] for c in cases)
        summary[label] = {"correct": correct, "total": len(cases), "exact_acc": correct / len(cases),
                          "format_rate": sum(c[label]["formatted"] for c in cases) / len(cases),
                          "used_exact_numbers_rate": sum(c[label]["used_exact_numbers"] for c in cases) / len(cases),
                          "elapsed_s": time.perf_counter() - started}
        for n in (3, 4):
            subset = [c[label] for c in cases if len(c["numbers"]) == n]
            if subset:
                hits = sum(s["exact"] for s in subset)
                summary[label][f"numbers_{n}"] = {"correct": hits, "total": len(subset),
                                                 "exact_acc": hits / len(subset)}
    report = {"model": cfg.model_id, "revision": cfg.revision, "adapter": str(run / "adapter"),
              "decoding": "greedy", "max_new_tokens": cfg.max_new_tokens, "batch_size": batch_size,
              "test_sha256": hashlib.sha256((ROOT / "configs/countdown_test.json").read_bytes()).hexdigest(),
              "summary": summary, "cases": cases}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    # Show changed answers first. The JSON retains every original completion.
    examples = sorted(cases, key=lambda c: (c["base"]["response"] != c["tuned"]["response"],
                                             c["base"]["exact"] or c["tuned"]["exact"]), reverse=True)
    for case in examples[:3]:
        print(f"\n{case['numbers']} -> {case['target']}")
        for label in ("base", "tuned"):
            result = case[label]
            print(f"  {label}: {result['response']!r}; exact={result['exact']}")
            print("  arithmetic:", " | ".join(result["verifier_steps"]))
    print(f"\nAll paired results: {destination}")
