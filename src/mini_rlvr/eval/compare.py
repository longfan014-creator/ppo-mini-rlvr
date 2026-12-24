from contextlib import nullcontext
import hashlib
from dataclasses import asdict
import json
import time

import torch

from ..config import Config, ROOT
from ..models.policy import generate, load_policy
from ..tasks.data import fingerprint, load_splits, training_reward
from .diagnostics import baselines, diagnostics, paired


@torch.no_grad()
def compare(run, destination, batch_size=None, split='dev'):
    cfg = Config(**json.loads((run / "config.json").read_text(encoding="utf-8")))
    if batch_size is None:
        batch_size = cfg.rollout_batch_size
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    if split not in {"dev", "final"}:
        raise ValueError("Evaluation only supports dev and final")
    problems = load_splits(cfg)[split]
    digest = fingerprint(problems)
    manifest = run / "splits.json"
    if manifest.exists():
        if json.loads(manifest.read_text())[split] != digest:
            raise ValueError("Split changed since training")
    elif split != "dev":
        raise ValueError("Final evaluation requires a training split manifest")
    model, tokenizer = load_policy(cfg, adapter=run / "adapter")
    cases = [asdict(p) if cfg.task == "countdown" else
             {"question": p.question, "target": p.answer.rsplit("####", 1)[-1].strip()} for p in problems]
    summary = {}
    for label in ("base", "tuned"):
        started = time.perf_counter()
        with model.disable_adapter() if label == "base" else nullcontext():
            rollout = generate(model, tokenizer, problems, cfg.max_new_tokens, sample=False,
                               rollout_batch_size=batch_size)
            scores = []
            for case, p, response in zip(cases, problems, rollout.text, strict=True):
                score = p.verify(response)
                scores.append(score)
                case[label] = {"response": response, "formatted": score.formatted,
                               "used_exact_numbers": score.used_exact_numbers,
                               "exact": score.exact, "reward": training_reward(score, cfg.reward_mode),
                               "verifier_steps": score.arithmetic}
        correct = sum(c[label]["exact"] for c in cases)
        summary[label] = {"correct": correct, "total": len(cases), "exact_acc": correct / len(cases),
                          "format_rate": sum(c[label]["formatted"] for c in cases) / len(cases),
                          "used_exact_numbers_rate": sum(c[label]["used_exact_numbers"] for c in cases) / len(cases),
                          "elapsed_s": time.perf_counter() - started}
        if cfg.task != "countdown":
            del summary[label]["used_exact_numbers_rate"]
            continue
        summary[label].update(diagnostics(problems, rollout.text, scores))
        for n in (3, 4):
            subset = [c[label] for c in cases if len(c["numbers"]) == n]
            if subset:
                hits = sum(s["exact"] for s in subset)
                summary[label][f"numbers_{n}"] = {"correct": hits, "total": len(subset),
                                                 "exact_acc": hits / len(subset)}
    # Preserve the historical raw file hash for existing plot scripts.
    test_hash = digest
    if cfg.task == "countdown":
        filename = "countdown_test.json" if split == "dev" else "countdown_final.json"
        test_hash = hashlib.sha256((ROOT / "configs" / filename).read_bytes()).hexdigest()
    report = {"task": cfg.task, "split": split, "split_digest": digest, "config": asdict(cfg),
              "paired": paired([c["base"]["exact"] for c in cases], [c["tuned"]["exact"] for c in cases]),
              "model": cfg.model_id, "revision": cfg.revision, "adapter": str(run / "adapter"),
              "decoding": "greedy", "max_new_tokens": cfg.max_new_tokens, "batch_size": batch_size,
              "test_sha256": test_hash,
              "summary": summary, "cases": cases}
    if cfg.task == "countdown":
        report["baselines"] = baselines(problems)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    # Show changed answers first. The JSON retains every original completion.
    examples = sorted(cases, key=lambda c: (c["base"]["response"] != c["tuned"]["response"],
                                             c["base"]["exact"] or c["tuned"]["exact"]), reverse=True)
    for case in examples[:3]:
        print(case.get("question") or (case["numbers"], case["target"]))
        for label in ("base", "tuned"):
            result = case[label]
            print(f"  {label}: {result['response']!r}; exact={result['exact']}")
            print("  arithmetic:", " | ".join(result["verifier_steps"]))
    print(f"\nAll paired results: {destination}")
