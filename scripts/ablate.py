"""Matched Countdown development experiments. Print commands unless --execute is set."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "reward": {"shaped": ["--reward-mode", "shaped"], "format": ["--reward-mode", "format"],
               "exact": ["--reward-mode", "exact"]},
    "sampling": {"natural": ["--no-balanced"], "balanced": ["--balanced"]},
    "critic": {"linear": ["--critic-hidden", "0", "--critic-lr", "0.00002"],
               "linear_fast": ["--critic-hidden", "0"], "mlp": ["--critic-hidden", "128"]},
    "method": {m: ["--method", m] for m in ("ppo", "grpo", "dual_clip")},
    "stress": {m: ["--method", m, "--reward-mode", "shaped", "--dual-clip-c", "1.21",
                   "--learning-rate", "0.0002", "--target-kl", "0.25"] for m in ("ppo", "dual_clip")},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measure(run, shared=None):
    report = read(run / "eval_compare.json")
    summary = read(run / "summary.json")
    cfg = read(run / "config.json")
    if (report["split"] != "dev" or report["batch_size"] != 32 or report["config"] != cfg
            or summary["stop_reason"] != "steps" or summary["optimizer_steps"] != cfg["steps"]):
        raise ValueError(f"Non-comparable run {run}")
    if shared is not None:
        identity = (report["split_digest"], report["revision"], report["max_new_tokens"],
                    [case["base"]["response"] for case in report["cases"]])
        if shared.setdefault("evaluation", identity) != identity:
            raise ValueError(f"Different split, base answers or decoding settings in {run}")
    tuned = report["summary"]["tuned"]
    hard = tuned["difficulty"]["needs_mul_div"]
    updates = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    if len(updates) != cfg["steps"]:
        raise ValueError(f"Missing updates in {run}")
    batches = [json.loads(line) for line in (run / "rollouts.jsonl").read_text().splitlines()]
    if len(batches) != summary["rollouts"] or sum(sum(b["lengths"]) for b in batches) != summary["response_tokens"]:
        raise ValueError(f"Inconsistent sample budget in {run}")
    return {"accuracy": tuned["exact_acc"], "hard_accuracy": hard["correct"] / hard["total"],
            "top3_fraction": tuned["top3_fraction"], "templates": tuned["template_count"],
            "rollouts": summary["rollouts"], "tokens": summary["response_tokens"],
            "critic_mse_minus_mean": (mean(b["critic/mse"] - b["critic/mean_mse"] for b in batches)
                                      if cfg["method"] != "grpo" else None),
            "seconds": summary["elapsed_s"], "dual_steps": sum(x["dual_clipfrac"] > 0 for x in updates),
            "gained": report["paired"]["gained"], "lost": report["paired"]["lost"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=ARMS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[4060, 4061, 4062])
    parser.add_argument("--steps", type=int)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Repeated seed")
    steps = args.steps if args.steps is not None else (3 if args.experiment == "stress" else 150)
    if steps < 1:
        parser.error("Invalid step count")
    if args.execute:
        args.out.mkdir(parents=True, exist_ok=False)
    records = []
    shared = {}
    for seed in args.seeds:
        for arm, overrides in ARMS[args.experiment].items():
            path = str((args.out / f"{arm}-{seed}").resolve())
            commands = [[sys.executable, "scripts/train.py", "--config", "configs/countdown_v2.json",
                         "--steps", str(steps), "--seed", str(seed), "--out", path, *overrides],
                        [sys.executable, "scripts/eval_compare.py", "--run", path, "--batch-size", "32"]]
            record = {"arm": arm, "seed": seed, "commands": commands}
            for command in commands:
                print(subprocess.list2cmdline(command), flush=True)
                if args.execute:
                    status = subprocess.run(command, cwd=ROOT).returncode
                    if status:
                        record["failed"] = {"stage": command[1], "exit": status}
                        break
            if not args.execute:
                continue
            if "failed" not in record:
                try:
                    record["metrics"] = measure(Path(path), shared)
                except (ValueError, KeyError, OSError) as error:
                    record["failed"] = {"stage": "audit", "error": str(error)}
            records.append(record)
            with (args.out / "attempts.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps(record), file=log)
    if not args.execute:
        return
    if any("failed" in r for r in records):
        raise SystemExit("Incomplete matrix. See attempts.jsonl. No pooled result.")
    summary = {}
    for arm in ARMS[args.experiment]:
        rows = [r["metrics"] for r in records if r["arm"] == arm]
        summary[arm] = {k: {"mean": mean(row[k] for row in rows),
                            "sd": stdev(row[k] for row in rows) if len(rows) > 1 else None}
                        for k in rows[0] if rows[0][k] is not None}
    (args.out / "comparison.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
