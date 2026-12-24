"""Re-score saved reports and compare templates and difficulty. No model required."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mini_rlvr.config import read_test_set
from mini_rlvr.eval.diagnostics import baselines, diagnostics, paired


def audit(report):
    problems = read_test_set(report.get("split", "dev"))
    cases = report["cases"]
    for p, c in zip(problems, cases, strict=True):
        if p.numbers != tuple(c["numbers"]) or p.target != c["target"]:
            raise ValueError("Mismatched question or order")
    results = {"baselines": baselines(problems)}
    hits = {}
    for label in ("base", "tuned"):
        texts = [c[label]["response"] for c in cases]
        scores = [p.verify(t) for p, t in zip(problems, texts)]
        hits[label] = [s.exact for s in scores]
        if hits[label] != [c[label]["exact"] for c in cases]:
            raise ValueError(f"Incorrect {label} labels")
        results[label] = {"correct": sum(hits[label]), **diagnostics(problems, texts, scores)}
    results["paired"] = paired(hits["base"], hits["tuned"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.reports:
        print(json.dumps({str(path): audit(json.loads(path.read_text(encoding="utf-8")))}, indent=2))
