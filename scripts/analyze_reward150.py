"""Recompute the PPO reward comparison using development data and rollout logs only."""
import argparse
import ast
from collections import Counter
import csv
from dataclasses import asdict
from itertools import combinations
import json
from math import isclose, isfinite
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mini_rlvr.config import Config, read_test_set
from mini_rlvr.eval.diagnostics import baselines, diagnostics, paired, template
from mini_rlvr.tasks.countdown import Problem, difficulty, verify
from mini_rlvr.tasks.data import fingerprint, training_reward

MODES = ("shaped", "format", "exact")
SEEDS = (4060, 4061, 4062)
DEV = read_test_set("dev")
DEV_KEYS = {p.key for p in DEV}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, name):
    check(isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-6), f"{name}: {actual} vs {expected}")


def verify_training(run, cfg, stream):
    updates = lines(run / "metrics.jsonl")
    batches = lines(run / "rollouts.jsonl")
    summary = read(run / "summary.json")
    check(summary["stop_reason"] == "steps" and summary["optimizer_steps"] == cfg.steps, "incomplete")
    check([u["step"] for u in updates] == list(range(1, cfg.steps+1)), "step order")
    check(all(isfinite(v) for u in updates for v in u.values()), "nonfinite metric")
    check(len(batches) == summary["rollouts"], "rollout count")
    last = tokens = total_reward = 0
    for i, b in enumerate(batches, 1):
        check(b["rollout"] == i and b["step_before"] == last, "rollout order")
        end = b["step_after"]
        check(0 <= end-last <= cfg.epochs_per_rollout and
              all(u["rollout"] == i for u in updates[last:end]), "rollout step mapping")
        check(stream.setdefault((cfg.seed, i), b["problems"]) == b["problems"], "question stream")
        questions = [Problem(tuple(p["numbers"]), p["target"]) for p in b["problems"]]
        check(len(questions) == cfg.prompts_per_rollout and
              sum(difficulty(q) == "needs_mul_div" for q in questions)*2 == len(questions)
              and all(q.key not in DEV_KEYS and len(q.numbers) == 3 for q in questions), "sampling")
        repeated = [q for q in questions for _ in range(cfg.group_size)]
        scores = [verify(p, t) for p, t in zip(repeated, b["responses"], strict=True)]
        rewards = [training_reward(s, cfg.reward_mode) for s in scores]
        check(rewards == b["rewards"], "training labels")
        lengths = b["lengths"]
        check(len(lengths) == len(scores) and all(1 <= n <= cfg.max_new_tokens for n in lengths), "lengths")
        close(statistics.mean(rewards), b["reward/mean"], "mean reward")
        close(statistics.mean(s.exact for s in scores), b["exact_acc"], "train acc")
        n = sum(lengths)
        sy = sum(r*l for r, l in zip(rewards, lengths))
        sy2 = sum(r*r*l for r, l in zip(rewards, lengths))
        mu = sy/n
        close(b["critic/zero_mse"], sy2/n, "zero mse")
        close(b["critic/mean_mse"], sy2/n - mu*mu, "mean mse")
        if end > last:
            close(b["critic/mse"], updates[last]["value_loss"], "pre-update critic")
        # A feasible online baseline uses only earlier rewards. The current batch
        # mean is an oracle constant and cannot be used for online prediction.
        previous_mean = total_reward/tokens if tokens else 0.
        b["prior_mse"] = sy2/n - 2*previous_mean*mu + previous_mean**2
        b["tokens"] = n
        tokens += n
        total_reward += sy
        last = end
    check(last == cfg.steps and tokens == summary["response_tokens"], "budget")
    return batches, summary


def critic(rows):
    def avg(key):
        return sum(b[key]*b["tokens"] for b in rows)/sum(b["tokens"] for b in rows)
    mse, oracle, online = map(avg, ("critic/mse", "critic/mean_mse", "prior_mse"))
    # Sum the residual variance within each rollout. A tied-reward rollout
    # has no stored explained variance, so omit it for this statistic alone.
    good = [b for b in rows if "critic/explained_variance" in b]
    variance = sum(b["critic/mean_mse"]*b["tokens"] for b in good)
    ev = sum(b["critic/explained_variance"]*b["critic/mean_mse"]*b["tokens"] for b in good)
    return dict(mse=mse, zero=avg("critic/zero_mse"), oracle=oracle, prior=online,
                r2=1-mse/oracle if oracle else None, prior_skill=1-mse/online if online else None,
                ev=ev/variance if variance else None, ev_batches=len(good), batches=len(rows),
                wins=sum(b["critic/mse"] < b["critic/mean_mse"] for b in rows))


def canonical(node):
    """Ignore redundant parentheses and swaps of the operands of + or *."""
    if isinstance(node, ast.Constant):
        return "N"
    a, b = canonical(node.left), canonical(node.right)
    if isinstance(node.op, (ast.Add, ast.Mult)) and b < a:
        a, b = b, a
    return f"{type(node.op).__name__}({a},{b})"


def evaluation(cases, label):
    texts = [c[label]["response"] for c in cases]
    scores = [verify(p, t) for p, t in zip(DEV, texts, strict=True)]
    hits = [s.exact for s in scores]
    check(hits == [c[label]["exact"] for c in cases], "eval labels")
    diag = diagnostics(DEV, texts, scores)
    hard = [difficulty(p) == "needs_mul_div" for p in DEV]
    multi = [("*" in template(t) or "/" in template(t)) for t in texts]
    sizes = Counter(len(p.numbers) for p, s in zip(DEV, scores) if s.exact)
    matched = sum(s.used_exact_numbers for s in scores)
    valid = Counter(template(t) for t,s in zip(texts,scores) if s.used_exact_numbers)
    trees = Counter(canonical(ast.parse(t.split("<answer>")[1].split("</answer>")[0].strip(),
                                        mode="eval").body)
                    for t,s in zip(texts,scores) if s.used_exact_numbers)
    diag["matched_templates"] = dict(valid.most_common())
    diag["matched_trees"] = dict(trees.most_common())
    result = dict(correct=sum(hits), n3=sizes[3], n4=sizes[4], matched=matched,
                  valid_templates=len(valid), valid_trees=len(trees),
                  valid_top3=sum(n for _,n in valid.most_common(3))/matched if matched else None,
                  tree_top3=sum(n for _,n in trees.most_common(3))/matched if matched else None,
                  hard3=sum(len(p.numbers)==3 and h and ok for p,h,ok in zip(DEV,hard,hits)),
                  hard4=sum(len(p.numbers)==4 and h and ok for p,h,ok in zip(DEV,hard,hits)),
                  formatted=sum(s.formatted for s in scores),
                  hard=diag["difficulty"]["needs_mul_div"]["correct"],
                  sum_hits=diag["difficulty"]["sum"]["correct"],
                  add_sub_hits=diag["difficulty"]["add_sub"]["correct"],
                  hard_attempts=sum(h and m for h, m in zip(hard, multi)),
                  hard_matched_attempts=sum(h and m and s.used_exact_numbers for h,m,s in zip(hard,multi,scores)),
                  multi=sum(multi), mul=diag["operators"]["*"], div=diag["operators"]["/"],
                  parentheses=diag["operators"]["("], templates=diag["template_count"],
                  top3=diag["top3_fraction"], top1=max(diag["templates"].values())/len(DEV),
                  missing=diag["templates"].get("MISSING",0),
                  pure_add_correct=diag["correct_without_mul_div"])
    return result, hits, diag


def run_analysis(root, partial=False):
    entries, trajectories, details, hits, stream = [], [], {}, {}, {}
    base, base_hits, base_text = None, None, None
    for seed in SEEDS:
        for mode in MODES:
            name = f"{mode}-{seed}"
            run = root / name
            if not (run / "eval_compare.json").exists() and partial:
                continue
            cfg = Config(**dict(read(ROOT / "configs/countdown_v2.json"), seed=seed, reward_mode=mode))
            report = read(run / "eval_compare.json")
            check(report["split"] == "dev" and report["batch_size"] == 32 and
                  report["split_digest"] == fingerprint(DEV) and report["decoding"] == "greedy", "dev split")
            check(asdict(cfg) == read(run / "config.json") == report["config"], "configuration")
            batches, summary = verify_training(run, cfg, stream)
            cases = report["cases"]
            check(all(c["numbers"] == list(p.numbers) and c["target"] == p.target
                      for c,p in zip(cases, DEV, strict=True)), "case order")
            texts = [c["base"]["response"] for c in cases]
            if base is None:
                base, base_hits, _ = evaluation(cases, "base")
                base_text = texts
            check(texts == base_text, "Base responses changed")
            row, hits[name], diag = evaluation(cases, "tuned")
            check(row["correct"] == report["summary"]["tuned"]["correct"], "hit count")
            check(all(report["summary"]["tuned"][k] == v for k,v in diag.items()
                      if k not in ("matched_templates", "matched_trees")), "diagnostics")
            row.update(paired(base_hits, hits[name]))
            values = critic(batches)
            late = critic(batches[-20:])
            for prefix, metrics in [("all_", values), ("late_", late)]:
                row.update({prefix+k:v for k,v in metrics.items()})
            val = lines(run / "validation.jsonl")
            check([v["rollout"] for v in val] == list(range(10,len(batches)+1,10)), "dev trajectory")
            for v in val:
                trajectories.append(dict(mode=mode, seed=seed, step=v["step"], rollout=v["rollout"],
                    correct=round(v["exact_acc"]*len(DEV)), hard=v["difficulty"]["needs_mul_div"]["correct"],
                    templates=v["template_count"], top3=v["top3_fraction"]))
            row.update(rollouts=len(batches), tokens=summary["response_tokens"], seconds=summary["elapsed_s"],
                       skipped=summary["skipped_no_signal_ppo"], kl_stops=summary["kl_stopped_rollouts"])
            entries.append(dict(mode=mode, seed=seed, **row))
            details[name] = dict(diag=diag, correct_indices=[i for i,h in enumerate(hits[name]) if h])
    comparisons = {}
    for seed in SEEDS:
        for a,b in combinations(MODES,2):
            left, right = f"{a}-{seed}", f"{b}-{seed}"
            if left in hits and right in hits:
                comparisons[f"{left} to {right}"] = paired(hits[left], hits[right])
    groups = {}
    for mode in MODES:
        rows = [e for e in entries if e["mode"] == mode]
        if not rows:
            continue
        groups[mode] = {}
        for key in rows[0]:
            if key in ("mode","seed"):
                continue
            vals = [r[key] for r in rows if r[key] is not None]
            if vals:
                groups[mode][key] = dict(mean=statistics.mean(vals),
                                          sd=statistics.stdev(vals) if len(vals)>1 else None)
    return dict(baselines=baselines(DEV), base=base, runs=entries, groups=groups, pairs=comparisons,
                trajectories=trajectories, details=details)


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter, MaxNLocator

    ink, muted = "#14283C", "#52667B"
    colors = ("#1565BC", "#CF5311", "#008475")
    markers = ("o", "D", "s")
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "text.color": ink})
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    fig.subplots_adjust(left=.113, right=.928, top=.77, bottom=.145, wspace=.48, hspace=.70)
    fig.text(.037, .925, "Countdown   /   三种奖励在开发集上的表现", weight="bold", fontsize=22)
    fig.text(.038, .868, "PPO   ·   每组 150 步   ·   128 题贪心评测   ·   右列为三个种子的均值",
             fontsize=12, color=muted)
    legend = [Line2D([], [], marker=m, color=c, linestyle="none", markersize=9, label=str(seed))
              for seed, m, c in zip(SEEDS, markers, colors)]
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.965, .957),
               ncol=3, frameon=False, fontsize=12, columnspacing=1, handlelength=1)
    panels = [
        ("correct", "总答对数   / 128", 8, "全加法基线 8 题"),
        ("hard", "必须用乘除的题答对数   / 78", 2, "Base 2 题"),
        ("top3", "前三种模板的回答占比", result["base"]["top3"], "Base 54.7%"),
        ("all_prior_skill", "Critic 相对历史均值的误差降幅", 0, "零为持平")]
    for ax, (key, title, reference, caption) in zip(axs.flat, panels):
        values = [e[key] for e in result["runs"]]
        pct = key in ("top3", "all_prior_skill")
        if key == "all_prior_skill":
            limit = max(abs(x) for x in values)*1.18
            ax.set_xlim(-limit, limit)
        elif key == "top3":
            ax.set_xlim(-.03, 1.03)
        else:
            ax.set_xlim(-.5, max(max(values), reference)+1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=not pct))
        if pct:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1 if key == "all_prior_skill" else 0))
        ax.axvline(reference, color="#7A899A", linestyle="--", lw=1.25, zorder=1)
        ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=14)
        ax.set_yticks([2, 1, 0], ["shaped", "format", "exact"])
        ax.set_ylim(-.46, 2.46)
        ax.tick_params(axis="both", colors=muted, length=0, pad=7, labelsize=11)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DFE6EE", linewidth=.8)
        ax.set_axisbelow(True)
        for y, mode in zip((2,1,0), MODES):
            series = [e[key] for e in result["runs"] if e["mode"] == mode]
            ax.hlines(y, *ax.get_xlim(), color="#E9EFF5", lw=1, zorder=0)
            for x, dy, marker, color in zip(series, (.135,0,-.135), markers, colors):
                ax.scatter(x, y+dy, color=color, marker=marker, s=76, zorder=3,
                           edgecolors="white", linewidth=.8)
            avg = statistics.mean(series)
            ax.text(1.03, y, f"{avg:.1%}" if pct else f"{avg:.1f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=12, weight="bold")
        ax.text(0, -.30, f"虚线   {caption}", transform=ax.transAxes, color=muted, fontsize=10)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plot", action="store_true", help="Render the seed comparison in --out")
    args = parser.parse_args()
    if args.plot and not args.out:
        parser.error("--plot requires --out")
    result = run_analysis(args.root)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out/"analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        for key in ("runs", "trajectories"):
            rows = result[key]
            with (args.out/f"{key}.csv").open("w", encoding="utf-8-sig", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        if args.plot:
            plot(result, args.out/"overview.png")
    print(json.dumps(result["runs"], indent=2))
