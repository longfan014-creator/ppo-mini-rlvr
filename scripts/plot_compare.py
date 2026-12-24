"""Audit the paired Countdown runs and plot sampled training and greedy test metrics."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
import numpy as np


METHODS = {"grpo": "GRPO", "ppo": "Standard PPO", "dual_clip": "Dual-Clip PPO"}
COLORS = {"base": "#8794A6", "grpo": "#087D78", "ppo": "#355AC2", "dual_clip": "#DB6024"}
STYLES = {"grpo": "-", "ppo": "-", "dual_clip": (0, (4, 2))}
INK, MUTED = "#142942", "#556881"
WINDOW = 5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_stats(cases, label):
    rows = [case[label] for case in cases]
    result = {}
    for count in (3, 4, None):
        subset = [case[label] for case in cases if count is None or len(case["numbers"]) == count]
        hits = sum(row["exact"] for row in subset)
        group = f"numbers_{count}" if count else "all"
        result[group] = {"correct": hits, "total": len(subset), "accuracy": hits / len(subset)}
    result["invalid_format"] = sum(not r["formatted"] for r in rows)
    result["wrong_numbers"] = sum(r["formatted"] and not r["used_exact_numbers"] for r in rows)
    result["wrong_result"] = sum(r["used_exact_numbers"] and not r["exact"] for r in rows)
    result["matched"] = sum(r["used_exact_numbers"] for r in rows)
    return result


def key(problem):
    return tuple(sorted(problem["numbers"])), problem["target"]


def collect(root):
    report = {"training": {}, "test": {}}
    curves = {}
    questions = {}
    base_answers = None
    responses = {}
    for method in METHODS:
        path = root / method
        cfg = read_json(path / "config.json")
        summary = read_json(path / "summary.json")
        updates = read_log(path / "metrics.jsonl")
        samples = read_log(path / "rollouts.jsonl")
        evaluation = read_json(path / "eval_compare.json")
        if cfg.get("task", "countdown") != "countdown" or evaluation.get("split", "dev") != "dev":
            raise ValueError("Use Countdown development evaluations for these plots")
        if cfg.pop("method") != method or report.setdefault("config", cfg) != cfg:
            raise ValueError(f"Different training settings in {path}")
        batch_size = evaluation.get("batch_size", cfg["rollout_batch_size"])
        if report.setdefault("eval_batch_size", batch_size) != batch_size:
            raise ValueError("Different evaluation batch sizes")
        if [row["step"] for row in updates] != list(range(1, cfg["steps"] + 1)):
            raise ValueError(f"Incomplete optimizer steps in {path}")
        if len(samples) != summary["rollouts"] or len(updates) != summary["optimizer_steps"]:
            raise ValueError(f"Inconsistent summary in {path}")
        cases = evaluation["cases"]
        responses[method] = [c["tuned"]["response"] for c in cases]
        answers = [(key(c), c["base"]["response"]) for c in cases]
        if base_answers is None:
            base_answers = answers
        elif answers != base_answers:
            raise ValueError("Base answers or question order differ between runs")
        digest = evaluation["test_sha256"]
        if report.setdefault("test_sha256", digest) != digest:
            raise ValueError("Test sets differ")
        held_out = {key(c) for c in cases}
        for row in samples:
            batch = row["problems"]
            if questions.setdefault(row["rollout"], batch) != batch:
                raise ValueError("Different questions for the same rollout index")
            if any(key(p) in held_out or (cfg["number_count"] and len(p["numbers"]) != cfg["number_count"]) for p in batch):
                raise ValueError("Training split or course mismatch")
        base = test_stats(cases, "base")
        if report["test"].setdefault("base", base) != base:
            raise ValueError("Base evaluation differs between runs")
        test = test_stats(cases, "tuned")
        test["gained"] = sum(c["tuned"]["exact"] and not c["base"]["exact"] for c in cases)
        test["lost"] = sum(c["base"]["exact"] and not c["tuned"]["exact"] for c in cases)
        test["eval_seconds"] = evaluation["summary"]["tuned"]["elapsed_s"]
        report["test"][method] = test
        fields = ("reward/mean", "exact_acc", "used_exact_numbers_rate", "format_rate",
                  "zero_std_group_ratio", "old_reward_zero_std_group_ratio", "resp_len")
        if "ties/shaped" in samples[0]:
            fields += ("ties/shaped", "ties/format")
        curves[method] = samples
        report["training"][method] = {
            **summary, "samples": len(samples) * cfg["prompts_per_rollout"] * cfg["group_size"],
            "means": {name: mean(row[name] for row in samples) for name in fields},
            "mean_kl": mean(row["kl"] for row in updates),
            "dual_clip_steps": sum(row["dual_clipfrac"] > 0 for row in updates),
            "mean_dual_clipfrac": mean(row["dual_clipfrac"] for row in updates),
        }
        if method != "grpo":
            report["training"][method]["critic_only_clip_steps"] = sum(
                row["grad_norm"] <= 1 < row["critic_grad_norm"] for row in updates
            )
    report["ppo_identical_responses"] = sum(
        a == b for a, b in zip(responses["ppo"], responses["dual_clip"], strict=True)
    )
    report["ppo_identical_rollouts"] = curves["ppo"] == curves["dual_clip"]
    return curves, report


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=14, pad=14, weight="bold", color=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDE5EC", linewidth=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, pad=6, labelsize=10)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def plot(curves, report, destination):
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "text.color": INK})
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.6))
    fig.subplots_adjust(left=.055, right=.975, top=.795, bottom=.135, wspace=.22, hspace=.52)
    cfg = report["config"]
    fig.text(.055, .938, "Countdown  /  三数字课程训练对比", fontsize=22, weight="bold")
    fig.text(.055, .891, f"{cfg['model_id'].split('/')[-1]}    ·    每组 {cfg['steps']} 次有效更新    ·    "
             f"每批 {cfg['prompts_per_rollout']} 题 × {cfg['group_size']} 条回答    ·    种子 {cfg['seed']}",
             color=MUTED, fontsize=11)
    panels = [("exact_acc", "训练采样  ·  精确率"), ("used_exact_numbers_rate", "训练采样  ·  数字匹配率"),
              ("reward/mean", "训练采样  ·  平均奖励"), ("zero_std_group_ratio", "训练采样  ·  同分组占比")]
    for ax, (metric, title) in zip(axes.flat, panels):
        style(ax, title)
        for method, rows in curves.items():
            values = [r[metric] for r in rows]
            window = min(WINDOW, len(values))
            rolling = np.convolve(values, np.ones(window) / window, mode="valid")
            ax.plot(range(window, len(values) + 1), rolling, color=COLORS[method],
                    linestyle=STYLES[method], linewidth=2.25, label=METHODS[method])
        if metric == "reward/mean":
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.06)
        ax.set_xlim(0, max(map(len, curves.values())) + 1)
        ax.set_xlabel("采样批次", color=MUTED, labelpad=6)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False,
               bbox_to_anchor=(.98, .975), handlelength=2.4, columnspacing=1.4, fontsize=11)
    ax = axes[1, 1]
    style(ax, "同一批回答  ·  增加数字奖励前后")
    for i, method in enumerate(METHODS):
        stats = report["training"][method]["means"]
        before = stats["old_reward_zero_std_group_ratio"]
        after = stats.get("ties/shaped", stats["zero_std_group_ratio"])
        ax.plot([i, i], [after, before], color=COLORS[method], linewidth=3, alpha=.55)
        for rate, filled, offset in [(before, False, 13), (after, True, -16)]:
            ax.scatter(i, rate, s=80, color=COLORS[method] if filled else "white",
                       edgecolors=COLORS[method], linewidths=2, zorder=3)
            ax.annotate(f"{rate:.1%}", (i, rate), xytext=(0, offset),
                        textcoords="offset points", ha="center", va="center", fontsize=10)
    ax.set_xticks(range(len(METHODS)), METHODS.values())
    ax.set_ylim(-.08, 1.1)
    ax.set_xlim(-.55, 2.55)
    ax.set_xlabel("同分组占比    ○ 格式与正确性    ● 加数字奖励", color=MUTED, labelpad=7)
    ax = axes[1, 2]
    style(ax, f"开发集  ·  贪心解码（批大小 {report['eval_batch_size']}）")
    groups = ["numbers_3", "numbers_4", "all"]
    x = np.arange(3)
    for idx, (method, scores) in enumerate(report["test"].items()):
        bars = ax.bar(x + (idx - 1.5) * .21, [scores[g]["accuracy"] for g in groups], .177,
                      color=COLORS[method])
        ax.bar_label(bars, labels=[str(scores[g]["correct"]) for g in groups], padding=3, fontsize=10)
    base = report["test"]["base"]
    ax.set_xticks(x, [f"{name}  ({base[g]['total']} 题)" for name, g in
                      zip(["三数字", "四数字", "全部"], groups)])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.17)
    note = f"曲线取最近 {WINDOW} 批均值，包含跳过的批次。每批只计一次。"
    if report["ppo_identical_rollouts"]:
        note += "    两种 PPO 的训练曲线完全重合，橙色虚线叠在蓝线上。"
    fig.text(.055, .048, note + "    灰柱为 Base，柱上数字为答对题数。", fontsize=10, color=MUTED)
    if "test_batch_size_16" in report:
        check = report["test_batch_size_16"]
        scores = [f"{label} {check[method]['numbers_3']['correct']}/{check[method]['numbers_3']['total']}"
                  for method, label in {"base": "Base", **METHODS}.items()]
        fig.text(.055, .019, "批大小 16 复测  ·  三数字题      " + "      ".join(scores),
                 fontsize=10, color=MUTED)
    fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    root = parser.parse_args().runs
    curves, report = collect(root)
    if all((root / method / "eval_bs16.json").exists() for method in METHODS):
        check = {}
        for method in METHODS:
            evaluation = read_json(root / method / "eval_bs16.json")
            if evaluation["test_sha256"] != report["test_sha256"] or evaluation["batch_size"] != 16:
                raise ValueError("Mismatched batch-size check")
            base = test_stats(evaluation["cases"], "base")
            if check.setdefault("base", base) != base:
                raise ValueError("Different Base scores in batch-size check")
            check[method] = test_stats(evaluation["cases"], "tuned")
        report["test_batch_size_16"] = check
    plot(curves, report, root / "comparison.png")
    (root / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
