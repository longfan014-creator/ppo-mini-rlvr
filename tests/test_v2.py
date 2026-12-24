import json
import random
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock
from contextlib import nullcontext

import pytest
import torch

from mini_rlvr import train
from mini_rlvr.config import Config, ROOT
from mini_rlvr.eval import compare
from mini_rlvr.eval.diagnostics import baselines, diagnostics, paired, trace_flags
from mini_rlvr.models.policy import Rollout
from mini_rlvr.tasks.countdown import Problem, difficulty, sample_problem
from mini_rlvr.tasks.data import draw_batch, fingerprint, load_splits, training_reward


CFG = Config(**json.loads((ROOT / "configs/countdown_v2.json").read_text()))


@pytest.mark.parametrize("change", [
    {"dual_clip_c": 1.2}, {"critic_lr": 0}, {"learning_rate": float("nan")},
    {"max_stalled_rollouts": 0}, {"max_rollouts": -1}, {"reward_mode": "unknown"},
    {"critic_hidden": -2}, {"validate_every": -1}, {"prompts_per_rollout": 3},
])
def test_config_bounds(change):
    with pytest.raises(ValueError):
        replace(CFG, **change)


def test_reward_ablation_and_difficulty():
    problem = Problem((2, 5, 8), 26)
    assert difficulty(problem) == "needs_mul_div"
    assert difficulty(Problem((5, 5, 8), 2)) == "add_sub"
    assert difficulty(Problem((5, 5, 8), 18)) == "sum"
    for expr, expected in [("2*(5+8)", [1.3, 1.1, 1.]), ("2+5+8", [.3, .1, 0.]),
                           ("26", [.1, .1, 0.]), ("2**5", [0., 0., 0.])]:
        score = problem.verify(f"<answer>{expr}</answer>")
        assert [training_reward(score, mode) for mode in ("shaped", "format", "exact")] == expected


def test_split_balance_isolation_and_baselines():
    splits = load_splits(CFG)
    assert len(splits["dev"]) == 128 and len(splits["final"]) == 256
    held = {p.key for rows in splits.values() for p in rows}
    assert len(held) == 384
    rng = random.Random(4060)
    for _ in range(50):
        rows = draw_batch(CFG, rng, splits, held, sample_problem)
        assert len(rows) == 32 and not any(p.key in held for p in rows)
        assert sum(difficulty(p) == "needs_mul_div" for p in rows) == 16
        for i in range(0, 32, 8):
            assert len(set(rows[i:i+8])) == 1
    stats = baselines(splits["dev"])
    assert stats["sum_all"]["correct"] == stats["a+b-c_3"]["correct"] == 8
    assert stats["signed_sum_search"]["correct"] == 50


def test_trace_diagnostics_are_separate_from_scoring():
    text = "<think>5+5+8=18, 18-8=2</think><answer>5+5-8</answer>"
    assert trace_flags(text, 2) == (1, 1, False)
    assert trace_flags("<think>4+5+2=11, 4*5=20, 4+20=24</think>", 14) == (2, 0, True)
    assert trace_flags("<think>1/0=3, x=3</think>", 3) == (1, 1, False)
    p = Problem((5, 5, 8), 2)
    assert p.verify(text).exact
    assert diagnostics([p], [text], [p.verify(text)])["trace"]["correct_with_wrong_equation"] == 1


def test_templates_and_paired():
    p = Problem((2, 5, 8), 26)
    texts = ["<think>1/2</think><answer>2 * (5+8)</answer>", "bad", "<answer>2+5+8</answer>"]
    stats = diagnostics([p]*3, texts, [p.verify(text) for text in texts])
    assert stats["templates"] == {"N*(N+N)": 1, "MISSING": 1, "N+N+N": 1}
    assert stats["operators"] == {"(": 1, "*": 1, "/": 0}
    assert stats["difficulty"]["needs_mul_div"] == {"correct": 1, "total": 3}
    assert paired([True], [True])["mcnemar_exact_two_sided"] == 1.
    assert paired([False]*9+[True]*2, [True]*9+[False]*2)["mcnemar_exact_two_sided"] == pytest.approx(.0654296875)


def test_value_stats_token_weighted():
    y = torch.tensor([[0., 0.], [1., 1.]])
    mask = torch.tensor([[True, True], [True, False]])
    stats = train.value_diagnostics(y.clone(), y, mask)
    assert stats["critic/mean_mse"] == pytest.approx(2/9)
    assert stats["critic/zero_mse"] == pytest.approx(1/3)
    assert stats["critic/r2"] == 1.
    assert "critic/r2" not in train.value_diagnostics(y, torch.zeros_like(y), mask)
    assert train.build_critic(16, "cpu", 8)(torch.randn(2, 16)).count_nonzero() == 0


def test_gsm_local_data_and_eval(monkeypatch, tmp_path):
    cfg = replace(CFG, task="gsm8k", data_dir=str(tmp_path), balanced=False, number_count=None)
    for name in ("train", "dev", "final"):
        row = {"question": name + " question", "answer": "work here #### -1,234"}
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(row))
    splits = load_splits(cfg)
    p = splits["dev"][0]
    assert p.verify("<answer>-1234.0</answer>").exact
    assert not p.verify("<answer>-12,34</answer>").formatted
    assert not p.verify("<answer>-1234</answer> extra").exact
    assert "-1,234" not in str(p.messages())
    assert draw_batch(cfg, random.Random(1), splits, set(), None) == [splits["train"][0]] * 32
    (tmp_path / "config.json").write_text(json.dumps(asdict(cfg)))
    (tmp_path / "splits.json").write_text(json.dumps({k: fingerprint(v) for k,v in splits.items()}))
    model = SimpleNamespace(disable_adapter=nullcontext)
    monkeypatch.setattr(compare, "load_policy", lambda *args, **kwargs: (model, None))
    monkeypatch.setattr(compare, "generate", lambda *args, **kwargs: SimpleNamespace(text=["<answer>-1234</answer>"]))
    report = tmp_path / "result.json"
    compare.compare(tmp_path, report, split="final")
    saved = json.loads(report.read_text())
    assert saved["summary"]["tuned"]["correct"] == 1 and saved["cases"][0]["question"] == "final question"
    (tmp_path / "final.jsonl").write_text(json.dumps({"question": "changed", "answer": "123"}))
    with pytest.raises(ValueError, match="changed"):
        compare.compare(tmp_path, report, split="final")
    (tmp_path / "final.jsonl").write_text(json.dumps({"question": "  DEV Question ", "answer": "0"}))
    with pytest.raises(ValueError, match="overlapping"):
        load_splits(cfg)


def mock_training(monkeypatch):
    model = torch.nn.Linear(1, 1)
    model.device = torch.device("cpu")
    model.config = SimpleNamespace(hidden_size=1)
    model.save_pretrained = Mock()
    monkeypatch.setattr(train, "load_policy", lambda cfg: (model, None))
    for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved", "get_device_name"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    monkeypatch.setattr(train, "sample_problem", lambda *args: Problem((1, 2, 3), 6))
    return model


@pytest.mark.parametrize("kind", ["ties", "kl", "empty_ppo"])
def test_budget_exhaustion(monkeypatch, tmp_path, kind):
    mock_training(monkeypatch)
    cfg = replace(CFG, method="ppo" if kind == "empty_ppo" else "grpo", balanced=False,
                  prompts_per_rollout=1, group_size=2, max_stalled_rollouts=2)
    texts = ["bad", "<answer>1+2+3</answer>" if kind == "kl" else "bad"]
    rollout = Rollout(None, None, torch.ones(2, 1, dtype=torch.bool), texts)
    monkeypatch.setattr(train, "generate", lambda *args, **kwargs: rollout)
    monkeypatch.setattr(train, "snapshots", lambda *args: (torch.zeros(2, 1),)*3)
    update = Mock(return_value=({"old_kl": 99.}, True))
    monkeypatch.setattr(train, "update", update)
    run = tmp_path / "stalled"
    with pytest.raises(RuntimeError, match="max_stalled_rollouts"):
        train.train(cfg, run)
    assert update.call_count == (2 if kind == "kl" else 0)
    summary = json.loads((run / "summary.json").read_text())
    assert summary["rollouts"] == 2 and summary["optimizer_steps"] == 0
    assert (run / "checkpoint.pt").exists()


def test_resume_preserves_state_logs_and_does_not_modify_source(monkeypatch, tmp_path):
    model = mock_training(monkeypatch)
    cfg = replace(CFG, method="grpo", balanced=False, prompts_per_rollout=1, group_size=2,
                  checkpoint_every=1, epochs_per_rollout=1, steps=2, max_rollouts=1, validate_every=1)
    rollout = Rollout(None, None, torch.ones(2, 1, dtype=torch.bool), ["bad", "<answer>1+2+3</answer>"])
    monkeypatch.setattr(train, "generate", lambda *args, **kwargs: rollout)
    monkeypatch.setattr(train, "snapshots", lambda *args: (torch.zeros(2, 1),)*3)
    monkeypatch.setattr(train, "validate", lambda *args: {"exact_acc": 0.})
    def step(cfg, model, critic, optimizer, *args):
        optimizer.zero_grad()
        model.weight.sum().backward()
        optimizer.step()
        return {"old_kl": 0.}, False
    monkeypatch.setattr(train, "update", step)
    first, second = tmp_path / "first", tmp_path / "second"
    with pytest.raises(RuntimeError, match="max_rollouts"):
        train.train(cfg, first)
    original = model.weight.detach().clone()
    with (first / "metrics.jsonl").open("ab") as f:
        f.write(b"partial")
    with torch.no_grad():
        model.weight.fill_(99)
    train.train(replace(cfg, max_rollouts=2), second, first / "checkpoint.pt")
    torch.testing.assert_close(model.weight, original - cfg.learning_rate)
    assert (first / "metrics.jsonl").read_bytes().endswith(b"partial")
    assert [json.loads(s)["step"] for s in (second / "metrics.jsonl").read_text().splitlines()] == [1, 2]
    assert len((second / "validation.jsonl").read_text().splitlines()) == 2
    state = torch.load(second / "checkpoint.pt", weights_only=True)
    assert state["optimizer"]["state"][0]["step"].item() == 2
    with pytest.raises(ValueError, match="mismatch"):
        train.train(replace(cfg, seed=42), tmp_path / "bad", first / "checkpoint.pt")
