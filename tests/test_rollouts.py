import json
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from transformers import BatchEncoding

from mini_rlvr import train
from mini_rlvr.config import Config, ROOT, read_test_set
from mini_rlvr.models.policy import Rollout, generate
from mini_rlvr.tasks.countdown import Problem


def test_chunked_sampling_preserves_eos_zero_order_and_mask():
    prompts = torch.tensor([[9, 1], [1, 2], [9, 3], [3, 4], [9, 5]])
    tokenizer = Mock(pad_token_id=9, eos_token_id=8)
    tokenizer.return_value = BatchEncoding({"input_ids": prompts, "attention_mask": prompts.ne(9).long()})
    tokenizer.batch_decode.side_effect = lambda ids, **kw: [str(row[0].item()) for row in ids]
    model = Mock(device="cpu", generation_config=SimpleNamespace(eos_token_id=0))
    completions = iter([[[1, 0], [2, 0]], [[3, 0, 9], [4, 1, 0]], [[5]]])

    def sample(input_ids, attention_mask, generation_config):
        assert generation_config.eos_token_id == [0] and generation_config.use_cache
        assert torch.equal(attention_mask, input_ids.ne(9))
        return torch.cat((input_ids, torch.tensor(next(completions))), dim=1)

    model.generate.side_effect = sample
    result = generate(model, tokenizer, read_test_set()[:5], 3, True, rollout_batch_size=2)
    assert model.generate.call_count == 3
    assert result.text == ["1", "2", "3", "4", "5"]
    assert result.mask.tolist() == [[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 0, 0]]
    assert torch.equal(result.ids[:, :2], prompts)
    assert torch.equal(result.attention[:, 2:], result.mask)
    assert result.ids[-1].tolist() == [9, 5, 5, 9, 9]


def test_grpo_skips_ties_and_resamples_after_kl_stop(monkeypatch, tmp_path):
    cfg = Config("tiny", "", "grpo", 3, 2, 1, 2, 2, 8, .01, .01, .1, 11)
    model = torch.nn.Linear(1, 1)
    model.device = torch.device("cpu")
    model.save_pretrained = Mock()
    monkeypatch.setattr(train, "load_policy", lambda cfg: (model, None))
    for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved", "get_device_name"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    held = read_test_set()[0]
    p = Problem((1, 2, 3), 6)
    assert p.key not in {q.key for q in read_test_set()}
    stream = iter([Problem(tuple(reversed(held.numbers)), held.target), p, p, p])
    monkeypatch.setattr(train, "sample_problem", lambda rng, number_count: next(stream))
    correct = "<answer>1+2+3</answer>"
    texts = iter([[correct, correct], [correct, "invalid"], [correct, "invalid"]])
    mask = torch.ones(2, 1, dtype=torch.bool)

    def rollout(model, tokenizer, problems, max_tokens, sample, rollout_batch_size):
        assert problems == [p, p]
        return Rollout(None, None, mask, next(texts))

    monkeypatch.setattr(train, "generate", rollout)
    values = torch.zeros(2, 1)
    snapshots = Mock(return_value=(values, values, None))
    monkeypatch.setattr(train, "snapshots", snapshots)
    ok = ({"old_kl": 0., "kl": .4}, False)
    stop = ({"old_kl": .2, "kl": 0.}, True)
    update = Mock(side_effect=[ok, stop, ok, ok])
    monkeypatch.setattr(train, "update", update)
    out = tmp_path / "run"
    train.train(cfg, out)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["optimizer_steps"] == 3
    assert summary["kl_stopped_rollouts"] == summary["skipped_zero_std_rollouts"] == 1
    assert snapshots.call_count == 2 and update.call_count == 4
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [(row["step"], row["rollout"]) for row in rows] == [(1, 2), (2, 3), (3, 3)]


def test_formal_config_and_smoke_defaults():
    formal = Config(**json.loads((ROOT / "configs/grpo_countdown_4060.json").read_text()))
    assert formal.max_new_tokens == 256 and formal.group_size == 8 and formal.prompts_per_rollout == 4
    assert formal.lora_r == 16 and formal.lora_target_modules == "all-linear"
    assert formal.rollout_batch_size < formal.group_size * formal.prompts_per_rollout
    smoke = Config(**json.loads((ROOT / "configs/smoke.json").read_text()))
    assert smoke.detach_critic_backbone and smoke.lora_r == 8
