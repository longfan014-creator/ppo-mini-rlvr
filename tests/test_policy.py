import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from mini_rlvr.algos.losses import ppo_targets
from mini_rlvr.config import Config
from mini_rlvr.models.policy import Rollout, action_stats
from mini_rlvr.train import build_critic, clip_gradients, microbatches, snapshots, update


def test_critic_normalization_and_independent_clipping():
    model = torch.nn.Linear(1, 1, bias=False)
    critic = build_critic(16, "cpu")
    assert isinstance(critic[0], torch.nn.LayerNorm)
    assert critic(torch.randn(3, 16)).count_nonzero() == 0
    model.weight.grad = torch.full_like(model.weight, .25)
    critic[-1].bias.grad = torch.tensor([1000.])
    stats = clip_gradients(model, critic)
    assert stats == {"grad_norm": .25, "critic_grad_norm": 1000.}
    assert model.weight.grad.item() == .25
    assert critic[-1].bias.grad.item() == pytest.approx(1.)


def tiny_policy():
    torch.manual_seed(11)
    config = Qwen2Config(vocab_size=41, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    return get_peft_model(Qwen2ForCausalLM(config), LoraConfig(
        r=2, lora_alpha=4, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]
    )).eval()


def batch():
    ids = torch.tensor([[0, 1, 2, 3, 4], [1, 3, 4, 5, 0], [1, 6, 7, 8, 9]])
    attention = ids.ne(0).long()
    return Rollout(ids, attention, attention[:, 3:].bool(), [])


def test_action_stats_matches_unpadded_full_forward():
    model, rollout = tiny_policy(), batch()
    lp, _ = action_stats(model, rollout, slice(None))
    for i in range(3):
        ids = rollout.ids[i, rollout.attention[i].bool()]
        logits = model(ids[None]).logits[0, :-1].log_softmax(-1)
        predicted = logits.gather(-1, ids[1:, None]).squeeze(-1)
        active = rollout.mask[i]
        torch.testing.assert_close(lp[i, active], predicted[-int(active.sum()):])


@pytest.mark.parametrize("method", ["grpo", "ppo", "dual_clip"])
def test_accumulation_and_kl_stop(method):
    cfg = Config("tiny", "", method, 2, 2, 1, 3, 2, 4, .01, .01, .1, 11)
    model, rollout = tiny_policy(), batch()
    critic = None if method == "grpo" else torch.nn.Linear(16, 1)
    batches = microbatches(3, 2)
    old, ref, v = snapshots(model, rollout, batches, critic)
    torch.testing.assert_close(old, ref)
    r = torch.tensor([1., 0., .1])
    adv, returns = (r[:, None].expand_as(old), None) if critic is None else ppo_targets(r, v, rollout.mask)
    params = [p for p in model.parameters() if p.requires_grad]
    if critic is not None:
        params.extend(critic.parameters())
    optimizer = torch.optim.SGD(params, lr=.01)
    initial = [p.detach().clone() for p in params]
    stats, stopped = update(cfg, model, critic, optimizer, rollout, batches, old, ref, adv, returns)
    assert not stopped and stats["grad_norm"] > 0
    assert all(p.grad is None for p in params)
    assert stats["dual_clipfrac"] == 0
    assert stats["loss"] == pytest.approx(stats["policy_loss"] + .5 * stats["value_loss"]
                                         + cfg.kl_beta * stats["kl"], abs=1e-6)
    accumulated = [p.detach().clone() for p in params]
    assert any(not torch.equal(a, b) for a, b in zip(initial, accumulated))
    # Compare a 2+1 accumulation to one full update with uneven response lengths.
    with torch.no_grad():
        for p, start in zip(params, initial):
            p.copy_(start)
    update(cfg, model, critic, optimizer, rollout, [slice(None)], old, ref, adv, returns)
    for p, expected in zip(params, accumulated):
        torch.testing.assert_close(p, expected, atol=2e-7, rtol=1e-5)
    stats, stopped = update(cfg, model, critic, optimizer, rollout, batches, old, ref-3, adv, returns)
    assert not stopped and stats["kl"] > cfg.target_kl > stats["old_kl"]
    before_stop = [p.detach().clone() for p in params]
    stats, stopped = update(cfg, model, critic, optimizer, rollout, batches, old-3, ref, adv, returns)
    assert stats["old_kl"] > cfg.target_kl
    assert stopped and all(torch.equal(a, b) for a, b in zip(params, before_stop))
    assert all(p.grad is None for p in params)
    _, after_ref, _ = snapshots(model.eval(), rollout, batches, critic)
    torch.testing.assert_close(ref, after_ref)


@pytest.mark.parametrize("detach", [True, False])
def test_critic_uses_only_last_state_and_optional_gradient_path(detach):
    model, rollout = tiny_policy(), batch()
    critic = torch.nn.Linear(16, 1)
    outputs = []
    hook = model.get_base_model().model.register_forward_hook(lambda _, args, out: outputs.append(out))
    try:
        _, values = action_stats(model, rollout, slice(None), critic, detach_critic_backbone=detach)
    finally:
        hook.remove()
    assert len(outputs) == 1 and outputs[0].hidden_states is None
    torch.testing.assert_close(values, critic(outputs[0].last_hidden_state[:, -2:]).squeeze(-1))
    values.sum().backward()
    assert critic.weight.grad is not None
    assert any(p.grad is not None for p in model.parameters()) == (not detach)


def test_full_forward_fallback_and_ratio_diagnostics():
    model, rollout = tiny_policy(), batch()
    critic = build_critic(16, "cpu", 8)
    fast, expected = action_stats(model, rollout, slice(None), critic)
    model.config.model_type = "custom"
    lp, values = action_stats(model, rollout, slice(None), critic)
    torch.testing.assert_close(lp, fast)
    torch.testing.assert_close(values, expected)
    cfg = Config("tiny", "", "dual_clip", 2, 2, 1, 3, 2, 4, .01, .01, 10., 11, dual_clip_c=1.3)
    old = lp.detach() - torch.tensor([[2., 1.], [1., 0.], [1., 1.]])
    adv = -torch.ones_like(lp)
    adv[0, 0] = 1.
    opt = torch.optim.SGD(model.parameters(), lr=.001)
    stats, stopped = update(cfg, model, None, opt, rollout, [slice(None)], old, lp.detach(), adv, None)
    assert not stopped
    assert stats["max_ratio"] == pytest.approx(torch.exp(torch.tensor(2.)).item())
    assert stats["max_negative_adv_ratio"] == pytest.approx(torch.exp(torch.tensor(1.)).item())
    assert stats["dual_clipfrac"] == pytest.approx(.8)
