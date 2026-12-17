import pytest
import torch

from mini_rlvr.algos.losses import group_advantages, k3, policy_terms, policy_terms_with_clips, ppo_targets
from mini_rlvr.models.tokens import response_mask, token_logprobs


def objective(ratios, advantages, method):
    new = torch.tensor(ratios, dtype=torch.float64).log()
    loss, _ = policy_terms(new, torch.zeros_like(new), torch.tensor(advantages), method)
    return -loss


def test_dual_clip_equals_ppo_except_negative_tail():
    ratios = [0.4, 0.9, 1.5, 5.0, 0.4, 2.0, 3.0, 5.0]
    advantages = [2.0]*4 + [-2.0]*4
    ppo = objective(ratios, advantages, "ppo")
    dual = objective(ratios, advantages, "dual_clip")
    torch.testing.assert_close(ppo, torch.tensor([.8, 1.8, 2.4, 2.4, -1.6, -4., -6., -10.]).double())
    torch.testing.assert_close(ppo[:-1], dual[:-1])
    assert dual[-1].item() == pytest.approx(-6.)
    torch.testing.assert_close(objective(ratios, advantages, "grpo"), ppo)


def test_group_normalization_and_k3_direction():
    adv, zero = group_advantages(torch.tensor([0., 2., 1., 1.]), 2)
    torch.testing.assert_close(adv, torch.tensor([-1., 1., 0., 0.]))
    assert zero == 0.5
    p, q = torch.tensor([.25, .75]), torch.tensor([.6, .4])
    torch.testing.assert_close((p*k3(p.log(), q.log())).sum(), (p*(p.log()-q.log())).sum())
    assert k3(p.log(), p.log()).sum() == 0


def test_eight_repeated_format_rewards_are_exactly_tied():
    rewards = torch.full((16,), .1)
    adv, zero = group_advantages(rewards, 8)
    assert zero == 1 and adv.count_nonzero() == 0
    rewards[-1] = 1.1
    adv, zero = group_advantages(rewards, 8)
    assert zero == .5 and adv[:8].count_nonzero() == 0 and adv[-1] > 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_extreme_log_ratios_and_dual_clip(dtype):
    new = torch.tensor([1000., -1000., 1000., 1000.], dtype=dtype, requires_grad=True)
    old = torch.zeros_like(new)
    adv = torch.tensor([0., -1., 1., -1.])
    loss, clipped, dual = policy_terms_with_clips(new, old, adv, "dual_clip")
    assert clipped.all() and dual.tolist() == [False, False, False, True]
    torch.testing.assert_close(loss, torch.tensor([0., .8, -1.2, 3.]))
    kl = k3(new, old)
    torch.testing.assert_close(kl, k3(new.float().clamp(-20, 20), old.float()))
    (loss + kl).sum().backward()
    assert torch.isfinite(kl).all() and torch.isfinite(new.grad).all()
    with pytest.raises(ValueError):
        policy_terms(new, old, adv, "dual_clip", epsilon=.25, c=1.25)


def test_ppo_normalizes_only_active_tokens_in_entire_rollout():
    mask = torch.tensor([[True, True], [True, False]])
    values = torch.tensor([[0., .5], [1., 1e8]], requires_grad=True)
    adv, returns = ppo_targets(torch.tensor([1., 0.]), values, mask)
    raw = torch.tensor([1., .5, -1.])
    torch.testing.assert_close(adv[mask], (raw - raw.mean()) / raw.std(unbiased=False))
    assert adv[~mask].item() == 0 and not adv.requires_grad
    assert returns.tolist() == [[1., 1.], [0., 0.]]
    tied, _ = ppo_targets(torch.ones(2), torch.zeros_like(values), mask)
    assert torch.equal(tied, torch.zeros_like(tied))


def test_ppo_tied_fractional_advantages_and_empty_mask():
    values = torch.zeros(4, 9)
    values[:, -1] = 1e6
    for mask in (values == 0, torch.zeros_like(values, dtype=torch.bool)):
        adv, returns = ppo_targets(torch.full((4,), .3), values, mask)
        assert torch.equal(adv, torch.zeros_like(adv))
        assert (returns == .3).all()


def test_shift_and_prompt_mask_have_zero_logit_gradient():
    ids = torch.tensor([[0, 1, 2, 3, 4, 4], [1, 1, 2, 4, 4, 4]])
    logits = torch.randn(2, 6, 7, requires_grad=True)
    # Prompt occupies columns 0..2. EOS is also used as padding.
    mask = response_mask(ids[:, 3:], [4])
    assert mask.tolist() == [[True, True, False], [True, False, False]]
    lp = token_logprobs(logits[:, 2:-1], ids[:, 3:])
    expected = logits[0, 2].log_softmax(-1)[3]
    torch.testing.assert_close(lp[0, 0], expected)
    active = lp[mask]
    loss, _ = policy_terms(active, active.detach(), torch.ones_like(active), "grpo")
    loss.mean().backward()
    assert (logits.grad.abs().sum(-1) > 0).tolist() == [
        [False, False, True, True, False, False],
        [False, False, True, False, False, False],
    ]
