import torch


def group_advantages(rewards, group_size):
    """Consecutive samples share a prompt. Population std also handles ties."""
    groups = rewards.reshape(-1, group_size)
    # A separate float32 mean can round away from a repeated reward such as 0.1.
    tied = (groups == groups[:, :1]).all(dim=1, keepdim=True)
    std, mean = torch.std_mean(groups, dim=1, keepdim=True, unbiased=False)
    normalized = (groups - mean) / std.clamp_min(1e-8)
    return normalized.masked_fill(tied, 0).flatten(), tied.float().mean()


def k3(current_logp, baseline_logp):
    delta = (baseline_logp - current_logp).clamp(-20.0, 20.0)
    if delta.dtype == torch.float16:
        delta = delta.float()
    return torch.expm1(delta) - delta


def policy_terms(new_logp, old_logp, advantages, method, epsilon=0.2, c=3.0):
    """Unreduced negative surrogate and ordinary ratio clip indicator per action."""
    loss, clipped, _ = policy_terms_with_clips(new_logp, old_logp, advantages, method, epsilon, c)
    return loss, clipped


def policy_terms_with_clips(new_logp, old_logp, advantages, method, epsilon=0.2, c=3.0):
    """Also report positions where the second clip actually changes the surrogate."""
    if method not in {"grpo", "ppo", "dual_clip"} or not 0 < epsilon < 1 or c <= 1 + epsilon:
        raise ValueError("Invalid policy objective or clipping bounds")
    log_ratio = (new_logp - old_logp.detach()).clamp(-20.0, 20.0)
    if log_ratio.dtype == torch.float16:
        log_ratio = log_ratio.float()
    ratio = log_ratio.exp()
    adv = advantages.detach()
    bounded = ratio.clamp(1 - epsilon, 1 + epsilon)
    surrogate = torch.minimum(ratio * adv, bounded * adv)
    dual_clipped = torch.zeros_like(ratio, dtype=torch.bool)
    if method == "dual_clip":
        dual_clipped = (adv < 0) & (surrogate < c * adv)
        surrogate = torch.where(dual_clipped, c * adv, surrogate)
    return -surrogate, ratio != bounded, dual_clipped


def ppo_targets(rewards, old_values, mask=None):
    """Undiscounted terminal-return estimate (GAE with gamma=lambda=1)."""
    returns = rewards[:, None].expand_as(old_values)
    adv = returns - old_values.detach()
    if mask is not None:
        # Normalize once over the rollout, before splitting into microbatches.
        active = adv[mask].float()
        adv = torch.zeros_like(adv)
        if active.numel() == 0:
            return adv, returns
        tied = (active == active[0]).all()
        std, mean = torch.std_mean(active, unbiased=False)
        normalized = (active - mean) / std.clamp_min(1e-8)
        adv[mask] = normalized.masked_fill(tied, 0).to(adv.dtype)
    return adv, returns
