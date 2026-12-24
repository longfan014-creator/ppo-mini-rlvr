import json
import math
import random
import time
from dataclasses import asdict

import torch
from torch.utils.tensorboard import SummaryWriter

from .algos.losses import group_advantages, k3, policy_terms_with_clips, ppo_targets
from . import checkpoint
from .eval.diagnostics import diagnostics
from .tasks.data import draw_batch, fingerprint, load_splits, training_reward
from .models.policy import action_stats, generate, load_policy
from .tasks.countdown import sample_problem


def microbatches(size, width):
    return [slice(i, min(i + width, size)) for i in range(0, size, width)]


def build_critic(hidden_size, device, hidden=0):
    layers = [torch.nn.LayerNorm(hidden_size)]
    if hidden:
        layers.extend([torch.nn.Linear(hidden_size, hidden), torch.nn.SiLU()])
    head = torch.nn.Linear(hidden or hidden_size, 1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    return torch.nn.Sequential(*layers, head).to(device)


def clip_gradients(model, critic):
    policy_params = [p for p in model.parameters() if p.requires_grad]
    policy_norm = torch.nn.utils.clip_grad_norm_(policy_params, 1.0, error_if_nonfinite=True)
    stats = {"grad_norm": policy_norm.item()}
    if critic is not None:
        critic_norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
        stats["critic_grad_norm"] = critic_norm.item()
    return stats


@torch.no_grad()
def snapshots(model, rollout, batches, critic):
    old, ref, values = [], [], []
    for rows in batches:
        logp, value = action_stats(model, rollout, rows, critic)
        old.append(logp)
        if value is not None:
            values.append(value)
    with model.disable_adapter():
        for rows in batches:
            ref.append(action_stats(model, rollout, rows)[0])
    return torch.cat(old), torch.cat(ref), torch.cat(values) if values else None


def update(cfg, model, critic, optimizer, rollout, batches, old, ref, adv, returns):
    model.train()
    model.config.use_cache = False
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    optimizer.zero_grad(set_to_none=True)
    names = ("loss", "kl", "clipfrac", "old_kl", "policy_loss", "value_loss", "dual_clipfrac")
    totals = torch.zeros(len(names), device=model.device)
    maxima = torch.zeros(2, device=model.device)
    count = rollout.mask.sum()
    if count.item() == 0:
        raise ValueError("Empty response mask")
    for rows in batches:
        logp, value = action_stats(model, rollout, rows, critic, cfg.detach_critic_backbone)
        active = rollout.mask[rows]
        new = logp[active]
        previous = old[rows][active]
        advantages = adv[rows][active]
        policy, clipped, dual_clipped = policy_terms_with_clips(
            new, previous, advantages, cfg.method, c=cfg.dual_clip_c)
        if new.numel():
            with torch.no_grad():
                ratios = (new - previous).float().clamp(-20, 20).exp()
                peaks = torch.stack((ratios.max(), ratios.masked_fill(advantages >= 0, 0).max()))
                maxima = torch.maximum(maxima, peaks)
        divergence = k3(new, ref[rows][active])
        value_loss = new.new_zeros(())
        if value is not None:
            value_loss = (value[active] - returns[rows][active]).square().sum()
        loss_sum = policy.sum() + cfg.kl_beta * divergence.sum() + 0.5 * value_loss
        (loss_sum / count).backward()
        with torch.no_grad():
            totals += torch.stack((loss_sum, divergence.sum(), clipped.sum(), k3(previous, new).sum(),
                                   policy.sum(), value_loss, dual_clipped.sum()))
    stats = dict(zip(names, (totals / count).tolist(), strict=True))
    stats["max_ratio"], stats["max_negative_adv_ratio"] = maxima.tolist()
    if not all(map(math.isfinite, stats.values())):
        raise FloatingPointError(f"Nonfinite objective: {stats}")
    if stats["old_kl"] > cfg.target_kl:
        optimizer.zero_grad(set_to_none=True)
        return stats, True
    stats.update(clip_gradients(model, critic))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        finite = [torch.isfinite(p).all() for group in optimizer.param_groups for p in group["params"]]
        if not torch.stack(finite).all().item():
            raise FloatingPointError("Optimizer produced nonfinite parameters")
    return stats, False


def value_diagnostics(values, returns, mask):
    # Before the first update on these samples, using the same weights as value_loss.
    y, v = returns[mask].float(), values[mask].float()
    variance = y.var(unbiased=False).item()
    mse = (y - v).square().mean().item()
    stats = {"critic/mse": mse, "critic/zero_mse": y.square().mean().item(),
             "critic/mean_mse": variance}
    if variance > 1e-10:
        stats["critic/r2"] = 1 - mse / variance
        stats["critic/explained_variance"] = 1 - (y-v).var(unbiased=False).item() / variance
    return stats


def validate(cfg, model, tokenizer, dev):
    rollout = generate(model, tokenizer, dev, cfg.max_new_tokens, sample=False,
                       rollout_batch_size=cfg.rollout_batch_size)
    scores = [p.verify(t) for p, t in zip(dev, rollout.text, strict=True)]
    row = {"exact_acc": sum(s.exact for s in scores) / len(dev), "total": len(dev)}
    if cfg.task == "countdown":
        row.update(diagnostics(dev, rollout.text, scores))
    return row


def train(cfg, output, resume=None):
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    splits = load_splits(cfg)
    hashes = {name: fingerprint(rows) for name, rows in splits.items()}
    held_out = {p.key for name in ("dev", "final") for p in splits[name]}
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (output / "splits.json").write_text(json.dumps(hashes, indent=2))
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_policy(cfg)
    critic = None
    groups = [{"params": [p for p in model.parameters() if p.requires_grad]}]
    if cfg.method != "grpo":
        critic = build_critic(model.config.hidden_size, model.device, cfg.critic_hidden)
        groups.append({"params": critic.parameters(), "lr": cfg.critic_lr or cfg.learning_rate})
    optimizer = torch.optim.AdamW(groups, lr=cfg.learning_rate, weight_decay=0.)
    progress = dict(step=0, rollouts=0, kl_stops=0, skipped=0, empty_ppo=0, stalled=0,
                    response_tokens=0, elapsed_s=0., peak_allocated_mib=0., peak_reserved_mib=0.)
    if resume is not None:
        progress = checkpoint.restore(resume, output, cfg, hashes, model, critic, optimizer, rng)
    started = time.perf_counter() - progress["elapsed_s"]
    reason = "steps"
    with (SummaryWriter(str(output / "tb")) as writer,
          (output / "metrics.jsonl").open("a", encoding="utf-8") as log,
          (output / "rollouts.jsonl").open("a", encoding="utf-8") as rollout_log,
          (output / "validation.jsonl").open("a", encoding="utf-8") as validation_log):
        while progress["step"] < cfg.steps:
            if cfg.max_rollouts and progress["rollouts"] >= cfg.max_rollouts:
                reason = "max_rollouts"
                break
            if progress["stalled"] >= cfg.max_stalled_rollouts:
                reason = "max_stalled_rollouts"
                break
            problems = draw_batch(cfg, rng, splits, held_out, sample_problem)
            # Each rollout resets the sampling seed, including after validation or resume.
            index = progress["rollouts"] + 1
            torch.manual_seed(cfg.seed + index)
            rollout = generate(model, tokenizer, problems, cfg.max_new_tokens, sample=True,
                               rollout_batch_size=cfg.rollout_batch_size)
            progress["rollouts"] = index
            before = progress["step"]
            scores = [p.verify(t) for p, t in zip(problems, rollout.text, strict=True)]
            raw_rewards = [training_reward(s, cfg.reward_mode) for s in scores]
            rewards = torch.tensor(raw_rewards, device=model.device)
            relative, zero_std = group_advantages(rewards, cfg.group_size)
            lengths = rollout.mask.sum(1).tolist()
            progress["response_tokens"] += sum(lengths)
            metrics = {"reward/mean": rewards.mean().item(),
                       "exact_acc": sum(s.exact for s in scores) / len(scores),
                       "format_rate": sum(s.formatted for s in scores) / len(scores),
                       "resp_len": sum(lengths) / len(lengths),
                       "zero_std_group_ratio": zero_std.item()}
            if cfg.task == "countdown":
                metrics["used_exact_numbers_rate"] = sum(s.used_exact_numbers for s in scores) / len(scores)
                for mode in ("shaped", "format", "exact"):
                    counterfactual = [training_reward(s, mode) for s in scores]
                    ties = sum(len(set(counterfactual[i:i+cfg.group_size])) == 1
                               for i in range(0, len(scores), cfg.group_size))
                    metrics[f"ties/{mode}"] = ties / cfg.prompts_per_rollout
                metrics["old_reward_zero_std_group_ratio"] = metrics["ties/format"]
                diag = diagnostics(problems, rollout.text, scores)
                metrics["top3_fraction"] = diag["top3_fraction"]
                metrics["template_count"] = diag["template_count"]
            skip = cfg.method == "grpo" and metrics["zero_std_group_ratio"] == 1.0
            if skip:
                progress["skipped"] += 1
            else:
                batches = microbatches(len(problems), cfg.micro_batch_size)
                old, ref, values = snapshots(model, rollout, batches, critic)
                adv, returns = relative[:, None].expand_as(old), None
                if critic is not None:
                    adv, returns = ppo_targets(rewards, values, rollout.mask)
                    metrics.update(value_diagnostics(values, returns, rollout.mask))
                    # A zero-initialized critic, zero rewards and unchanged base policy
                    # give no gradient at all. Do not spend steps or age Adam on this batch.
                    if (not any(raw_rewards) and not values[rollout.mask].count_nonzero().item()
                            and torch.equal(old[rollout.mask], ref[rollout.mask])):
                        skip = True
                        progress["empty_ppo"] += 1
                for _ in range(0 if skip else min(cfg.epochs_per_rollout, cfg.steps-before)):
                    stats, stop = update(cfg, model, critic, optimizer, rollout, batches, old, ref, adv, returns)
                    if stop:
                        progress["kl_stops"] += 1
                        metrics["early_stop/old_kl"] = stats["old_kl"]
                        break
                    progress["step"] += 1
                    step = progress["step"]
                    row = {**metrics, **stats,
                           "cuda/peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                           "cuda/peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
                    for key, val in row.items():
                        writer.add_scalar(key, val, step)
                    line = json.dumps({"step": step, "rollout": index,
                                       "elapsed_s": time.perf_counter() - started, **row}, allow_nan=False)
                    print(line, flush=True)
                    print(line, file=log, flush=True)
            progress["stalled"] = progress["stalled"] + 1 if progress["step"] == before else 0
            record = {"rollout": index, "step_before": before, "step_after": progress["step"],
                      "skipped": skip, "problems": [asdict(p) for p in problems[::cfg.group_size]],
                      "responses": rollout.text, "rewards": raw_rewards, "lengths": lengths, **metrics}
            print(json.dumps(record, allow_nan=False), file=rollout_log, flush=True)
            writer.add_scalar("rollout/skipped", int(skip), index)
            for key, val in metrics.items():
                writer.add_scalar(f"rollout/{key}", val, index)
            if cfg.validate_every and index % cfg.validate_every == 0:
                dev = validate(cfg, model, tokenizer, splits["dev"])
                writer.add_scalar("dev/exact_acc", dev["exact_acc"], index)
                print(json.dumps({"rollout": index, "step": progress["step"], **dev}),
                      file=validation_log, flush=True)
            progress["elapsed_s"] = time.perf_counter() - started
            for name, fn in (("peak_allocated_mib", torch.cuda.max_memory_allocated),
                             ("peak_reserved_mib", torch.cuda.max_memory_reserved)):
                progress[name] = max(progress[name], fn() / 2**20)
            if cfg.checkpoint_every and index % cfg.checkpoint_every == 0:
                checkpoint.save(output, cfg, hashes, model, critic, optimizer, rng, progress)
    if reason != "steps" or cfg.checkpoint_every:
        checkpoint.save(output, cfg, hashes, model, critic, optimizer, rng, progress)
    model.save_pretrained(output / "adapter", save_embedding_layers=False)
    if critic is not None:
        torch.save(critic.state_dict(), output / "critic.pt")
    summary = {"optimizer_steps": progress["step"], "rollouts": progress["rollouts"],
               "stop_reason": reason, "skipped_no_signal_ppo": progress["empty_ppo"], "kl_stopped": bool(progress["kl_stops"]),
               "elapsed_s": time.perf_counter() - started, "response_tokens": progress["response_tokens"],
               "kl_stopped_rollouts": progress["kl_stops"], "skipped_zero_std_rollouts": progress["skipped"],
               "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
               "peak_allocated_mib": progress["peak_allocated_mib"],
               "peak_reserved_mib": progress["peak_reserved_mib"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    if reason != "steps":
        raise RuntimeError(f"Stopped at {progress['step']}/{cfg.steps} updates: {reason}. Checkpoint saved.")
