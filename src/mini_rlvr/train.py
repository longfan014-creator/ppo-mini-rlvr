import json
import math
import random
import time
from dataclasses import asdict

import torch
from torch.utils.tensorboard import SummaryWriter

from .algos.losses import group_advantages, k3, policy_terms_with_clips, ppo_targets
from .config import read_test_set
from .models.policy import action_stats, generate, load_policy
from .tasks.countdown import sample_problem, verify


def microbatches(size, width):
    return [slice(i, min(i + width, size)) for i in range(0, size, width)]


def build_critic(hidden_size, device):
    head = torch.nn.Linear(hidden_size, 1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    return torch.nn.Sequential(torch.nn.LayerNorm(hidden_size), head).to(device)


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
    count = rollout.mask.sum()
    for rows in batches:
        logp, value = action_stats(model, rollout, rows, critic, cfg.detach_critic_backbone)
        active = rollout.mask[rows]
        new = logp[active]
        previous = old[rows][active]
        policy, clipped, dual_clipped = policy_terms_with_clips(new, previous, adv[rows][active], cfg.method)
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


def train(cfg, output):
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    held_out = {p.key for p in read_test_set()}
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_policy(cfg)
    critic = None
    if cfg.method != "grpo":
        critic = build_critic(model.config.hidden_size, model.device)
    params = [p for p in model.parameters() if p.requires_grad]
    if critic is not None:
        params.extend(critic.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0.)
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    step = rollouts = kl_stops = skipped = 0
    started = time.perf_counter()
    with (SummaryWriter(str(output / "tb")) as writer,
          (output / "metrics.jsonl").open("w") as log,
          (output / "rollouts.jsonl").open("w") as rollout_log):
        while step < cfg.steps:
            problems = []
            while len(problems) < cfg.prompts_per_rollout * cfg.group_size:
                p = sample_problem(rng, cfg.number_count)
                if p.key not in held_out:
                    problems.extend([p] * cfg.group_size)
            # Pair the sampling streams across methods, even when EOS lengths differ.
            torch.manual_seed(cfg.seed + rollouts + 1)
            rollout = generate(model, tokenizer, problems, cfg.max_new_tokens, sample=True,
                               rollout_batch_size=cfg.rollout_batch_size)
            rollouts += 1
            scores = [verify(p, text) for p, text in zip(problems, rollout.text, strict=True)]
            rewards = torch.tensor([s.reward for s in scores], device=model.device)
            relative, zero_std = group_advantages(rewards, cfg.group_size)
            # Counterfactual on identical samples, including skipped batches.
            old_scores = [(s.formatted, s.exact) for s in scores]
            old_ties = sum(len(set(old_scores[i:i+cfg.group_size])) == 1
                           for i in range(0, len(scores), cfg.group_size))
            metrics = {"reward/mean": rewards.mean().item(),
                       "exact_acc": sum(s.exact for s in scores) / len(scores),
                       "format_rate": sum(s.formatted for s in scores) / len(scores),
                       "used_exact_numbers_rate": sum(s.used_exact_numbers for s in scores) / len(scores),
                       "old_reward_zero_std_group_ratio": old_ties / cfg.prompts_per_rollout,
                       "resp_len": rollout.mask.sum(1).float().mean().item(),
                       "zero_std_group_ratio": zero_std.item()}
            skip = cfg.method == "grpo" and metrics["zero_std_group_ratio"] == 1.0
            record = {"rollout": rollouts, "step_before": step, "skipped": skip,
                      "problems": [asdict(p) for p in problems[::cfg.group_size]], **metrics}
            print(json.dumps(record, allow_nan=False), file=rollout_log, flush=True)
            writer.add_scalar("rollout/skipped", int(skip), rollouts)
            for key, val in metrics.items():
                writer.add_scalar(f"rollout/{key}", val, rollouts)
            if skip:
                skipped += 1
                print(f"Rollout {rollouts} skipped at step {step}: {metrics}", flush=True)
                continue
            batches = microbatches(len(problems), cfg.micro_batch_size)
            old, ref, values = snapshots(model, rollout, batches, critic)
            adv, returns = relative[:, None].expand_as(old), None
            if critic is not None:
                adv, returns = ppo_targets(rewards, values, rollout.mask)
            for _ in range(min(cfg.epochs_per_rollout, cfg.steps-step)):
                stats, stop = update(cfg, model, critic, optimizer, rollout, batches, old, ref, adv, returns)
                if stop:
                    kl_stops += 1
                    print(f"Rollout {rollouts} stopped at step {step}: {stats}", flush=True)
                    writer.add_scalar("early_stop/old_kl", stats["old_kl"], rollouts)
                    break
                step += 1
                metrics.update(stats)
                metrics["cuda/peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                metrics["cuda/peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
                for key, val in metrics.items():
                    writer.add_scalar(key, val, step)
                line = json.dumps({"step": step, "rollout": rollouts,
                                   "elapsed_s": time.perf_counter() - started, **metrics}, allow_nan=False)
                print(line, flush=True)
                print(line, file=log, flush=True)
    model.save_pretrained(output / "adapter", save_embedding_layers=False)
    if critic is not None:
        torch.save(critic.state_dict(), output / "critic.pt")
    summary = {"optimizer_steps": step, "rollouts": rollouts, "kl_stopped": bool(kl_stops),
               "elapsed_s": time.perf_counter() - started,
               "kl_stopped_rollouts": kl_stops, "skipped_zero_std_rollouts": skipped,
               "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
               "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
               "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)
