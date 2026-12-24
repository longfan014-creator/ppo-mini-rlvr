"""Atomic latest checkpoint at a completed rollout. Resume into a fresh run."""
from dataclasses import asdict
import json

import torch


LOGS = ("metrics.jsonl", "rollouts.jsonl", "validation.jsonl")


def save(output, cfg, splits, model, critic, optimizer, rng, progress):
    payload = {
        "version": 1, "config": asdict(cfg), "splits": splits,
        "policy": {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad},
        "critic": critic.state_dict() if critic is not None else None,
        "optimizer": optimizer.state_dict(), "rng": rng.getstate(),
        "progress": progress, "offsets": {name: (output / name).stat().st_size for name in LOGS},
    }
    temp = output / "checkpoint.tmp"
    torch.save(payload, temp)
    temp.replace(output / "checkpoint.pt")


def restore(path, output, cfg, splits, model, critic, optimizer, rng):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != 1 or state["splits"] != splits or "empty_ppo" not in state["progress"]:
        raise ValueError("Unsupported checkpoint or dataset change")
    settings = asdict(cfg)
    for key, value in settings.items():
        if key not in {"steps", "max_rollouts", "checkpoint_every", "validate_every",
                       "max_stalled_rollouts"} and value != state["config"][key]:
            raise ValueError(f"Resume configuration mismatch: {key}")
    progress = state["progress"]
    if cfg.steps < progress["step"]:
        raise ValueError("Requested steps precede checkpoint")
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != state["policy"].keys():
        raise ValueError("Trainable parameter mismatch")
    with torch.no_grad():
        for k, p in trainable.items():
            p.copy_(state["policy"][k])
    if critic is not None:
        critic.load_state_dict(state["critic"])
    optimizer.load_state_dict(state["optimizer"])
    rng.setstate(state["rng"])
    for name in LOGS:
        # Only copy complete rows committed before the checkpoint. Never truncate the source.
        size = state["offsets"][name]
        with (path.parent / name).open("rb") as f:
            data = f.read(size)
        if len(data) != size or (size and not data.endswith(b"\n")):
            raise ValueError(f"Incomplete checkpoint log: {name}")
        for line in data.splitlines():
            json.loads(line)
        (output / name).write_bytes(data)
    return progress
