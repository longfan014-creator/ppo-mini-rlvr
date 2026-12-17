from dataclasses import dataclass, field
import json
import os
from pathlib import Path

from .tasks.countdown import Problem

ROOT = Path(__file__).resolve().parents[2]


def setup_hub():
    # Called before importing transformers / huggingface_hub.
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))


@dataclass(frozen=True)
class Config:
    model_id: str
    revision: str
    method: str
    steps: int
    epochs_per_rollout: int
    prompts_per_rollout: int
    group_size: int
    micro_batch_size: int
    max_new_tokens: int
    learning_rate: float
    kl_beta: float
    target_kl: float
    seed: int
    rollout_batch_size: int = 4
    detach_critic_backbone: bool = True
    lora_r: int = 8
    lora_target_modules: str | list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    number_count: int | None = None

    def __post_init__(self):
        if self.method not in {"grpo", "ppo", "dual_clip"}:
            raise ValueError("Unknown method")
        sizes = (self.steps, self.epochs_per_rollout, self.prompts_per_rollout,
                 self.max_new_tokens, self.micro_batch_size, self.rollout_batch_size, self.lora_r)
        if min(sizes) < 1 or self.group_size < 2:
            raise ValueError("Expected positive batch and step sizes and group_size >= 2")
        if self.learning_rate <= 0 or self.kl_beta < 0 or self.target_kl <= 0:
            raise ValueError("Invalid optimizer or KL configuration")
        if not isinstance(self.detach_critic_backbone, bool):
            raise ValueError("detach_critic_backbone must be a boolean")
        if self.number_count not in (None, 3, 4):
            raise ValueError("number_count must be 3, 4 or null")


def read_test_set():
    rows = json.loads((ROOT / "configs/countdown_test.json").read_text())
    return [Problem(tuple(row["numbers"]), row["target"]) for row in rows]
