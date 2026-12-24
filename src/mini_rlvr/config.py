from dataclasses import dataclass, field
import json
import math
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

    reward_mode: str = "shaped"
    balanced: bool = False
    critic_lr: float | None = None
    critic_hidden: int = 0
    dual_clip_c: float = 3.0
    max_rollouts: int | None = None
    max_stalled_rollouts: int = 20
    checkpoint_every: int = 0
    validate_every: int = 0
    task: str = "countdown"
    data_dir: str | None = None

    def __post_init__(self):
        if self.task not in {"countdown", "gsm8k"}:
            raise ValueError("Unknown task")
        if self.reward_mode not in {"shaped", "format", "exact"}:
            raise ValueError("Unknown reward_mode")
        if self.task == "gsm8k" and (not self.data_dir or self.balanced or
                                     self.number_count is not None or self.reward_mode != "exact"):
            raise ValueError("GSM8K requires data_dir, exact rewards and no Countdown curriculum")
        if type(self.balanced) is not bool or (self.balanced and self.prompts_per_rollout % 2):
            raise ValueError("Balanced sampling requires even prompts_per_rollout")
        if self.critic_lr is not None and (not math.isfinite(self.critic_lr) or self.critic_lr <= 0):
            raise ValueError("Invalid critic_lr")
        if not math.isfinite(self.dual_clip_c) or self.dual_clip_c <= 1.2:
            raise ValueError("dual_clip_c must exceed 1.2")
        if any(type(x) is not int or x < 0 for x in
               (self.checkpoint_every, self.validate_every, self.critic_hidden)):
            raise ValueError("Expected nonnegative checkpoint, validation and critic sizes")
        if self.max_rollouts is not None and (type(self.max_rollouts) is not int or self.max_rollouts < 1):
            raise ValueError("Invalid max_rollouts")
        if not all(math.isfinite(x) for x in (self.learning_rate, self.kl_beta, self.target_kl)):
            raise ValueError("Nonfinite optimizer or KL setting")
        if self.method not in {"grpo", "ppo", "dual_clip"}:
            raise ValueError("Unknown method")
        sizes = (self.steps, self.epochs_per_rollout, self.prompts_per_rollout,
                 self.max_new_tokens, self.micro_batch_size, self.rollout_batch_size, self.lora_r)
        if any(type(x) is not int or x < 1 for x in (*sizes, self.max_stalled_rollouts, self.group_size)) or self.group_size < 2:
            raise ValueError("Expected positive batch and step sizes and group_size >= 2")
        if self.learning_rate <= 0 or self.kl_beta < 0 or self.target_kl <= 0:
            raise ValueError("Invalid optimizer or KL configuration")
        if not isinstance(self.detach_critic_backbone, bool):
            raise ValueError("detach_critic_backbone must be a boolean")
        if self.number_count not in (None, 3, 4):
            raise ValueError("number_count must be 3, 4 or null")


def read_test_set(split="dev"):
    filename = {"dev": "countdown_test.json", "final": "countdown_final.json"}[split]
    rows = json.loads((ROOT / "configs" / filename).read_text())
    return [Problem(tuple(row["numbers"]), row["target"]) for row in rows]
