import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mini_rlvr.config import Config, setup_hub


def main():
    parser = argparse.ArgumentParser(description="Train a single-GPU Countdown policy")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/smoke.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=("grpo", "ppo", "dual_clip"))
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    for key in ("method", "steps"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    setup_hub()
    from mini_rlvr.train import train
    train(Config(**settings), args.out)


if __name__ == "__main__":
    main()
