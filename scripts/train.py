import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mini_rlvr.config import Config, setup_hub


def main():
    parser = argparse.ArgumentParser(description="Train a single-GPU RLVR policy")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=("grpo", "ppo", "dual_clip"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resume", type=Path, help="checkpoint.pt in an earlier run, requires fresh --out")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reward-mode", choices=("exact", "format", "shaped"))
    parser.add_argument("--balanced", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--critic-lr", type=float)
    parser.add_argument("--critic-hidden", type=int)
    parser.add_argument("--dual-clip-c", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--target-kl", type=float)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--validate-every", type=int)
    parser.add_argument("--max-rollouts", type=int)
    parser.add_argument("--max-stalled-rollouts", type=int)
    args = parser.parse_args()
    config = args.config or (args.resume.parent / "config.json" if args.resume else ROOT / "configs/smoke.json")
    settings = json.loads(config.read_text(encoding="utf-8"))
    for key in vars(args).keys() - {"config", "out", "resume"}:
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    setup_hub()
    from mini_rlvr.train import train
    train(Config(**settings), args.out, args.resume)


if __name__ == "__main__":
    main()
