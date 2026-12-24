import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mini_rlvr.config import setup_hub


def main():
    parser = argparse.ArgumentParser(description="Compare Base and LoRA on a held-out split")
    parser.add_argument("--run", required=True, type=Path, help="Training run containing config.json and adapter/")
    parser.add_argument("--out", type=Path, help="JSON path (default: RUN/eval_compare.json)")
    parser.add_argument("--batch-size", type=int, help="Override the evaluation generation batch size")
    parser.add_argument("--split", choices=("dev", "final"), default="dev")
    args = parser.parse_args()
    setup_hub()
    from mini_rlvr.eval.compare import compare
    filename = "eval_compare.json" if args.split == "dev" else "eval_final.json"
    compare(args.run, args.out or args.run / filename, batch_size=args.batch_size, split=args.split)


if __name__ == "__main__":
    main()
