"""Evaluate the released policy against v9. Always plays new games, ignoring all caches."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from policy import load_teacher, torch
from belief import Belief
from evaluate import Evaluator
from network import Mirror
from stats import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--pairs", type=int, choices=[2, 4, 8, 16, 32, 64, 128, 256, 512], default=8,
                        help="Seed pairs per set, 512 reproduces the full set")
    parser.add_argument("--split", choices=["test", "confirm", "both"], default="both")
    parser.add_argument("--mode", choices=["raw", "short", "long"], default="raw")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/linnea-2600.pt")
    args = parser.parse_args()
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    net, belief = Mirror(), Belief()
    net.load_state_dict(weights["actor"])
    belief.load_state_dict(weights["belief"])
    arena = Evaluator(net.eval().to(args.device), belief.eval().to(args.device),
                      load_teacher(9, args.device), args.device)
    tags = ("test", "confirm") if args.split == "both" else (args.split,)
    all_rows = []
    print(f"step={weights['step']} mode={args.mode} device={args.device}", flush=True)
    for tag in tags:
        result, rows = arena.run(tag, args.pairs, args.mode, min(64, args.pairs), lambda: None)
        print(f"{tag}: {result['wins']} W / {result['draws']} D / {result['losses']} L "
              f"in {result['seconds']:.1f}s", flush=True)
        all_rows.extend(rows)
    total = summarize(all_rows)
    print(f"{total['pairs']} pairs: {total['score']:.2%} "
          f"(95% CI {total['lo']:.2%} to {total['hi']:.2%})")


if __name__ == "__main__":
    main()
