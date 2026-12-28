"""Check a published Mirror and Belief checkpoint on CPU with synthetic inputs."""
import argparse
import pickle
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from belief import Belief
from network import Mirror


@torch.inference_mode()
def check(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or type(state.get("step")) is not int or state["step"] < 0:
        raise ValueError("Expected a checkpoint with a nonnegative integer step")

    actor, belief = Mirror().eval(), Belief().eval()
    for key, model in (("actor", actor), ("belief", belief)):
        model.load_state_dict(state[key], strict=True)
        for name, tensor in model.state_dict().items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Nonfinite tensor in {key}.{name}")

    # Synthetic observation with three permitted actions and an ordered deck.
    obs = torch.zeros(1, 2448)
    ids = torch.zeros(1, 96, dtype=torch.int32)
    equip = torch.zeros(1, 24, dtype=torch.int32)
    mask = torch.zeros(1, 122)
    mask[0, :3] = 1
    deck = torch.arange(200, 230, dtype=torch.int32).unsqueeze(0)
    played = torch.zeros(1, 30)
    inputs = (obs, ids, equip, mask, deck, played)
    logp, value = actor(*inputs)
    if logp.shape != mask.shape or value.shape != (1,):
        raise ValueError("Unexpected policy or value output shape")
    if not torch.isfinite(logp).all() or not torch.isfinite(value).all():
        raise ValueError("Nonfinite policy or value output")
    probs = logp.exp()
    if probs[mask == 0].any() or not torch.allclose(probs.sum(1), torch.ones(1)):
        raise ValueError("Invalid action mask or probability normalization")

    # Only the belief model receives the hypothetical hand and sorted dice.
    truth = torch.zeros(1, 26, dtype=torch.int32)
    truth[:, :5] = deck[:, :5]
    truth[:, 10:18] = torch.arange(1, 9)
    nll = belief(*inputs, truth)
    if nll.shape != (1,) or not torch.isfinite(nll).all() or nll.item() < 0:
        raise ValueError("Invalid belief output")

    print(f"CPU inference OK  step={state['step']}")
    for name, model in (("Mirror", actor), ("Belief", belief)):
        print(f"{name} parameters={sum(p.numel() for p in model.parameters()):,}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?",
                        default=ROOT / "weights" / "linnea-2600.pt",
                        help="checkpoint path (default: weights/linnea-2600.pt)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        check(args.checkpoint)
    except (OSError, EOFError, KeyError, TypeError, ValueError, RuntimeError, pickle.UnpicklingError) as exc:
        parser.error(f"{args.checkpoint}: {exc}")


if __name__ == "__main__":
    main()
