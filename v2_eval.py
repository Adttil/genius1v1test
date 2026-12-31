"""Greedy, full-precision development games against frozen opponents."""
import hashlib
from math import gcd

import numpy as np
import torch

from learn import Runner, teach
from network import Mirror
from policy import ROOT, load_teacher
from stats import contrast, summarize
from v2_arena import Arena
from v2_learn import visible

V0_SHA = "7b5e7fd4f352aea48cd01dcd17b40439efd96430fcb14d6f446e98b85d53e0f2"


def reference_v0(device):
    path = ROOT / "runs/extended/latest.pt"
    if not path.is_file():
        path = ROOT / "handoff/v0-15000.pt"
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != V0_SHA:
            raise ValueError("Expected the original frozen v0 checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = Mirror().eval().requires_grad_(False)
    net.load_state_dict(saved["actor"])
    for p, w in zip(net.parameters(),saved["ema"],strict=True):
        p.copy_(w)
    return net.to(device)


class Bench:
    def __init__(self, learner, n):
        self.device = learner.device
        self.candidate = Runner(lambda x: learner.ema(*x)[0], self.device, half=False)
        self.v9 = load_teacher(9, self.device)
        self.v0 = reference_v0(self.device)
        self.bots = {
            "v9": Runner(lambda x: teach(self.v9,x)[0], self.device, half=False),
            "v0": Runner(lambda x: self.v0(*x)[0], self.device, half=False),
            "past": Runner(lambda x: learner.past(*x)[0], self.device, half=False)
        }
        # Exact prior development set, disjoint from training and future confirmation.
        self.seeds = np.random.default_rng(1400000000).choice(90000000,size=n,replace=False)+1400000000

    @torch.no_grad()
    def run(self, bot, check):
        rows = []
        pairs = min(64, len(self.seeds))
        side = np.arange(pairs*2) % 2
        for block in self.seeds.reshape(-1, pairs):
            starts = np.repeat(block, 2)
            with Arena(starts, self.device) as a:
                turn = 0
                while a.observe():
                    if turn % 16 == 0:
                        check()
                    x = visible(a,self.device)
                    raw = list(x[:6])
                    raw[3] = a.data[3].to(self.device, non_blocking=True)
                    ours = self.candidate(x)
                    theirs = self.bots[bot](x if bot == "past" else raw)
                    learn = torch.as_tensor(a.meta[:,0] == side, device=self.device)
                    action = torch.where(learn,ours.argmax(1),theirs.argmax(1))
                    a.advance(action.int().cpu().numpy())
                    turn += 1
                rows.extend(dict(seed=int(seed),seat=int(slot),winner=int(m[1]),actions=int(m[2]))
                            for seed, slot, m in zip(starts,side,a.meta))
        return summarize(rows), rows


def ice_summary(rows):
    """Aggregate four games per seed, retaining the two seat pairs as one cluster."""
    ice = [r for r in rows if r["seat"] == r["ice_seat"]]
    lyney = [r for r in rows if r["seat"] != r["ice_seat"]]
    a, b = summarize(ice), summarize(lyney)
    # The paired contrast of I vs (1 - L) is twice the combined score minus
    # one. Its interval accounts for covariance of the two decks on each seed.
    reverse = [dict(r, seat=1-r["seat"]) for r in lyney]
    change = contrast(ice, reverse)
    total = {k: a[k] + b[k] for k in ("games", "wins", "losses", "draws", "pairs")}
    total.update({k: (a[k]+b[k])/2 for k in ("score", "seat0", "seat1", "mean_actions")})
    total.update(seeds=change["pairs"], lo=(1+change["lo"])/2, hi=(1+change["hi"])/2,
                 p=change["p"], ci_method=change["ci_method"])
    return {"all": total, "ice": a, "lyney": b}


class IceBench:
    """Paired seats, with one deck for specialist development or both for confirmation."""

    def __init__(self, learner, n=128, *, deck=None):
        if deck not in (None, "ice", "lyney"):
            raise ValueError("Unknown evaluation deck")
        self.deck = deck
        self.device = learner.device
        self.seeds = np.random.default_rng(1400000000).choice(90000000, size=n, replace=False)+1400000000
        if deck:
            self.candidate = Runner(lambda x: learner.ema(*x)[0], self.device, half=False)
            self.lyney = None
            self.v9 = Runner(lambda x: learner.v9.forward_policy(*x[:4], my_deck_ids=x[4])[0],
                             self.device, half=False)
            return
        ice = getattr(learner, "ice_actor", None)
        lyney = getattr(learner, "lyney_actor", None)
        if ice is None:
            ice = learner.ema
        if lyney is None:
            lyney = learner.ema
        self.candidate = Runner(lambda x: ice(*x)[0], self.device, half=False)
        self.lyney = Runner(lambda x: lyney(*x)[0], self.device, half=False) if lyney is not ice else None
        self.past = Runner(lambda x: learner.past(*x)[0], self.device, half=False)
        teacher = getattr(learner, "v9", None)
        if teacher is None:
            teacher = load_teacher(9, self.device)
        self.v9 = Runner(lambda x: teacher.forward_policy(*x[:4], my_deck_ids=x[4])[0],
                         self.device, half=False)

    @torch.no_grad()
    def run(self, bot, check):
        if bot not in ("v9", "past") or self.deck and bot != "v9":
            raise ValueError(f"Unknown ice opponent: {bot}")
        rows = []
        # Keep the CUDA graph's row count fixed, including the last block.
        count = 2 if self.deck else 4
        size = gcd(128 // count, len(self.seeds))
        side = np.tile([0, 1], size * count // 2)
        if self.deck:
            ice_seat = side if self.deck == "ice" else 1-side
        else:
            ice_seat = np.tile([0, 1, 1, 0], size)
            our_ice = torch.as_tensor(side == ice_seat, device=self.device)
        for block in self.seeds.reshape(-1, size):
            starts = np.repeat(block, count)
            with Arena(starts, self.device, ice_seat=ice_seat) as a:
                turn = 0
                while a.observe():
                    if turn % 16 == 0:
                        check()
                    x = visible(a, self.device)
                    ours = self.candidate(x).argmax(1)
                    if self.lyney is not None:
                        ours = torch.where(our_ice, ours, self.lyney(x).argmax(1))
                    if bot == "v9":
                        # Same public observation as V2, with every legal reroll
                        # preset and the acting player's own deck for Retaim.
                        raw = [*x[:3], *(t.to(self.device, non_blocking=True) for t in a.data[3:5])]
                        theirs = self.v9(raw)
                    else:
                        theirs = self.past(x)
                    learn = torch.as_tensor(a.meta[:, 0] == side, device=self.device)
                    action = torch.where(learn, ours, theirs.argmax(1))
                    a.advance(action.int().cpu().numpy())
                    turn += 1
                rows.extend(dict(seed=int(seed), seat=int(seat), ice_seat=int(ice),
                                 winner=int(m[1]), actions=int(m[2]), rounds=int(m[4]))
                            for seed, seat, ice, m in zip(starts, side, ice_seat, a.meta, strict=True))
        if self.deck:
            return {self.deck: summarize(rows)}, rows
        return ice_summary(rows), rows
