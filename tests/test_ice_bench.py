"""Exercise both orientations and the shared-seed interval without training."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2_eval import IceBench, ice_summary


class Table:
    def __init__(self, seeds, device, *, ice_seat):
        n = len(seeds)
        self.meta = np.zeros((n, 5), dtype=np.int32)
        self.data = [torch.zeros(n, 1) for _ in range(8)]
        self.data[3].fill_(2)
        self.mask = torch.ones(n, 1)
        self.ice = ice_seat
        self.turn = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def observe(self):
        if self.turn == 2:
            self.meta[:, 1] = self.ice
            return 0
        self.meta[:, 0] = self.turn
        self.data[4][:, 0] = torch.tensor(self.ice == self.turn)
        self.foe_deck = 1 - self.data[4]
        return len(self.ice)

    def advance(self, actions):
        # The learner picks 0 on ice or 1 on Lyney. Opponents pick 2 or 3.
        side = np.arange(len(actions)) % 2
        expected = (self.turn != self.ice).astype(int) + 2 * (side != self.turn)
        np.testing.assert_array_equal(actions, expected)
        self.turn += 1


class IceTests(unittest.TestCase):
    @patch("v2_eval.Arena", Table)
    def test_one_sided_development_uses_only_ema_and_v9(self):
        for deck, slot in (("ice", 0), ("lyney", 1)):
            def policy(*x):
                return [torch.nn.functional.one_hot(torch.full((len(x[0]),), slot), 4)]
            def rival(*x, my_deck_ids):
                return [torch.nn.functional.one_hot(3-my_deck_ids[:, 0].long(), 4)]
            learner = SimpleNamespace(ema=policy, device="cpu", v9=SimpleNamespace(forward_policy=rival))
            score, rows = IceBench(learner, 128, deck=deck).run("v9", lambda: None)
            self.assertEqual(set(score), {deck})
            self.assertEqual(len(rows), 256)
            self.assertEqual(len({(r["seed"],r["seat"]) for r in rows}), 256)
            self.assertTrue(all((r["seat"]==r["ice_seat"]) == (deck=="ice") for r in rows))

    @patch("v2_eval.Arena", Table)
    def test_specialist_switches_our_actor_by_deck_on_both_seats(self):
        def choose(slot):
            return lambda *x: [torch.nn.functional.one_hot(torch.full((len(x[0]),),slot),4)]
        def rival(*x,my_deck_ids):
            return [torch.nn.functional.one_hot(3-my_deck_ids[:,0].long(),4)]
        learner = SimpleNamespace(ema=choose(0),lyney_actor=choose(1),device="cpu",
                                  v9=SimpleNamespace(forward_policy=rival))
        summary,_ = IceBench(learner,n=4).run("v9",lambda:None)
        self.assertEqual(summary["ice"]["wins"],8)
        self.assertEqual(summary["lyney"]["losses"],8)
        learner.ice_actor = learner.ema
        learner.ema = learner.lyney_actor
        del learner.lyney_actor
        switched,_ = IceBench(learner,n=4).run("v9",lambda:None)
        self.assertEqual(summary, switched)

    @patch("v2_eval.Arena", Table)
    def test_role_deck_and_mask(self):
        def policy(*x):
            self.assertTrue(torch.all(x[3] == 1))
            return [torch.nn.functional.one_hot(x[4][:, 0].long(), 4)]

        def teacher(obs, ids, eq, mask, my_deck_ids):
            self.assertTrue(torch.all(mask == 2))
            return [torch.nn.functional.one_hot(3 - my_deck_ids[:, 0].long(), 4)]

        actor = SimpleNamespace(device="cpu", ema=policy, lyney_actor=None, past=lambda *x: [policy(*x)[0].roll(2, 1)],
                                v9=SimpleNamespace(forward_policy=teacher))
        bench = IceBench(actor)
        result, rows = bench.run("v9", lambda: None)
        self.assertEqual((result, rows), bench.run("past", lambda: None))
        self.assertEqual(len({(r["seed"], r["seat"], r["ice_seat"]) for r in rows}), 512)
        self.assertEqual(result["all"]["seeds"], 128)
        self.assertEqual(result["ice"]["score"], 1.)
        self.assertEqual(result["lyney"]["score"], 0.)
        self.assertEqual(result["all"]["score"], .5)

    def test_seed_cluster_interval_including_draws(self):
        rows = [dict(seed=i, seat=s, ice_seat=t, winner=(s if i < 20 else 1-s) if s else 255, actions=1)
                for i in range(40) for s in (0, 1) for t in (0, 1)]
        result = ice_summary(rows[::-1])
        self.assertEqual(result["all"]["draws"], 80)
        self.assertEqual(result["all"]["games"], 160)
        self.assertAlmostEqual(result["all"]["score"], .5)
        # Both deck outcomes are identical per seed. Pooling cannot reduce uncertainty.
        self.assertAlmostEqual(result["all"]["lo"], result["ice"]["lo"])
        self.assertAlmostEqual(result["all"]["hi"], result["ice"]["hi"])


if __name__ == "__main__":
    unittest.main()
