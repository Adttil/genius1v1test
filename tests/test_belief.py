"""CPU tests for the independent sampler. Run with python -B tests/test_belief.py."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from belief import Belief


def roots(hands, dice):
    b = len(hands)
    obs = torch.zeros(b, 2448)
    obs[:, 18] = torch.tensor(hands) / 10
    obs[:, 16] = torch.tensor(dice) / 16
    deck = torch.zeros(b, 30, dtype=torch.int32)
    deck[:, :4] = torch.tensor([210, 222, 222, 232])
    return (obs, torch.zeros(b, 96, dtype=torch.int32), torch.zeros(b, 24, dtype=torch.int32),
            torch.ones(b, 122), deck, torch.zeros(b, 30))


class DrawTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(72)
        self.net = Belief().eval()

    def test_public_constraints(self):
        inputs = roots([4, 3, 2, 1, 4, 1, 0, 1], [8, 0, 3, 4, 4, 6, 16, 0])
        played = inputs[-1]
        played[:, 1] = 1  # one of two identical cards has been played
        played[[2, 3, 4, 5], 0] = 1
        played[5, 1:4] = torch.tensor([2., 0., 1.])
        extras = torch.tensor([0, 244, 244, 210, 222, 232, -1, 5400]).repeat(8, 1)
        coins = torch.rand(8, 24, 26)
        coins[:, 0] = 0.
        coins[:, 1] = 1. - 2.**-24
        opts = dict(legend=210, retained=torch.tensor([2, -1, -1, 0, -1, -1, -1, 1]),
                    uniforms=coins, allowed=extras)
        original = [v.clone() for v in inputs]
        state = torch.get_rng_state()
        worlds = self.net.sample(*inputs, **opts)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(inputs, original)))
        self.assertTrue(torch.equal(worlds, self.net.sample(*inputs, **opts)))
        self.assertEqual(worlds.dtype, torch.int32)
        self.assertEqual(worlds.shape, (8, 24, 26))
        self.assertTrue((worlds[0, :, 2] == 210).all())
        self.assertTrue((worlds[0, :, :4].sort().values == torch.tensor([210, 222, 232, 244])).all())
        self.assertEqual(worlds[1, 0, 0], 210)  # not retained, still drawable
        self.assertFalse((worlds[2] == 210).any())
        self.assertFalse(worlds[[3, 4, 7]].any())  # spent legend, shortage, invalid slot
        self.assertTrue((worlds[5, :, 0] == 244).all())
        for row in (0, 1, 2, 5, 6):
            nh = round(inputs[0][row, 18].item() * 10)
            nd = round(inputs[0][row, 16].item() * 16)
            self.assertTrue((worlds[row, :, :nh] >= 200).all())
            self.assertFalse(worlds[row, :, nh:10].any())
            dice = worlds[row, :, 10:10+nd]
            self.assertTrue(((dice >= 1) & (dice <= 8)).all())
            self.assertTrue((dice[:, 1:] >= dice[:, :-1]).all())
            self.assertFalse(worlds[row, :, 10+nd:].any())

    @torch.no_grad()
    def test_cached_decoder_matches_full_sequence(self):
        inputs = roots([4, 2], [16, 4])
        opts = dict(retained=torch.tensor([-1, 1]), legend=210, allowed=torch.empty(2, 0),
                    uniforms=torch.rand(2, 6, 26))
        seen = []
        handles = [head.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
                   for head in (self.net.cards, self.net.dice)]
        try:
            worlds = self.net.sample(*inputs, **opts)
        finally:
            for handle in handles:
                handle.remove()
        self.assertTrue((worlds[0, :, :4].sort().values == torch.tensor([210, 222, 222, 232])).all())
        ctx = self.net.encode(*inputs).repeat_interleave(6, 0)
        hand, dice = worlds.reshape(-1, 26).split([10, 16], 1)
        expected = self.net._decode(ctx, hand, dice)
        torch.testing.assert_close(torch.stack(seen, 1), expected, rtol=1e-4, atol=2e-5)
        with torch.autocast('cpu', torch.bfloat16):
            other = self.net.sample(*inputs, **opts)
        self.assertTrue((other[1, :, 1] == 210).all())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
