"""Run separately via python tests/test_ice_arena.py after build_v2.ps1 -Ice."""
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    os.environ["ICE_LYNEY"] = "1"
if os.environ.get("ICE_LYNEY") == "1":
    from v2_arena import Arena, ICE_CODES


@unittest.skipUnless(os.environ.get("ICE_LYNEY") == "1", "requires separate ice arena process")
class IceArenaTests(unittest.TestCase):
    def test_public_masks_and_deck_roles(self):
        with Arena([49, 49], train=True, ice_seat=[0, 1]) as a:
            a.observe()
            ice, lyney = a.data[4].clone()
            self.assertFalse(torch.equal(ice, lyney))
            self.assertTrue(torch.equal(a.foe_deck, a.data[4].flip(0)))
            self.assertTrue((a.truth[:, :5, None] == a.foe_deck[:, None, :]).any(2).all())
            a.advance([68, 68])
            a.observe()
            self.assertTrue(torch.equal(a.foe_deck, torch.stack([ice, lyney])))
            self.assertTrue(torch.equal(a.data[4], torch.stack([lyney, ice])))
            self.assertEqual(a.candidates([0, 1])[:, 1].tolist(), [1285, 1274])
        for seats in (None, [0], [1, 2], [0., .5], [-1, 1]):
            with self.assertRaises(ValueError):
                Arena([10, 11], ice_seat=seats)

    def test_simultaneous_and_canonical_reroll(self):
        for seat in (0, 1):
            with Arena([49]*32, ice_seat=[seat]*32) as a:
                a.advance(np.arange(68, 100))
                a.observe()
                for x in (*a.data, a.foe_deck, a.equivalents, a.mask):
                    self.assertTrue(torch.equal(x, x[:1].expand_as(x)))
            with Arena([49], train=True, ice_seat=[seat]) as a:
                a.replay([[70, 69, 0, 1]])
                a.observe()
                dest = a.equivalents[0].long()
                self.assertTrue(torch.equal(dest[:100], torch.arange(100)))
                self.assertTrue(torch.equal(dest[116:], torch.arange(116, 122)))
                self.assertTrue(torch.equal(a.mask[0, dest], a.data[3][0]))
                with a.fork([0]*16) as b:
                    b.advance(np.arange(100, 116))
                    b.advance([100]*16)
                    b.observe()
                    for x in (*b.data, b.foe_deck, b.mask, b.equivalents, b.truth):
                        self.assertTrue(torch.equal(x, x[dest[100:116]-100]))

    def test_branch(self):
        n = 16
        with Arena(np.arange(500, 500+n), train=True, ice_seat=np.arange(n)%2) as a:
            a.replay([[70, 69, 0, 1, 100, 100]]*n)
            a.observe()
            order = np.arange(n)[::-1]
            for y in (None, a.truth.numpy()[order]):
                with a.branch(order, np.arange(901, 901+n), targets=y) as b:
                    b.observe()
                    np.testing.assert_array_equal(b.ice_seat, a.ice_seat[order])
                    for x, z in zip([*a.data, a.foe_deck], [*b.data, b.foe_deck]):
                        self.assertTrue(torch.equal(x.flip(0), z))
                    self.assertEqual(y is not None, torch.equal(a.truth.flip(0), b.truth))
                    b.advance([67]*n)
                    b.observe()
                    self.assertTrue(torch.equal(b.foe_deck, a.data[4].flip(0)))

    def test_v9_replays(self):
        path = ROOT / "results/ice-v9/ice40-lyney4"
        if not (path/"rows.json").exists():
            self.skipTest("local v9 traces unavailable")
        report = json.loads((path/"report.json").read_bytes())
        self.assertEqual([code.decode() for code in ICE_CODES], report["codes"])
        rows = json.loads((path/"rows.json").read_bytes())
        seeds, seats = [r["seed"] for r in rows], [r["seat"] for r in rows]
        expected = [[r["winner"], r["actions"], r["rounds"]] for r in rows]
        with Arena(seeds, train=True, ice_seat=seats) as a:
            a.replay([r["trace"] for r in rows])
            self.assertEqual(a.observe(), 0)
            np.testing.assert_array_equal(a.meta[:, [1, 2, 4]], expected)
        # Re-run every recorded choice with the canonical student move.
        # Check deck roles after every turn and equivalence even for moves
        # not taken in the teacher trajectory.
        with Arena(seeds, train=True, ice_seat=seats) as a:
            decks = None
            while a.observe():
                active = np.flatnonzero(a.meta[:, 0] >= 0)
                sides = a.meta[active, 0] ^ a.ice_seat[active]
                if decks is None:
                    decks = a.data[4][:2].numpy().copy()
                np.testing.assert_array_equal(a.data[4].numpy()[active], decks[sides])
                np.testing.assert_array_equal(a.foe_deck.numpy()[active], decks[1 - sides])
                mapping = a.equivalents.numpy()
                np.testing.assert_array_equal(a.mask.numpy()[active[:, None], mapping[active]],
                                              a.data[3].numpy()[active])
                moves = np.zeros(a.n, np.int32)
                for i in active:
                    moves[i] = mapping[i, rows[i]["trace"][a.meta[i, 2]]]
                a.advance(moves)
            np.testing.assert_array_equal(a.meta[:, [1, 2, 4]], expected)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
