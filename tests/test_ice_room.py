"""CPU-only checks of the estimated score under the AI room's rotation rule."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from room_score import room_score, room_summary
from stats import summarize


def rows(*pairs):
    return [dict(seed=i, seat=seat, winner={"W": seat, "L": 1-seat, "D": 255}[result], actions=3)
            for i, pair in enumerate(pairs) for seat, result in enumerate(pair)]


class RoomTests(unittest.TestCase):
    def test_long_run_mix_and_marginals_only(self):
        ice = summarize(rows("WL", "LL"))                   # 25%
        lyney = summarize(rows("WW", "WL", "WW", "WL"))    # 75%
        room = room_score(ice, lyney)
        self.assertEqual(room["ice_share"], .75)
        self.assertEqual(room["lyney_share"], .25)
        self.assertEqual(room["win_rate"], .375)
        self.assertEqual(room["score"], .375)
        self.assertIsNone(room["lo"])
        self.assertIsNone(room["hi"])
        self.assertEqual(room_score(lyney, ice)["score"], room["score"])

    def test_draws_switch_but_only_count_half(self):
        # Ice scores 50% but changes decks 75% of the time.
        r = room_summary(rows("WD", "DL"), rows("WW", "LL"))
        self.assertAlmostEqual(r["ice_share"], .4)
        self.assertAlmostEqual(r["win_rate"], .4)
        self.assertEqual(r["score"], .5)
        self.assertIsNone(r["ci_method"])
        draw_or_win = room_summary(rows("DD"), rows("WW"))
        self.assertEqual(draw_or_win["score"], .75)
        self.assertEqual(draw_or_win["win_rate"], .5)

    def test_absorbing_decks(self):
        stuck = room_summary(rows("LL"), rows("WW"))
        self.assertEqual(stuck["ice_share"], 1.)
        self.assertEqual(stuck["win_rate"], 0.)
        self.assertEqual(stuck["score"], 0.)
        same = room_summary(rows("DD"), rows("DD"))
        self.assertEqual(same["ice_share"], .5)
        self.assertEqual(same["score"], .5)
        different = room_summary(rows("DD"), rows("LL"))
        self.assertEqual(different["score"], 0.)
        self.assertEqual(different["lyney_share"], 1.)
        self.assertIsNone(different["hi"])
        self.assertEqual(different["win_rate"], 0.)
        lost = room_summary(rows("LL"), rows("LL"))
        self.assertIsNone(lost["ice_share"])
        self.assertIsNone(lost["lyney_share"])
        self.assertEqual(lost["score"], 0.)
        self.assertEqual(room_summary(rows("WW"), rows("WW"))["score"], 1.)

    def test_both_decks_share_one_seed_cluster(self):
        a = rows(*(["WW", "LL"] * 32))
        r = room_summary(a, a[::-1])
        ref = summarize(a)
        self.assertEqual(r["seeds"], 64)
        self.assertEqual(r["ci_method"], "seed_jackknife")
        self.assertAlmostEqual(r["lo"], ref["lo"])
        self.assertAlmostEqual(r["hi"], ref["hi"])
        # Reversing correlation leaves both scores at 50%, but eliminates
        # first-order variation of the harmonic mean. No zero-width interval.
        b = rows(*(["LL", "WW"] * 32))
        self.assertEqual(room_summary(a, b)["score"], .5)
        self.assertIsNone(room_summary(a, b)["lo"])

    def test_bad_samples(self):
        with self.assertRaises(ValueError):
            room_summary(rows("WL"), rows("LW","LW"))
        with self.assertRaises(ValueError):
            room_summary(rows("WL")[:1], rows("WL"))
        with self.assertRaises(ValueError):
            room_score(dict(games=1, wins=1, draws=1), summarize(rows("WW")))


if __name__ == "__main__":
    unittest.main()
