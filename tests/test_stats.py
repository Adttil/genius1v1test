"""Run with python tests/test_stats.py."""
import csv
from itertools import product
import json
import math
from pathlib import Path
import random
import sys
import os
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stats import _sign_p, contrast, summarize

HISTORY = Path(os.environ.get("RETAIM_HISTORY", Path(__file__).resolve().parent / "history"))


def make(*results):
    """Letters describe each seat's result from the candidate's perspective."""
    return [
        dict(seed=s, seat=a, winner={"W": a, "L": 1 - a, "D": 255}[letter], actions=4 + a)
        for s, result in enumerate(results) for a, letter in enumerate(result)
    ]


def brute(values):
    threshold = abs(sum(values))
    count = sum(abs(sum(a*b for a, b in zip(signs, values))) >= threshold
                for signs in product([-1, 1], repeat=len(values)))
    return count / 2 ** len(values)


class StatsTests(unittest.TestCase):
    def test_mixed_draws_and_seat_order(self):
        rows = make("WW", "WL", "LL", "WD", "DL", "DD")
        result = summarize(rows[::-1])
        self.assertEqual(result, summarize(rows))
        self.assertEqual(result["wins"], 4)
        self.assertEqual(result["draws"], 4)
        self.assertEqual(result["losses"], 4)
        self.assertEqual(result["games"], 12)
        self.assertEqual(result["score"], 0.5)
        self.assertEqual(result["seat0"], 4/6)
        self.assertEqual(result["seat1"], 2/6)
        self.assertEqual(result["mean_actions"], 4.5)
        self.assertEqual(result["sweep"], 1)
        self.assertEqual(result["swept"], 1)
        self.assertEqual(result["split"], 1)
        self.assertEqual(result["draw_pairs"], 3)
        self.assertEqual(result["p"], 1.)
        json.dumps(result, allow_nan=False)

    def test_degenerate_and_small(self):
        for pair in ("WW", "WL", "DD", "LL"):
            result = summarize(make(pair))
            self.assertEqual((result["lo"], result["hi"], result["p"]), (0., 1., 1.))
        data = make(*(["WW"]*40))
        result = summarize(data)
        self.assertEqual(result["p"], 2**-39)
        self.assertLess(result["lo"], 1.)
        self.assertEqual(result["hi"], 1.)
        same = contrast(data, data)
        self.assertEqual((same["delta"], same["p"]), (0., 1.))
        self.assertLess(same["lo"], 0.)
        self.assertEqual(same["lo"], -same["hi"])

    def test_missing_duplicate_invalid(self):
        good = make("WL", "WL")
        for bad in [[], good[1:], good + good[:1], good[:1] * 2, [None], [{}]]:
            with self.assertRaises(ValueError):
                summarize(bad)
        for field, value in [("winner", 2), ("winner", -1), ("winner", 0.0), ("winner", None),
                             ("seat", 2), ("seat", False), ("seed", "1"), ("actions", []),
                             ("actions", -1), ("actions", 2.5)]:
            with self.assertRaises(ValueError):
                summarize([dict(good[0], **{field: value}), *good[1:]])
        other = [dict(row, seed=row["seed"]+1) for row in good]
        with self.assertRaises(ValueError):
            contrast(good, other)
        with self.assertRaises(ValueError):
            contrast(good, good[1:])

    def test_p_against_full_enumeration(self):
        rng = random.Random(8124)
        for n in range(1, 12):
            for _ in range(20):
                values = [rng.randrange(-4, 5) for _ in range(n)]
                self.assertEqual(_sign_p(values), brute(values))
        self.assertEqual(summarize(make("WW","WD","DW","WW","DL"))["p"], brute([2,1,1,2,-1]))

    def test_contrast_and_numpy(self):
        new = make("WW", "WW", "WW", "WD", "WL", "DD", "DL")
        old = make("LL", "LD", "WL", "WL", "WL", "LW", "WW")
        new = [{k: np.uint32(v) for k,v in r.items()} for r in new]
        change = contrast(new, old[::-1])
        self.assertEqual(change["delta"], 7 / 28)
        self.assertEqual(change["p"], brute([4,3,2,1,0,0,-3]))
        reverse = contrast(old, new)
        self.assertEqual(change["delta"], -reverse["delta"])
        self.assertEqual(change["lo"], -reverse["hi"])
        self.assertEqual(change["hi"], -reverse["lo"])
        self.assertEqual(change["p"], reverse["p"])
        json.dumps([change, summarize(new)], allow_nan=False)

    @unittest.skipUnless((HISTORY / "matches.csv").exists(), "historical JSONL not present")
    def test_historical_matches(self):
        def read(name):
            games = map(json.loads, (HISTORY / name).read_text().splitlines())
            return [dict(seed=g["seed"], seat=g["a_seat"], winner=g["winner"],
                         actions=len(g["moves"])) for g in games]
        initial = read("linnea-v9-v7-128pairs-286171.jsonl")
        replica = read("linnea-v9-v7-384pairs-7999481.jsonl")
        main = read("linnea-v9-v6-256pairs-286171.jsonl")
        control = read("linnea-v7-v6-128pairs-286171.jsonl")
        sample = read("linnea-v9-v9-8pairs-955402.jsonl")
        self.assertEqual(summarize(sample)["split"], 8)
        with (HISTORY/"matches.csv").open(encoding="utf-8-sig") as source:
            table = list(csv.DictReader(source))
        for rows, reference in zip([initial, replica, initial+replica, main, control], table):
            result = summarize(rows)
            for key, field in [("pairs","pairs"),("wins","wins"),("losses","losses"),
                               ("score","wr"),("lo","paired95_low"),("hi","paired95_high"),
                               ("p","exact_p"),("seat0","seat0_wr"),("seat1","seat1_wr"),
                               ("sweep","a_2_0"),("swept","a_0_2"),("split","split_1_1")]:
                self.assertTrue(math.isclose(result[key], float(reference[field]), rel_tol=1e-12),
                                (reference["label"], key))
        shared = {r["seed"] for r in control}
        change = contrast([r for r in main if r["seed"] in shared], control)
        self.assertEqual(change["delta"], 17 / 256)
        self.assertAlmostEqual(change["p"], 0.11108052267769365)


if __name__ == "__main__":
    unittest.main(verbosity=2)
