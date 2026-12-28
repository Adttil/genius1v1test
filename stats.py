"""Seed-paired arena statistics. A draw earns half a point.

Seeds must be independent, with both seats played on each seed. Inference
treats the two games as one cluster. The two-sided test conditions on the
absolute seed effects and assumes independent fair signs under the null.
"""
from collections import Counter, deque
from math import log, sqrt, ulp
from numbers import Integral
from statistics import stdev


def _pairs(rows):
    # Store twice each game's score. A seed total is four times its mean.
    pairs = {}
    actions = 0
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {i} must be a dict")
        for key in ("seed", "seat", "winner", "actions"):
            x = row.get(key)
            if isinstance(x, bool) or not isinstance(x, Integral):
                raise ValueError(f"row {i} needs an integer {key}")
        seed, seat, winner, count = (int(row[k]) for k in ("seed", "seat", "winner", "actions"))
        if seat not in (0, 1) or winner not in (0, 1, 255) or count < 0:
            raise ValueError(f"row {i} has an invalid seat, winner or action count")
        pair = pairs.setdefault(seed, [None, None])
        if pair[seat] is not None:
            raise ValueError(f"duplicate seat {seat} for seed {seed}")
        pair[seat] = 1 if winner == 255 else 2 * (winner == seat)
        actions += count
    if not pairs:
        raise ValueError("expected at least one seed pair")
    for seed, pair in pairs.items():
        if None in pair:
            raise ValueError(f"seed {seed} needs one game per seat")
    return pairs, actions


def _sign_p(effects):
    """Exact two-sided sign-flip probability for the absolute sum.

    With no draws, a head-to-head test reduces to the exact binomial test
    on sweeps. For unequal effects, count subsets by their integer weight.
    """
    observed = abs(sum(effects))
    if not observed:
        return 1.0
    counts = Counter(abs(x) for x in effects if x)
    cutoff = (sum(w * n for w, n in counts.items()) - observed) // 2

    # Coefficients of F(z) = product_w (1 + z**w)**counts[w] count sign
    # assignments. For the coefficient c[k], differentiate F to obtain
    # k*c[k] = sum_w w*counts[w]*q_w[k-w], where q_w = F/(1 + z**w).
    # Keep a delay line of length w for q_w[k] = c[k] - q_w[k-w].
    lag = {w: deque([0] * (w - 1) + [1]) for w in counts}
    tail = 1  # c[0]
    for k in range(1, cutoff + 1):
        coefficient = sum(w * n * lag[w][0] for w, n in counts.items()) // k
        tail += coefficient
        for q in lag.values():
            q.append(coefficient - q.popleft())
    # The two tails are disjoint. Floor underflow at the smallest float.
    return max(ulp(0.0), (2 * tail) / (1 << sum(counts.values())))


def _inference(effects, center, lower, upper):
    """Effects use quarter points relative to the specified null center."""
    n = len(effects)
    estimate = center + sum(effects) / (4 * n)
    # Preserve the historical seed-level normal interval for large samples.
    # A bounded-mean interval avoids false precision for small or sparse data.
    if n < 30 or n - max(Counter(effects).values()) < 5:
        half = (upper - lower) * sqrt(log(40) / (2 * n))
        method = "hoeffding"
    else:
        half = 1.959963984540054 * stdev(effects) / (4 * sqrt(n))
        method = "normal"
    return estimate, {
        "pairs": n,
        "lo": max(lower, estimate - half),
        "hi": min(upper, estimate + half),
        "ci_method": method,
        "p": _sign_p(effects),
    }


def summarize(rows):
    """Score against 50%. Each seed needs seats 0 and 1, winner 255 means draw.

    split counts exactly one win and one loss. draw_pairs counts all pairs
    with any draw. Together with sweep and swept these partition the seeds.
    """
    pairs, actions = _pairs(rows)
    n = len(pairs)
    games = 2 * n
    outcomes = Counter(x for pair in pairs.values() for x in pair)
    score, info = _inference([sum(p) - 2 for p in pairs.values()], 0.5, 0.0, 1.0)
    return {
        "games": games, "wins": outcomes[2], "losses": outcomes[0], "draws": outcomes[1],
        "score": score, **info,
        "seat0": sum(p[0] for p in pairs.values()) / games,
        "seat1": sum(p[1] for p in pairs.values()) / games,
        "sweep": sum(p == [2, 2] for p in pairs.values()),
        "split": sum(0 in p and 2 in p for p in pairs.values()),
        "swept": sum(p == [0, 0] for p in pairs.values()),
        "draw_pairs": sum(1 in p for p in pairs.values()),
        "mean_actions": actions / games,
    }


def contrast(rows, base):
    """Paired change in score, candidate minus baseline on identical seeds.

    Use the same opponent and conditions. Each sign flip exchanges the two
    policies on both seats of a seed together.
    """
    current, _ = _pairs(rows)
    baseline, _ = _pairs(base)
    if current.keys() != baseline.keys():
        raise ValueError("candidate and baseline must use the same seeds")
    diffs = [sum(current[s]) - sum(baseline[s]) for s in current]
    delta, info = _inference(diffs, 0.0, -1.0, 1.0)
    return {"delta": delta, **info}
