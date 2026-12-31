"""Estimated long-run score when our win or draw makes the AI host switch decks.

For Ice and Lyney non-loss probabilities p and q, stationarity requires
share_ice * p = share_lyney * q. Draws earn half a point.
The estimate assumes independent new deals, not the room scheduler's mix.
"""
from collections import Counter
from math import sqrt
from statistics import stdev

from stats import _pairs


def room_score(ice, lyney):
    """Combine two stats.summarize results. Marginals alone give no paired CI."""
    n, p, d = ice["games"], ice["wins"], ice["draws"]
    m, q, e = lyney["games"], lyney["wins"], lyney["draws"]
    if n <= 0 or m <= 0 or min(p, q, d, e) < 0 or p+d > n or q+e > m:
        raise ValueError("invalid deck outcome counts")

    # Use counts, allowing different totals on the two sides. Each stationary
    # weight is proportional to the *other* side's probability of switching.
    switch_ice, switch_lyney = p + d, q + e
    denom = switch_ice*m + switch_lyney*n
    if denom:
        a, b = switch_lyney*n / denom, switch_ice*m / denom
        wins = (switch_lyney*p + switch_ice*q) / denom
        score = wins + (switch_lyney*d + switch_ice*e) / (2*denom)
    else:
        # Both decks always lose. Shares depend on the opening deck.
        a = b = None
        wins = score = 0.
    return dict(score=score, win_rate=wins, ice_share=a, lyney_share=b,
                lo=None, hi=None, ci_method=None)


def room_summary(ice_rows, lyney_rows):
    """95% jackknife interval, deleting both seats on both decks for one seed."""
    ice, _ = _pairs(ice_rows)
    lyney, _ = _pairs(lyney_rows)
    if ice.keys() != lyney.keys():
        raise ValueError("room evaluation requires identical seeds on both decks")
    n = len(ice)

    def totals(pairs):
        return dict(games=2*n, wins=sum(p.count(2) for p in pairs.values()),
                    draws=sum(p.count(1) for p in pairs.values()))

    a, b = totals(ice), totals(lyney)
    result = dict(room_score(a, b), seeds=n)
    if n < 30 or not (a["wins"] + a["draws"]) or not (b["wins"] + b["draws"]):
        return result

    def exclude(counts, pair):
        return dict(games=counts["games"]-2, wins=counts["wins"]-pair.count(2),
                    draws=counts["draws"]-pair.count(1))

    leave_one = [room_score(exclude(a, ice[k]), exclude(b, lyney[k]))["score"] for k in ice]
    if n - max(Counter(leave_one).values()) < 5:
        return result
    se = (n-1) * stdev(leave_one) / sqrt(n)
    half = 1.959963984540054 * se
    result.update(lo=max(0., result["score"]-half), hi=min(1., result["score"]+half),
                  ci_method="seed_jackknife")
    return result
