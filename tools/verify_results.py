"""Recompute the step-2600 results from published games using only Python."""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "main"
WEIGHTS = ROOT / "weights" / "linnea-2600.pt"
SHA256 = "4450961a0b01ffe860061f250b2d62bb54ec47f6089e002d8552cbb7e1ab2ff4"

if __name__ == "__main__":
    sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from stats import contrast, summarize


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def compare(label, computed, published):
    """Allow small platform differences in floating-point statistics only."""
    if isinstance(computed, dict) and isinstance(published, dict):
        mismatch = computed.keys() ^ published.keys()
        if mismatch:
            raise ValueError(f"{label}: missing or unexpected fields {sorted(mismatch)}")
        for key, value in computed.items():
            compare(f"{label}.{key}", value, published[key])
        return
    if type(computed) is type(published):
        if isinstance(computed, float):
            if math.isfinite(computed) and math.isclose(computed, published, rel_tol=1e-12):
                return
        elif computed == published:
            return
    raise ValueError(f"{label}: computed {computed!r}, published {published!r}")


def read_group(tag, mode, batches):
    folder = RESULTS / "matches" / f"2600-{tag}-v9-{mode}"
    expected = [folder / f"{i:04d}.json" for i in range(batches)]
    if sorted(folder.glob("*.json")) != expected:
        raise ValueError(f"{folder}: expected exactly {batches} numbered batches from 0000")
    rows = []
    totals = dict(seconds=0.0, search_seconds=0.0, attempted=0, searched=0, changed=0)
    for path in expected:
        batch = read_json(path)
        try:
            if not isinstance(batch["rows"], list) or len(batch["rows"]) != 128:
                raise ValueError("expected 128 games")
            summarize(batch["rows"])  # Each batch must have 64 complete seat pairs.
            rows.extend(batch["rows"])
            for key in totals:
                totals[key] += batch[key]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return rows, dict(tag=tag, v=9, mode=mode, **summarize(rows), **totals)


def changes(candidate, baseline):
    paired = contrast(candidate, baseline)

    def scores(rows):
        return {(r["seed"], r["seat"]): 0.5 if r["winner"] == 255 else int(r["winner"] == r["seat"])
                for r in rows}

    before, after = scores(baseline), scores(candidate)
    improved = sum(after[k] > before[k] for k in before)
    decreased = sum(after[k] < before[k] for k in before)
    return dict(improved=improved, decreased=decreased,
                identical=len(before) - improved - decreased, **paired)


def verify():
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{WEIGHTS}: SHA-256 {digest}, expected {SHA256}")

    published = read_json(RESULTS / "evaluation.json")
    if not isinstance(published, list):
        raise ValueError("evaluation.json: expected a list")
    entries = {(r["tag"], r["mode"]): r for r in published}
    if len(entries) != len(published):
        raise ValueError("evaluation.json: duplicate group")

    games = {}
    for tag, batches, modes in (
        ("dev", 2, ("raw", "prior", "strict", "short", "long")),
        ("test", 8, ("raw",)),
        ("confirm", 8, ("raw", "short", "long")),
    ):
        for mode in modes:
            rows, result = read_group(tag, mode, batches)
            games[tag, mode] = rows
            if mode != "raw":
                result["contrast"] = contrast(rows, games[tag, "raw"])
            if (tag, mode) == ("confirm", "long"):
                result["vs_short"] = contrast(rows, games[tag, "short"])
            compare(f"evaluation.json {tag}/{mode}", result, entries.pop((tag, mode), None))
    if entries:
        raise ValueError(f"evaluation.json: unexpected groups {list(entries)}")

    # Pool only the two independent direct-policy sets. Search is paired on confirm.
    raw, short, long = (games["confirm", mode] for mode in ("raw", "short", "long"))
    direct = summarize(games["test", "raw"] + raw)
    summary = {
        "direct": direct,
        "短考减直接决策": changes(short, raw),
        "长考减直接决策": changes(long, raw),
        "长考减短考": changes(long, short),
    }
    compare("summary.json", summary, read_json(RESULTS / "summary.json"))

    print(f"Verified {WEIGHTS.name}  SHA-256 {digest}")
    print(f"Direct vs v9  {direct['wins']} wins, {direct['draws']} draws, "
          f"{direct['losses']} losses in {direct['games']} games")
    print(f"Score {direct['score']:.2%}  95% CI [{direct['lo']:.2%}, {direct['hi']:.2%}]")
    for name, key in (("direct", "长考减直接决策"), ("short", "长考减短考")):
        c = summary[key]
        print(f"Long vs {name}  {c['delta'] * 100:+.2f} percentage points  "
              f"95% CI [{c['lo'] * 100:+.2f}, {c['hi'] * 100:+.2f}]  p={c['p']:.4g}")


if __name__ == "__main__":
    try:
        verify()
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
        sys.exit(f"Verification failed: {exc}")
