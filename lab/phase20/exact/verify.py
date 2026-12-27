"""Fast consistency checks. Use --full to also regenerate all five tables in memory."""
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
import argparse
import json
import subprocess
import sys

from bounds import ROOT, capacity, leaf_count
from small import direct, transcript, words


def check_transcripts():
    for n in range(1, 7):
        reports = {transcript(w, range(n)) for w in product(range(5), repeat=n)}
        labels = Counter(sum(1 << a for a in h if a != -1) for h in reports)
        assert len(reports) == leaf_count(n)
        assert all(labels[m] == capacity(n, m) for m in range(1, 32))


def check_example():
    prior = list(words((0, 1), 4))
    fixed = (3, 2, 1, 0)
    different = (3, 2, 0, 1)
    assert direct(prior, fixed) == max(direct(prior, order) for order in permutations(range(4))) == 9532215
    subset = [(w, v) for w, v in prior if w[3] == 1 and w[2] == 3]
    assert direct(subset, fixed) == 393345 and direct(subset, different) == 399825
    special = [(w, v) for w, v in subset if w[:2] in ((0, 0), (0, 1), (1, 0))]
    assert sorted(v for _, v in special) == [25920, 32400, 32400]
    gap = direct(special, different) - direct(special, fixed)
    assert gap == direct(subset, different) - direct(subset, fixed)
    assert Fraction(gap, 60**4) == Fraction(1, 2000)


def check_perimeter():
    # Enumerate the construction at n=20 for (0,0), both orientations.
    from itertools import combinations
    n = 20
    seen = set()
    for direction in ((0, 1, 2, 3), (1, 0, 3, 2)):
        for cuts in combinations(range(n - 13), 4):
            idx = (-1, *cuts, n - 13)
            extra = [j - i - 1 for i, j in zip(idx, idx[1:])]
            commands = [4] * (1 + extra[0])
            for a, length in zip(direction, extra[1:], strict=True):
                commands.extend([a] * 4 + [4] * length)
            assert len(commands) == n
            seen.add(transcript(commands, range(n)))
    assert len(seen) == 70


def check_tables():
    def load(name):
        return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))
    bounds, orders, reverse, small, prefix = map(load, ("bounds", "orders", "reverse", "small", "prefix"))
    for b, o, r in zip(bounds, orders, reverse, strict=True):
        assert b["n"] == o["n"] == r["n"]
        assert (Fraction(r["reverse"]["exact"]) <= Fraction(b["inventory_upper"]["exact"])
                <= Fraction(b["pooled_upper"]["exact"]) <= Fraction(b["elementary_upper"]["exact"]))
        diff = Fraction(o["pair_minus_chronological"]["exact"])
        assert (diff > 0) == (4 <= b["n"] <= 21)
        assert (diff < 0) == (b["n"] >= 22)
    assert prefix[-1]["n"] == 10 and prefix[-1]["budget"] == 6
    assert small[3]["adaptive_minus_best_by_start"]["exact"] == "269/300000"
    assert all(Fraction(s["adaptive_minus_best_by_start"]["exact"]) > 0 for s in small[3:6])
    old = ROOT.parents[1] / "phase19" / "census.json"
    if old.exists():
        census = json.loads(old.read_text(encoding="utf8"))
        assert len(census["cases"]) == small[2]["start_word_pairs"] == 1981
        for k, previous in [("chronological", "chronological"), ("best_fixed", "best_constant"),
                            ("adaptive", "adaptive")]:
            assert small[2][k]["exact"] == census["weighted"][previous]
        print("PASS phase19 census.json")


if __name__ == "__main__":
    assert __debug__
    args = argparse.ArgumentParser()
    args.add_argument("--full", action="store_true")
    if args.parse_args().full:
        for name in ("bounds", "orders", "small", "reverse", "prefix"):
            subprocess.run([sys.executable, "-B", str(ROOT / (name + ".py"))], check=True)
    check_transcripts()
    check_example()
    check_perimeter()
    check_tables()
    print("PASS counts, adaptive witness, perimeter, tables")
