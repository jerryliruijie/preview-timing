"""Audit every fixed set via prefix histograms of unpruned path multisets."""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import gcd
import json

from paths import ROOT, MOVES, orbit


@lru_cache(maxsize=150000)
def extend(paths, full):
    # An observation group may contain many partial walks ending at the
    # same cell. Keep them all, splitting out a common integer factor.
    outcomes = defaultdict(list)
    for p, value in paths:
        for axis, sign, nxt, scale in MOVES[p]:
            report = 2*axis + (sign if full else 0)
            outcomes[report].append((nxt, value*scale))
    output = []
    for group in outcomes.values():
        factor = gcd(*(w for p, w in group))
        values = tuple(sorted((p, w//factor) for p, w in group))
        output.append((values, factor))
    return tuple(output)


def static_values(start):
    results = {}

    def branch(t, chosen, histogram):
        if t == 10:
            results[chosen] = sum(n*max(v for _, v in group) for group, n in histogram.items())
            return
        for full in (False, True):
            if (full and len(chosen) == 6) or (not full and t-len(chosen) == 4):
                continue
            nxt = defaultdict(int)
            for group, n in histogram.items():
                for outcome, factor in extend(group, full):
                    nxt[outcome] += n*factor
            branch(t+1, chosen + (str(t) if full else ""), nxt)

    branch(0, "", {((start, 1),): 1})
    return results


def main():
    design = json.loads((ROOT/"design.json").read_text(encoding="utf8"))
    patterns = {"".join(c) for c in combinations("0123456789", 6)}
    assert set(design["static"]) == patterns
    overall = defaultdict(int)
    by_start = 0
    for x in range(3):
        for y in range(x, 3):
            scores = static_values(5*x+y)
            assert set(scores) == patterns
            for p in orbit(x, y):
                for mask, score in scores.items():
                    assert score == design["static"][mask][p], (mask, p)
                    overall[mask] += score
                by_start += max(scores.values())
            print("start", x, y, "optima", sorted(m for m in scores if scores[m] == max(scores.values())), flush=True)
    assert max(overall, key=overall.get) == design["lines"]["fixed_set"]
    for name, num in (("fixed", max(overall.values())), ("best_by_start", by_start)):
        prob = Fraction(num, 25*60**10)
        assert str(prob) == design["lines"][name]["exact"]
        print(name, prob, float(prob))
    print("verified entries", len(patterns)*25)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()
