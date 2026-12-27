"""An attainable lower bound with access to the entire command buffer.

Process the last instruction first, tracking a score for each possible
location immediately before the suffix.  No endpoint is revealed.
"""
from collections import defaultdict
from fractions import Fraction
from math import gcd
import json

from bounds import DEN, NEXT, N_VALUES, ROOT, STARTS, WEIGHT, display, output
from orders import CANON


PREV = tuple(tuple((a, p) for p in STARTS for a, dest in NEXT[p] if dest == q)
             for q in STARTS)


def advance(current):
    result = defaultdict(int)
    for (seen, vector), multiplier in current.items():
        children = defaultdict(dict)
        for q, weight in vector:
            for symbol, p in PREV[q]:
                # At a given history, each changed mask identifies the
                # reported symbol. The unchanged mask means a repeat.
                dest = children[seen | (1 << symbol)]
                value = weight * WEIGHT[p]
                if dest.get(p, 0) < value:
                    dest[p] = value
        for updated, dest in children.items():
            common = gcd(*dest.values())
            label, transform = CANON[updated]
            normalized = tuple(sorted((transform[p], w // common) for p, w in dest.items()))
            result[label, normalized] += multiplier * common
    return result


def evaluate(lengths, trace=False):
    current = {(0, tuple((p, 1) for p in STARTS)): 1}
    answers = {}
    for n in range(1, max(lengths) + 1):
        current = advance(current)
        if trace:
            print(n, len(current), flush=True)
        if n in lengths:
            score = sum(m * sum(w for _, w in v) for (_, v), m in current.items())
            answers[n] = Fraction(score, len(STARTS) * DEN**n)
    return answers


def results():
    bounds = json.loads((ROOT / "bounds.json").read_text(encoding="utf8"))
    small = json.loads((ROOT / "small.json").read_text(encoding="utf8"))
    reverse = evaluate(N_VALUES)
    rows = []
    for entry in bounds:
        n = entry["n"]
        v = reverse[n]
        assert v <= Fraction(entry["inventory_upper"]["exact"])
        if n <= len(small) and "best_fixed" in small[n - 1]:
            assert v == Fraction(small[n - 1]["best_fixed"]["exact"])
        rows.append(dict(n=n, reverse=display(v)))
    return rows


if __name__ == "__main__":
    assert __debug__
    rows = results()
    for row in rows:
        print(row["n"], row["reverse"]["decimal"])
    output("reverse.json", rows)
