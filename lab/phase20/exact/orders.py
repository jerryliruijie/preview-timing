"""Exact whole-word MAP success by prefix maximization for two fixed orders.

Each history has a vector of maximum path weights, one entry per possible
endpoint. Identical normalized vectors with the same seen symbols can share
the continuation calculation. Their contribution still adds across histories.
"""
from collections import defaultdict
from functools import cache
from fractions import Fraction
from math import gcd
import json

from bounds import DEN, NEXT, N_VALUES, ORBITS, Q, ROOT, SIDE, STARTS, STEPS, WEIGHT, display, output


ALL = (1 << Q) - 1


def symmetries():
    # Choose a deterministic square symmetry for each inventory mask.
    # Different histories remain distinct contributions after relabeling.
    for swap in (False, True):
        for i in (1, -1):
            for j in (1, -1):
                def transform(x, y):
                    return (j*y, i*x) if swap else (i*x, j*y)

                def index(p):
                    x, y = divmod(p, SIDE)
                    c = SIDE // 2
                    u, v = transform(x - c, y - c)
                    return (u + c) * SIDE + v + c

                yield tuple(STEPS.index(transform(*a)) for a in STEPS), tuple(map(index, STARTS))


def canonical(mask):
    return min((sum(1 << b for a, b in enumerate(labels) if mask & (1 << a)), cells)
               for labels, cells in symmetries())


CANON = tuple(canonical(mask) for mask in range(ALL + 1))


@cache
def branches(width, seen, p):
    # Every two-step path is legal in chronological order, but the second
    # frame is decoded first within each pair.
    paths = [((a,), q, WEIGHT[p]) for a, q in NEXT[p]]
    if width == 2:
        paths = [((b, a), r, weight * WEIGHT[q]) for (a,), q, weight in paths
                 for b, r in NEXT[q]]
    grouped = defaultdict(dict)
    for labels, dest, weight in paths:
        updated = seen
        reports = []
        for a in labels:
            reports.append(0 if updated & (1 << a) else a + 1)
            updated |= 1 << a
        # The output includes the *ordered* tuple, including every zero.
        scores = grouped[updated, tuple(reports)]
        scores[dest] = max(scores.get(dest, 0), weight)
    return [(key, tuple(scores.items())) for key, scores in grouped.items()]


def advance(current, width):
    result = defaultdict(int)
    for (seen, vector), multiplier in current.items():
        children = defaultdict(dict)
        for p, weight in vector:
            for key, transitions in branches(width, seen, p):
                dest = children[key]
                for q, factor in transitions:
                    candidate = weight * factor
                    if candidate > dest.get(q, 0):
                        dest[q] = candidate
        for (updated, _), dest in children.items():
            common = gcd(*dest.values())
            mask, transform = CANON[updated]
            normalized = tuple(sorted((transform[p], w // common) for p, w in dest.items()))
            result[mask, normalized] += multiplier * common
    return result


@cache
def suffix(t, p):
    if not t:
        return 1
    return WEIGHT[p] * max(suffix(t - 1, q) for _, q in NEXT[p])


def partial_score(current):
    return sum(m * max(w for _, w in v) for (_, v), m in current.items())


def evaluate(width, lengths, trace=False):
    current = {(0, ((s, 1),)): count for s, count in ORBITS.items()}
    scores = dict.fromkeys(lengths, 0)
    for t in range(0, max(lengths) + 1, width):
        if t:
            current = advance(current, width)
        if trace:
            print("block", width, "t", t, "states", len(current), flush=True)
        # Once all directions have appeared, all remaining reports are
        # empty. The optimizer can use a single maximum-weight suffix.
        terminal = [key for key in current if key[0] == ALL]
        remaining = [n for n in lengths if n >= t]
        for key in terminal:
            multiplier = current.pop(key)
            vector = key[1]
            for n in remaining:
                scores[n] += multiplier * max(w * suffix(n - t, p) for p, w in vector)
        if t in lengths:
            scores[t] += partial_score(current)
        if width == 2 and t + 1 in lengths:
            scores[t + 1] += partial_score(advance(current, 1))
    return {n: Fraction(value, len(STARTS) * DEN**n) for n, value in scores.items()}


def results():
    upper = json.loads((ROOT / "bounds.json").read_text(encoding="utf8"))
    ordered = evaluate(1, N_VALUES)
    paired = evaluate(2, N_VALUES)
    assert ordered[3] == Fraction(49453, 56250)
    rows = []
    for entry in upper:
        n = entry["n"]
        assert 0 < min(ordered[n], paired[n]) <= max(ordered[n], paired[n]) <= Fraction(
            entry["inventory_upper"]["exact"])
        assert ordered[n] >= Fraction(entry["perimeter_lower"]["exact"])
        rows.append(dict(n=n, chronological=display(ordered[n]), adjacent_reversed=display(paired[n]),
                         pair_minus_chronological=display(paired[n] - ordered[n])))
    return rows


if __name__ == "__main__":
    assert __debug__
    rows = results()
    for row in rows:
        print(row["n"], row["chronological"]["decimal"], row["adjacent_reversed"]["decimal"])
    output("orders.json", rows)
