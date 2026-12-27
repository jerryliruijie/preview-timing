"""Finite-support list bounds for direction-only first reports.

Standalone standard-library implementation.  No game, saved seeds or RGB used.
All comparisons and probabilities are exact; decimal columns are for display.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb, factorial, perm
from pathlib import Path
import argparse
import json


ROOT = Path(__file__).resolve().parent
N_VALUES = (*range(1, 25), 32)
SIDE = 5
STEPS = ((1, 0), (0, 1), (-1, 0), (0, -1), (0, 0))
Q = len(STEPS)
DEN = 60  # Common denominator of 1/3, 1/4, 1/5.
STARTS = range(SIDE**2)


def moves(p):
    x, y = divmod(p, SIDE)
    for a, (dx, dy) in enumerate(STEPS):
        if 0 <= x + dx < SIDE and 0 <= y + dy < SIDE:
            yield a, (x + dx) * SIDE + y + dy


NEXT = tuple(tuple(moves(p)) for p in STARTS)
WEIGHT = tuple(DEN // len(nb) for nb in NEXT)


def orbit(p):
    # Square symmetry permutes direction labels, preserving the filter.
    x, y = divmod(p, SIDE)
    a, b = sorted((min(x, SIDE - 1 - x), min(y, SIDE - 1 - y)))
    return a * SIDE + b


ORBITS = Counter(map(orbit, STARTS))
assert set(WEIGHT) == {20, 15, 12} and len(ORBITS) == 6


def leaf_count(n, q=Q):
    if not n:
        return 1
    return sum(perm(q, k) * comb(n - 1, k - 1) for k in range(1, min(q, n) + 1))


def capacity(n, mask):
    k = mask.bit_count()
    return factorial(k) * comb(n - 1, k - 1) if 0 < k <= n else 0


def top(histogram, budget):
    result = 0
    for value, count in sorted(histogram.items(), reverse=True):
        taken = min(count, budget)
        result += taken * value
        budget -= taken
        if not budget:
            break
    return result


def histograms(start, lengths):
    """Group paths by endpoint, exact multiplier and direction inventory.

    At length t the multiplier is 20^a 15^b 12^c for departures from
    degree-3/4/5 states. Its denominator is always 60^t.
    """
    current = {(start, 1, 0): 1}
    for n in range(1, max(lengths) + 1):
        nxt = defaultdict(int)
        for (p, value, mask), count in current.items():
            new_value = value * WEIGHT[p]
            for symbol, dest in NEXT[p]:
                nxt[dest, new_value, mask | (1 << symbol)] += count
        current = nxt
        if n in lengths:
            inv = defaultdict(Counter)
            for (_, value, mask), count in current.items():
                inv[mask][value] += count
            yield n, inv


def summarize(n, inv):
    pooled = Counter()
    split = 0
    for mask, hist in inv.items():
        pooled.update(hist)
        split += top(hist, capacity(n, mask))
    assert sum(x * c for x, c in pooled.items()) == DEN**n
    unrestricted = top(pooled, leaf_count(n))
    peak = max(pooled)
    assert 0 < split <= unrestricted <= min(DEN**n, leaf_count(n) * peak)
    assert peak <= (DEN // 3)**n
    return dict(words=pooled.total(), max_weight=peak, pooled=unrestricted, by_inventory=split)


def display(value):
    return dict(exact=str(value), decimal=float(value))


def perimeter(n):
    if n < 17:
        return Fraction(0)
    return Fraction(8, 25) * comb(n - 13, 4) * Fraction(3, 4)**12 * Fraction(1, 3**n)


def results():
    rows = {n: {} for n in N_VALUES}
    for s in ORBITS:
        for n, inv in histograms(s, N_VALUES):
            rows[n][s] = summarize(n, inv)
    data = []
    for n, starts in rows.items():
        def total(name):
            return sum(ORBITS[p] * r[name] for p, r in starts.items())

        def prob(name):
            return Fraction(total(name), len(STARTS) * DEN**n)

        L = leaf_count(n)
        assert sum(capacity(n, m) for m in range(1, 1 << Q)) == L
        assert n != 3 or (L == 105 and total("words") == 1981 and starts[12]["words"] == 121)
        assert perimeter(n) <= prob("by_inventory") <= prob("pooled")
        data.append(dict(
            n=n, possible_transcripts=L, start_word_pairs=total("words"),
            elementary_upper=display(min(Fraction(1), Fraction(L, 3**n))),
            pooled_upper=display(prob("pooled")),
            inventory_upper=display(prob("by_inventory")),
            perimeter_lower=display(perimeter(n)),
            conditional_scores_over_60_pow_n=[
                dict(start=divmod(p, SIDE), multiplicity=ORBITS[p], **r)
                for p, r in starts.items()
            ],
        ))
    return data


def output(filename, data):
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="create a fresh file, otherwise compare")
    dest = ROOT / filename
    raw = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if parser.parse_args().write:
        with dest.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(raw)
    elif raw != dest.read_text(encoding="utf8"):
        raise ValueError(f"results differ from {dest.name}")
    print(f"PASS {dest.name}")


if __name__ == "__main__":
    assert __debug__
    rows = results()
    for row in rows:
        print(row["n"], row["possible_transcripts"], row["start_word_pairs"],
              row["pooled_upper"]["decimal"], row["inventory_upper"]["decimal"])
    output("bounds.json", rows)
