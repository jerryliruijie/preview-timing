"""Independent exact-integer cross-check for H/V/stay previews.

The read graph is built from sets of indistinguishable legal strings. It
depends on the number of moves, not their times. The two upper envelopes
reuse this graph but are maximized separately. No model code is imported.
"""
from functools import cache
from fractions import Fraction
from itertools import product
from time import perf_counter


@cache
def paths(start, moves):
    """One row per legal sign string. Record boundary visits including the end."""
    rows = []
    for seq in product((-1, 1), repeat=moves):
        x = start
        visits = [x in (0, 4)]
        for step in seq:
            x += step
            if x < 0 or x >= 5:
                break
            visits.append(x in (0, 4))
        else:
            rows.append((seq, tuple(visits)))
    return rows


@cache
def tree(start, moves):
    rows = paths(start, moves)
    positive = [sum(1 << i for i, (s, _) in enumerate(rows) if s[j] > 0)
                for j in range(moves)]
    # Postorder list. Terminal nodes store candidate IDs. Internal nodes
    # store every possible split into children, including the first read.
    nodes = []

    @cache
    def visit(candidates, seen):
        splits = set()
        if seen != 3:
            for plus in positive:
                yes = candidates & plus
                no = candidates ^ yes
                # A constant result carries no information. Skip this read
                # and locally suppress the same sign later if necessary.
                # Any informative test has therefore never been queried.
                if yes and no:
                    splits.add((visit(yes, seen | 1), visit(no, seen | 2)))
        ids = []
        if not splits:
            while candidates:
                i = candidates.bit_length() - 1
                ids.append(i)
                candidates ^= 1 << i
        nodes.append((tuple(splits), tuple(ids)))
        return len(nodes) - 1

    visit((1 << len(rows)) - 1, 0)
    visit.cache_clear()
    return nodes


def optimize(graph, weights):
    scores = []
    for splits, ids in graph:
        if splits:
            scores.append(max(scores[p] + scores[q] for p, q in splits))
        else:
            scores.append(max(weights[i] for i in ids))
    return scores[-1]


@cache
def evaluate(start, pattern):
    ticks = [i for i, moving in enumerate(pattern) if moving]
    durations = [b - a for a, b in zip([-1] + ticks, ticks + [len(pattern)-1])]
    moves = len(ticks)
    counts = [sum(dt for dt, edge in zip(durations, visits) if edge)
              for _, visits in paths(start, moves)]
    graph = tree(start, moves)
    return tuple(optimize(graph, [a**c * b**(len(pattern)-c) for c in counts])
                 for a, b in ((5, 4), (4, 3)))


def bound(n):
    totals = [[0] * 5 for _ in range(5)]
    for p in product("HVS", repeat=n):
        horizontal = tuple(d == "H" for d in p)
        vertical = tuple(d == "V" for d in p)
        cols = [evaluate(y, vertical) for y in range(5)]
        for x in range(5):
            a, b = evaluate(x, horizontal)
            for y, (c, d) in enumerate(cols):
                totals[x][y] += min(a * d, b * c)
    for x, y in product(range(5), repeat=2):
        assert totals[x][y] == totals[y][x] == totals[4-x][y] == totals[x][4-y]
    return totals


if __name__ == "__main__":
    begin = perf_counter()
    rows = bound(10)
    for row in rows:
        print(*row)
    rate = Fraction(sum(map(sum, rows)), 25 * 60**10)
    print(rate, float(rate))
    print("seconds", perf_counter()-begin)
