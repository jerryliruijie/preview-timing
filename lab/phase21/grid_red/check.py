"""Recompute the delayed-preview grid optima without importing the solvers."""
from collections import defaultdict
from fractions import Fraction
from functools import cache
import json
from math import gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLOCKS = dict(immediate=(3, 11, 19, 23, 31, 39),
              deferred=(4, 12, 19, 24, 32, 39))
AXIS = dict(R="H", L="H", U="V", D="V", S="S")


def moves(cell):
    x, y = divmod(cell, 5)
    choices = {"S": cell}
    if x > 0:
        choices["L"] = cell - 5
    if x < 4:
        choices["R"] = cell + 5
    if y > 0:
        choices["U"] = cell - 1
    if y < 4:
        choices["D"] = cell + 1
    return tuple((a, q, 60 // len(choices)) for a, q in choices.items())


TRANS = [moves(p) for p in range(25)]


def forward(clock, delay, n):
    """Propagate compatible prefixes with a FIFO of undisclosed previews."""
    @cache
    def value(i, support):
        if i == n:
            best = {}
            for _, pending, _, weight in support:
                best[pending] = max(best.get(pending, 0), weight)
            return sum(best.values())

        # Group by the preview just revealed at tick 4*i, before any choice.
        groups = defaultdict(list)
        for p, pending, held, weight in support:
            for a, q, factor in TRANS[p]:
                queue = pending + AXIS[a]
                if len(queue) > delay:
                    visible, queue = queue[0], queue[1:]
                else:
                    visible = ""
                groups[visible].append((q, queue, held + a, weight * factor))

        def act(worlds, pick):
            # An arrival-time read leaves the other image in the slot.
            # Otherwise pick the survivor now. A later read empties the slot.
            now = 4 * i in clock
            later = 4 * i + 3 in clock
            reports = defaultdict(dict)
            for q, queue, pool, weight in worlds:
                answer = pool[pick] if (now or later) else ""
                if now:
                    slot = pool[:pick] + pool[pick + 1:]
                elif later:
                    slot = ""
                else:
                    slot = pool[pick]
                key = q, queue, slot
                dest = reports[answer]
                dest[key] = max(weight, dest.get(key, 0))
            result = 0
            for dest in reports.values():
                scale = gcd(*dest.values())
                vector = tuple(sorted((*k, w // scale) for k, w in dest.items()))
                result += scale * value(i + 1, vector)
            return result

        return sum(max(act(worlds, j) for j in range(len(worlds[0][2])))
                   for worlds in groups.values())

    return value


def orbits():
    groups = defaultdict(list)
    for p in range(25):
        x, y = divmod(p, 5)
        groups[tuple(sorted((abs(x - 2), abs(y - 2))))].append(p)
    return {group[0]: len(group) for group in groups.values()}


def enumerate_worlds(p, n):
    """List whole words without discarding even dominated prefixes."""
    worlds = [("", "", 1, p)]
    for _ in range(n):
        worlds = [(word + a, labels + AXIS[a], w * f, q)
                  for word, labels, w, cell in worlds
                  for a, q, f in TRANS[cell]]
    assert sum(row[2] for row in worlds) == 60 ** n
    return worlds


def history_tree(worlds, clock, delay, n):
    """Literal tick-by-tick information sets. Every child keeps full worlds."""
    def split(rows, field, pos):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field][pos]].append(row)
        return groups.values()

    def visit(t, held, rows):
        if t == 4 * n:
            # All previews are now available, including those on lost images.
            guesses = {}
            for _, labels, w, _ in rows:
                guesses[labels] = max(guesses.get(labels, 0), w)
            return sum(guesses.values())
        if t % 4 == 0:
            held += (t // 4,)
            j = t // 4 - delay
            if j >= 0:
                return sum(decide(t, held, group) for group in split(rows, 1, j))
        return decide(t, held, rows)

    def decide(t, pool, rows):
        if t in clock:
            return max(sum(visit(t + 1, tuple(k for k in pool if k != j), group)
                           for group in split(rows, 0, j)) for j in pool)
        if len(pool) > 1:
            return max(visit(t + 1, (j,), rows) for j in pool)
        return visit(t + 1, pool, rows)

    return visit(0, (), worlds)


def test_short():
    n = 5
    all_words = [enumerate_worlds(p, n) for p in range(25)]
    for name, clock in CLOCKS.items():
        for d in range(n + 1):
            solve = forward(clock, d, n)
            total = 0
            for p, worlds in enumerate(all_words):
                mass = history_tree(worlds, clock, d, n)
                assert solve(0, ((p, "", "", 1),)) == mass, (name, d, p)
                total += mass
            solve.cache_clear()
            print("PASS 5", name, d, Fraction(total, 25 * 60 ** n), flush=True)


def check_tables(reference):
    grid = json.loads((ROOT / "grid.json").read_text(encoding="utf8"))
    for name in CLOCKS:
        data = reference[name]
        rows = data["rows"]
        assert [(p, k, v[-1], v[0]) for p, k, v in rows] == [
            (p, k, late, early) for p, k, late, priority, early in grid[name]["rows"]]
        for p, k, values in rows:
            assert len(values) == 11
            assert all(x >= y for x, y in zip(values, values[1:]))
        for d in range(11):
            rate = Fraction(sum(k * v[d] for p, k, v in rows), 25 * 60 ** 10)
            assert str(rate) == data["exact"][d] and float(rate) == data["rates"][d]
        for j, column in enumerate(("late", "priority", "axis"), start=2):
            rate = Fraction(sum(row[1] * row[j] for row in grid[name]["rows"]),
                            25 * 60 ** 10)
            assert {"exact": str(rate), "rate": float(rate)} == grid[name]["rates"][column]
    print("PASS endpoint, monotonicity and arithmetic checks", flush=True)


def main():
    reference = json.loads((ROOT / "delays.json").read_text(encoding="utf8"))
    check_tables(reference)
    test_short()
    for name, clock in CLOCKS.items():
        data = reference[name]
        assert orbits() == {p: k for p, k, _ in data["rows"]}
        for d in (0, 1, 2):
            solve = forward(clock, d, 10)
            total = 0
            for p, count, expected in data["rows"]:
                mass = solve(0, ((p, "", "", 1),))
                assert mass == expected[d], (name, p, d, mass, expected[d])
                total += count * mass
            rate = Fraction(total, 25 * 60 ** 10)
            assert str(rate) == data["exact"][d]
            print("PASS 10", name, d, rate, float(rate), flush=True)
            solve.cache_clear()


if __name__ == "__main__":
    assert __debug__
    main()
