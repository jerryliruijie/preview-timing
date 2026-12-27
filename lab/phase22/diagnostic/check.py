"""Independent ten-frame checks, one descending clock per block multiset.

--write computes check.json without accessing the stress solver or its data.
Default mode recomputes, verifies check.json and compares every fraction to
stress/curves.json. --compare-only skips recomputation after a separate run.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import cache
from itertools import accumulate, combinations_with_replacement
import json
from math import prod
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CHECK = HERE / "check.json"
TARGET = HERE.parent / "stress" / "curves.json"
N = 10
MASS = 60 ** N
DELAYS = range(N + 1)
CLOCKS = {
    "".join(map(str, reversed(p))): tuple(reversed(p))
    for b in range(2, 6)
    for p in combinations_with_replacement(range(1, N), b)
    if sum(p) == N
}


def orbits():
    """Reflect the square across both midlines, then exchange its axes."""
    for x, y in np.ndindex(5, 5):
        i, j = sorted((min(x, 4 - x), min(y, 4 - y)))
        yield 5 * i + j


def paths(start):
    """All legal words, in base 5, with their integer probability masses."""
    edges = np.full((25, 5), -1, dtype=np.int32)
    for x, y in np.ndindex(5, 5):
        for k, (i, j) in enumerate(((x+1, y), (x, y+1), (x-1, y), (x, y-1), (x, y))):
            if 0 <= i < 5 and 0 <= j < 5:
                edges[5*x+y, k] = 5*i+j
    factor = 60 // np.count_nonzero(edges >= 0, axis=1)
    cells = np.array([start], np.int32)
    code = np.zeros(1, np.int32)
    weight = np.ones(1, np.int64)
    for _ in range(N):
        dest = edges[cells]
        parent, action = np.nonzero(dest >= 0)
        code = code[parent] * 5 + action.astype(np.int32)
        weight = (weight * factor[cells])[parent]
        cells = dest[parent, action]
    assert weight.sum() == MASS
    return (*np.divmod(code, 5**5), weight)


# Each half-word is a coordinate on a 5^5 grid. Both halves contribute to
# the flat index in a chronological observation tensor, with no reordering.
DIGITS = np.indices((5,) * 5, dtype=np.int32).reshape(5, -1)
PREVIEWS = np.array([0, 1, 0, 1, 2], np.int32)[DIGITS]


def lut(read):
    shape = tuple(5 if i in read else 3 for i in range(N))
    lookup = np.zeros((2, 5**5), np.int32)
    for i, size in enumerate(shape):
        labels = DIGITS if size == 5 else PREVIEWS
        lookup[i // 5] += labels[i % 5] * prod(shape[i + 1:])
    return shape, lookup


def clock_values(words, lengths):
    """Separate recursion for each clock and delay, as in phase21/follow."""
    left, right, weight = words
    ends = set(accumulate(lengths))

    @cache
    def terminal(read):
        shape, (a, b) = lut(read)
        value = np.zeros(shape, np.int64)
        # Select the most probable word before marginalizing any late data.
        np.maximum.at(value.reshape(-1), a[left] + b[right], weight)
        return value

    def run(delay):
        def visible(t, read):
            return tuple(i for i in range(t) if i in read or i + delay < t)

        @cache
        def step(t, held, read):
            if t == N:
                late = tuple(i for i in range(N) if i not in read and i + delay >= N)
                return terminal(read).sum(axis=late)

            options = []
            for j in ((t,) if held is None else (held, t)):
                if t + 1 in ends:
                    child = read + (j,)
                    v = step(t + 1, None, child)
                    axis = visible(t + 1, child).index(j)
                    if j + delay <= t:
                        # Coarsen the new exact answer to its already known axis.
                        v = np.add.reduceat(v.take([0, 2, 1, 3, 4], axis=axis),
                                            [0, 2, 4], axis=axis)
                    else:
                        v = v.sum(axis=axis)
                else:
                    v = step(t + 1, j, read)
                options.append(v)
            best = np.maximum.reduce(options)
            # The decision has already used this tick's fresh preview.
            if t >= delay and t - delay not in read:
                best = best.sum(axis=visible(t + 1, read).index(t - delay))
            return best

        answer = int(step(0, None, ()))
        step.cache_clear()
        return answer

    values = [run(d) for d in DELAYS]
    assert terminal.cache_info().currsize == prod(lengths)
    terminal.cache_clear()
    assert all(a >= b > 0 for a, b in zip([MASS] + values, values))
    return values


def solve(start):
    words = paths(start)
    data = {key: clock_values(words, lengths) for key, lengths in CLOCKS.items()}
    print(f"Start {start}: {len(words[2])} legal words, {len(data)} clocks", flush=True)
    return data


def compute(workers):
    starts = Counter(orbits())
    assert starts == {0: 4, 1: 8, 2: 4, 6: 4, 7: 4, 12: 1}
    if workers == 1:
        rows = list(map(solve, starts))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(solve, starts))
    # The common denominator and cross-orbit sum exceed signed 64-bit range.
    return {
        key: [str(Fraction(sum(n * row[key][d] for n, row in zip(starts.values(), rows)),
                           25 * MASS)) for d in DELAYS]
        for key in CLOCKS
    }


def compare(data):
    reference = json.loads(TARGET.read_text(encoding="utf8"))
    assert data.keys() == CLOCKS.keys()
    for key in CLOCKS:
        assert len(data[key]) == len(reference[key]) == len(DELAYS), key
        for d in DELAYS:
            ours, theirs = data[key][d], reference[key][d]
            assert ours == theirs, (key, d, ours, theirs)
    print("PASS. 29 clocks x 11 delays. All 319 exact fractions match stress/curves.json.")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    assert Counter(map(len, CLOCKS)) == {2: 5, 3: 8, 4: 9, 5: 7}
    if args.compare_only:
        compare(json.loads(CHECK.read_text(encoding="utf8")))
        return
    data = compute(args.workers)
    if args.write:
        with CHECK.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(data, indent=1) + "\n")
        print("Wrote 319 fractions from 1,914 conditional values to check.json.")
    else:
        assert data == json.loads(CHECK.read_text(encoding="utf8"))
        compare(data)


if __name__ == "__main__":
    main()
