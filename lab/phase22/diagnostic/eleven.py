"""Exact 5 x 5 path game for N=11, all four permutations of (3, 3, 3, 2).

Use --write for an independent first run. Default mode recomputes the values
and checks eleven.json. No inputs from earlier data files are needed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import cache
from itertools import accumulate, permutations, product
import json
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).with_suffix(".json")
N = 11
MASS = 60**N
STARTS = {0: 4, 1: 8, 2: 4, 6: 4, 7: 4, 12: 1}
CLOCKS = sorted(set(permutations((3, 3, 3, 2))))
DELAYS = range(N + 1)


def path_tensor(start):
    """Entry [a0,...,a10] is the mass of this word, zero for illegal moves."""
    edges = []
    for x, y in np.ndindex(5, 5):
        row = []
        for i, j in ((x+1, y), (x, y+1), (x-1, y), (x, y-1), (x, y)):
            row.append(5*i+j if 0 <= i < 5 and 0 <= j < 5 else None)
        edges.append(row)
    factors = [60 // (5 - row.count(None)) for row in edges]

    # Precompute conditional seven-command suffixes for all possible cells.
    suffix = np.ones(25, np.int64)
    for k in range(1, N - 4 + 1):
        values = np.zeros((25,) + (5,) * k, np.int64)
        for i, row in enumerate(edges):
            for j, child in enumerate(row):
                if child is not None:
                    values[i, j] = factors[i] * suffix[child]
        suffix = values
    assert np.all(suffix.reshape(25, -1).sum(axis=1) == 60**(N-4))

    words = np.zeros((5,) * N, np.int64)
    for prefix in np.ndindex((5,) * 4):
        cell, weight = start, 1
        for move in prefix:
            weight *= factors[cell]
            cell = edges[cell][move]
            if cell is None:
                break
        else:
            words[prefix] = weight * suffix[cell]
    # Even a two-command prefix has mass at most MASS / 9. Sum the
    # 25 prefix masses as Python integers because MASS exceeds uint64.
    assert sum(map(int, words.reshape(25, -1).sum(axis=1))) == MASS
    return words


def leaves(start):
    """Maximize over all hidden signs. Keep chronological axes throughout."""
    requests = {}
    for clock in CLOCKS:
        ends = tuple(accumulate(clock))
        for read in product(*(range(i, j) for i, j in zip((0,) + ends, ends))):
            branch = requests
            for i in range(N):
                if i not in read:
                    branch = branch.setdefault(i, {})
            branch[None] = read

    tables = {}

    def visit(v, node):
        for i, child in node.items():
            if i is None:
                tables[child] = v
                continue
            # Full labels are (+x,+y,-x,-y,stay). A preview hides the sign.
            src = np.moveaxis(v, i, 0)
            dst = np.empty(v.shape[:i] + (3,) + v.shape[i+1:], np.int64)
            out = np.moveaxis(dst, i, 0)
            np.maximum(src[0], src[2], out=out[0])
            np.maximum(src[1], src[3], out=out[1])
            out[2] = src[4]
            visit(dst, child)

    visit(path_tensor(start), requests)
    assert len(tables) == 108
    return tables


def optimum(tables, clock, delay):
    ends = set(accumulate(clock))

    def keys(t, read):
        return tuple(i for i in range(t) if i in read or i + delay < t)

    # Each fixed exact label or preview has conditional probability <= 1/2
    # at every cell. With >= 2 specified labels, all subtotals fit int64.
    # Promote before reducing to fewer than two labels.
    def marginal(v, axis):
        return v.sum(axis=axis, dtype=object if v.ndim <= 2 else np.int64)

    @cache
    def step(t, held, read):
        if t == N:
            late = tuple(i for i in range(N) if i not in read and i + delay >= N)
            return tables[read].sum(axis=late)  # all four exact labels remain

        choices = []
        for j in ((t,) if held is None else (held, t)):
            if t + 1 in ends:
                child = read + (j,)
                v = step(t + 1, None, child)
                axis = keys(t + 1, child).index(j)
                if j + delay <= t:
                    a = np.moveaxis(v, axis, 0)
                    v = np.stack((a[0] + a[2], a[1] + a[3], a[4]), axis=axis)
                else:
                    v = marginal(v, axis)
            else:
                v = step(t + 1, j, read)
            choices.append(v)
        # Force object comparisons for the last scalar and vector states.
        if len(keys(t + 1, read)) <= 1:
            best = np.maximum.reduce(choices, dtype=object)
        else:
            best = np.maximum.reduce(choices)
        if t >= delay and t - delay not in read:
            best = marginal(best, keys(t + 1, read).index(t - delay))
        return best

    answer = int(step(0, None, ()))
    step.cache_clear()
    return answer


def solve(start):
    tables = leaves(start)
    out = {}
    for clock in CLOCKS:
        row = [optimum(tables, clock, d) for d in DELAYS]
        assert all(a >= b > 0 for a, b in zip([MASS] + row, row))
        out["".join(map(str, clock))] = row
    print(f"Start {start} passed, 48 conditional values", flush=True)
    return out


def compute(workers):
    assert MASS // 4 <= np.iinfo(np.int64).max < MASS // 2
    if workers == 1:
        rows = list(map(solve, STARTS))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(solve, STARTS))
    curves = {}
    for key in rows[0]:
        y = [Fraction(sum(m * row[key][d] for m, row in zip(STARTS.values(), rows)),
                      sum(STARTS.values()) * MASS) for d in DELAYS]
        loss = [a-b for a, b in zip(y, y[1:])]
        peaks = [d+1 for d, v in enumerate(loss) if v == max(loss)]
        print(key, "peak endpoints", peaks, "losses (pp)",
              [round(100 * float(v), 6) for v in loss])
        curves[key] = list(map(str, y))
    return curves


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = compute(args.workers)
    if args.write:
        with OUTPUT.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(data, indent=1) + "\n")
        print("Wrote 48 exact fractions to eleven.json.")
    else:
        assert data == json.loads(OUTPUT.read_text(encoding="utf8"))
        print("PASS. All 48 exact fractions match eleven.json.")


if __name__ == "__main__":
    main()
