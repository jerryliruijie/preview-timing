"""Exact terminal-read sweeps on ten frames for B=2,3,4,5.

Run python -s -B -X utf8 lab/phase22/stress/stress.py [--workers 2] [--write].
By default recompute and verify curves.json. Four B=6 controls are always
checked against the original per-start masses and weighted curves.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
SWEEP = ROOT.parent / "sweep"
sys.path.insert(0, str(SWEEP))
from sweep import CLOCKS, DEN, MASS, PREV, merge_sign, np, words


def clocks(budget):
    return {
        "".join(str(b - a) for a, b in zip((0,) + cuts, cuts + (10,))): cuts + (10,)
        for cuts in combinations(range(1, 10), budget - 1)
    }


GROUPS = {b: clocks(b) for b in range(2, 6)}
CONTROLS = {s: CLOCKS[s] for s in ("122122", "131131", "511111", "111115")}


def lut(indices):
    """Index the tensor by precise answers first, then remaining previews."""
    positions = indices + tuple(i for i in range(10) if i not in indices)
    half = np.arange(5**5, dtype=np.int32)
    lookup = np.zeros((2, len(half)), dtype=np.int32)
    preview = np.array([0, 1, 0, 1, 2], dtype=np.int32)
    for k, i in enumerate(positions):
        digit = half // (5 ** (4 - i % 5)) % 5
        exact = k < len(indices)
        lookup *= 5 if exact else 3
        lookup[i // 5] += digit if exact else preview[digit]
    return lookup


def solve_group(paths, budget, schedules):
    xl, xr, weight = paths
    answers = {s: [] for s in schedules}
    # The union is all B-subsets for a full sweep. Restrict it to reachable
    # sets for the four control clocks, which share the same recursion.
    sets = set()
    for ends in schedules.values():
        blocks = [range(a, b) for a, b in zip((0,) + ends[:-1], ends)]
        sets.update(product(*blocks))
    shape = (5,) * budget + (3,) * (10 - budget)
    leaves = {}
    for J in sorted(sets):
        a, b = lut(J)
        v = np.zeros(5**budget * 3**(10 - budget), np.int64)
        np.maximum.at(v, a[xl] + b[xr], weight)
        # The final precise answer admits no further decisions. Merge its
        # signs only after selecting the maximum word for each observation.
        u = merge_sign(v.reshape(shape), budget - 1)
        perm = J + tuple(i for i in range(10) if i not in J)
        leaves[J] = u.transpose(np.argsort(perm))
    del u, v

    for delay in range(11):
        if delay:
            # Remove a preview axis in descending order of physical time.
            # Earlier precise reads stay separate until their read decision.
            omit = 10 - delay
            for J, leaf in leaves.items():
                if omit not in J[:-1]:
                    leaves[J] = leaf.sum(axis=omit)
            del leaf

        def axes(t, I):
            return tuple(i for i in range(t) if i in I or i < t - delay)

        @lru_cache(maxsize=160)
        def backward(t, held, I, deadlines):
            def action(j):
                if deadlines[0] != t + 1:
                    return backward(t + 1, j, I, deadlines)
                J = I + (j,)
                if t == 9:
                    return leaves[J]
                u = backward(t + 1, None, J, deadlines[1:])
                k = axes(t + 1, J).index(j)
                return merge_sign(u, k) if j <= t - delay else u.sum(axis=k)

            best = action(t)
            if held is not None:
                best = np.maximum(best, action(held))
            if t >= delay and t - delay not in I:
                best = best.sum(axis=axes(t + 1, I).index(t - delay))
            return best

        for s, ends in schedules.items():
            value = int(backward(0, None, (), ends))
            assert 0 < value <= (answers[s][-1] if delay else MASS)
            answers[s].append(value)
        backward.cache_clear()
    return answers


def solve(row):
    start, _, check = row
    since = perf_counter()
    paths = words(start)
    values = solve_group(paths, 6, CONTROLS)
    reference = json.loads((SWEEP / "starts.json").read_text("utf8"))[str(start)]
    assert values["122122"] == check
    assert all(values[s] == reference[s] for s in CONTROLS)
    print(f"Start {start}: B=6 controls passed ({perf_counter()-since:.1f}s)", flush=True)
    for budget, schedules in GROUPS.items():
        values.update(solve_group(paths, budget, schedules))
        print(f"Start {start}: B={budget} done ({perf_counter()-since:.1f}s)", flush=True)
    return values


def main():
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = json.loads((PREV / "delays.json").read_text("utf8"))["immediate"]["rows"]
    assert [(p, n) for p, n, _ in rows] == [(0, 4), (1, 8), (2, 4), (6, 4), (7, 4), (12, 1)]
    assert [len(group) for group in GROUPS.values()] == [9, 36, 84, 126]
    if args.workers == 1:
        values = list(map(solve, rows))
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            values = list(pool.map(solve, rows))

    def curve(s):
        # Python integers keep the full weighted denominator above int64.
        masses = [sum(row[1] * v[s][d] for row, v in zip(rows, values)) for d in range(11)]
        return [str(Fraction(m, DEN)) for m in masses]

    reference = json.loads((SWEEP / "curves.json").read_text("utf8"))
    assert all(curve(s) == reference[s] for s in CONTROLS)
    curves = {s: curve(s) for group in GROUPS.values() for s in group}
    dest = ROOT / "curves.json"
    if args.write:
        dest.write_text(json.dumps(curves, indent=1) + "\n", encoding="utf8")
    else:
        assert json.loads(dest.read_text("utf8")) == curves
    print("PASS. 255 clocks x 11 delays x 6 start orbits, four B=6 controls matched.")


if __name__ == "__main__":
    main()
