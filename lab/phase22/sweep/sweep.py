"""All positive compositions of ten into six blocks, one terminal read apiece.

Run python -s -B -X utf8 lab/phase22/sweep/sweep.py [--workers 2] [--write].
Default mode recomputes from the legal path prior, then checks both JSON files.
"""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
import sys

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parents[1] / "phase21"
sys.path.insert(0, str(PREV / "follow"))
from spacing import lut, np, words

CLOCKS = {
    "".join(str(b - a) for a, b in zip((0,) + cuts, cuts + (10,))): cuts + (10,)
    for cuts in combinations(range(1, 10), 5)
}
MASS = 60**10
DEN = 25 * MASS


def merge_sign(u, axis):
    """Sum over exact labels consistent with each of three known previews."""
    a = np.moveaxis(u, axis, 0)
    return np.stack((a[0] + a[2], a[1] + a[3], a[4]), axis=axis)


def solve(row):
    start, _, check = row
    xl, xr, weight = words(start)
    answers = {s: [] for s in CLOCKS}
    leaves = {}
    # Every six-element set is possible. The last read is always its largest
    # element. Form the maximum over words BEFORE summing the two possible signs
    # for a last read of a move. There are no subsequent decisions. All other
    # precise labels stay separate until the corresponding earlier decision.
    for J in combinations(range(10), 6):
        a, b = lut(J)
        v = np.zeros(5**6 * 81, np.int64)
        np.maximum.at(v, a[xl] + b[xr], weight)
        u = merge_sign(v.reshape((5,) * 6 + (3,) * 4), 5)
        perm = J + tuple(i for i in range(10) if i not in J)
        leaves[J] = u.transpose(np.argsort(perm))
    del xl, xr, weight, u, v
    print("Tables", start, flush=True)

    for delay in range(11):
        # Newly unavailable previews are summed out AFTER decoding. The last
        # read also loses its preview here when it was not known before acting.
        if delay:
            omit = 10 - delay
            for J, leaf in leaves.items():
                if omit not in J[:-1]:
                    leaves[J] = leaf.sum(axis=omit)
            del leaf

        def axes(t, I):
            return tuple(i for i in range(t) if i in I or i < t - delay)

        # Two clocks with the same future deadlines and physical state have
        # the same continuation tensor. Bound the cache, especially at d=0.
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

        for s, clock in CLOCKS.items():
            value = int(backward(0, None, (), clock))
            assert 0 < value <= (answers[s][-1] if delay else MASS)
            answers[s].append(value)
        backward.cache_clear()
        assert answers["122122"][-1] == check[delay]
    print("Checked", start, flush=True)
    return answers


def assemble(rows, values):
    assert len(CLOCKS) == 126 and len(rows) == len(values) == 6
    assert [(p, n) for p, n, _ in rows] == [(0, 4), (1, 8), (2, 4), (6, 4), (7, 4), (12, 1)]
    curves = {}
    for s in CLOCKS:
        # The full denominator exceeds int64. Weight using Python integers.
        masses = [sum(row[1] * value[s][d] for row, value in zip(rows, values)) for d in range(11)]
        curves[s] = [str(Fraction(m, DEN)) for m in masses]
    old = json.loads((PREV / "follow/spacing.json").read_text("utf8"))
    assert set(old) == {"122122", "131131", "511111", "111115"}
    assert all(curves[s] == curve for s, curve in old.items())
    starts = {str(row[0]): value for row, value in zip(rows, values)}
    return {"curves.json": curves, "starts.json": starts}


def main():
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = json.loads((PREV / "delays.json").read_text("utf8"))["immediate"]["rows"]
    if args.workers == 1:
        values = list(map(solve, rows))
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            values = list(pool.map(solve, rows))
    for name, obj in assemble(rows, values).items():
        dest = ROOT / name
        if args.write:
            dest.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf8")
        else:
            assert json.loads(dest.read_text("utf8")) == obj
    print("PASS. 126 clocks x 11 delays x 6 start orbits. All four reference curves matched.")


if __name__ == "__main__":
    main()
