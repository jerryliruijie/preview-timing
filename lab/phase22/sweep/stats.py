"""Report exact loss and adjacent-swap diagnostics. Peak indices are right endpoints."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path
import sys

P = Path(__file__).resolve().parent
W = {"0": 4, "1": 8, "2": 4, "6": 4, "7": 4, "12": 1}
M = 60**10


def load(name):
    return json.loads((P / name).read_text("utf8"))


def losses(v):
    r = [a - b for a, b in zip(v, v[1:])]
    assert len(r) == 10 and min(r) >= 0 and max(r) > 0
    return r


def peaks(v):
    r = losses(v)
    return tuple(i + 1 for i, x in enumerate(r) if x == max(r))


def counts(schedules, data):
    c = Counter(",".join(map(str, peaks(data[s]))) for s in schedules)
    return dict(sorted(c.items()))


def extrema(pairs):
    values = list(pairs)
    return {key: [str(v), *where] for key, (v, *where) in
            (("min", min(values)), ("max", max(values)))}


def main():
    assert __debug__
    raw = load("starts.json")
    x = {s: list(map(F, v)) for s, v in load("curves.json").items()}
    clocks = {"".join(str(b - a) for a, b in zip((0,) + c, c + (10,)))
              for c in combinations(range(1, 10), 5)}
    assert set(x) == clocks and set(raw) == set(W)
    assert all(set(r) == clocks for r in raw.values())
    for s, v in x.items():
        assert v == [F(sum(w * raw[p][s][d] for p, w in W.items()), 25 * M)
                     for d in range(11)]
    delta = {s: losses(v) for s, v in x.items()}
    late = {s: v[int(max(s))] - v[-1] for s, v in x.items()}

    def report(group):
        return dict(n=len(group), peaks=counts(group, x),
                    peak_pp=extrema((100 * max(delta[s]), s) for s in group),
                    positive_tail=sum(late[s] > 0 for s in group))

    def group_by(key):
        return {k: report([s for s in x if key(s) == k]) for k in sorted(set(map(key, x)))}

    swaps = [(s, s[:i] + s[i:i+2][::-1] + s[i+2:])
             for s in x for i in range(5) if s[i] < s[i + 1]]
    assert len(swaps) == len(set(swaps)) == 200
    diffs = [(100 * (x[b][d] - x[a][d]), a, b, d) for a, b in swaps for d in range(11)]
    conditional = [(F(100 * (v[b][d] - v[a][d]), M), p, a, b, d)
                   for p, v in raw.items() for a, b in swaps for d in range(11)]
    best = []
    for d in range(11):
        ranking = sorted(((v[d], s) for s, v in x.items()), reverse=True)
        (u, s), (v, t) = ranking[:2]
        assert u > v
        best.append(dict(delay=d, best=s, success=str(u), runner_up=t, gap_pp=str(100*(u-v))))
    stats = dict(
        all=report(x),
        by_longest=group_by(max),
        by_multiset=group_by(lambda s: "".join(sorted(s, reverse=True))),
        ties={s: list(peaks(v)) for s, v in x.items() if len(peaks(v)) > 1},
        peak_equals_longest=sum(peaks(v) == (int(max(s)),) for s, v in x.items()),
        peak_gap_pp=extrema((100 * (max(r) - sorted(r)[-2]), s) for s, r in delta.items()),
        second_minus_first_pp=extrema((100 * (r[1] - r[0]), s) for s, r in delta.items()),
        strict_losses=[sum(r[d] > 0 for r in delta.values()) for d in range(10)],
        positive_tail_pp=extrema((100*t, s) for s, t in late.items() if t),
        tail_fraction=extrema((late[s]/(v[0]-v[-1]), s) for s, v in x.items()),
        peaks_by_start={p: counts(x, v) for p, v in raw.items()},
        all_starts_agree=sum(all(peaks(v[s]) == peaks(x[s]) for v in raw.values()) for s in x),
        swap_pairs=len(swaps), swap_tests=len(diffs), swap_gain_pp=extrema(diffs),
        positive_swaps=sum(d[0] > 0 for d in diffs),
        conditional_swap_gain_pp=extrema(conditional),
        conditional_negative_swaps=sum(d[0] < 0 for d in conditional),
        conditional_zero_swaps=sum(d[0] == 0 for d in conditional),
        best_by_delay=best)
    if "--write" in sys.argv:
        (P / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf8")
    else:
        assert stats == load("stats.json")
    print("PASS", stats["all"], "ties", len(stats["ties"]), "positive swaps", stats["positive_swaps"])


if __name__ == "__main__":
    main()
