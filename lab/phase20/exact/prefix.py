"""Tighten list bounds by optimizing the first two reads before relaxation.

For a fixed first index, the second index may depend on that first symbol.
Only ten-frame no-preview scenarios are added. All-n bounds remain valid
independently of this refinement.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from math import comb, factorial, perm
import json

from bounds import DEN, NEXT, ORBITS, Q, STARTS, WEIGHT, display, histograms, leaf_count, output, ROOT, top


def continuation(reads, seen):
    return sum(perm(Q - seen, u) * comb(reads, u)
               for u in range(min(Q - seen, reads) + 1))


def joint_hist(start, n, first, second):
    dp = {(start, 1, 0, -1, -1): 1}
    for t in range(n):
        nxt = defaultdict(int)
        for (p, value, mask, a, b), count in dp.items():
            scaled = value * WEIGHT[p]
            for symbol, q in NEXT[p]:
                u = symbol if t == first else a
                v = symbol if t == second else b
                nxt[q, scaled, mask | (1 << symbol), u, v] += count
        dp = nxt
    by_pair = defaultdict(Counter)
    by_set = defaultdict(Counter)
    for (_, value, mask, a, b), count in dp.items():
        by_pair[a, b][value] += count
        by_set[a, b, mask][value] += count
    return by_pair, by_set


def per_start(start, n, budget):
    # axis 0 = fresh / n reads, 1 = fresh / budget, 2 = complete / budget
    after_first = [[[0] * Q for _ in range(n)] for _ in range(3)]
    inv = next(histograms(start, (n,)))[1]
    pooled = sum(inv.values(), Counter())
    for i, j in combinations(range(n), 2):
        by_pair, by_set = joint_hist(start, n, i, j)
        assert sum(by_pair.values(), Counter()) == pooled
        pair_values = defaultdict(int)
        for (a, b, mask), hist in by_set.items():
            missing = mask.bit_count() - len({a, b})
            cap = factorial(missing) * comb(n - 2, missing)
            pair_values[a, b] += top(hist, cap)
        # Both read orders are possible. In each case the second symbol is
        # known, even when it is suppressed, since only one was seen so far.
        for first, rev in ((i, False), (j, True)):
            conditional = [[0] * Q for _ in range(3)]
            for (a, b), hist in by_pair.items():
                symbol = b if rev else a
                conditional[0][symbol] += pair_values[a, b]
                conditional[1][symbol] += top(hist, continuation(budget - 2, len({a, b})))
                conditional[2][symbol] += top(hist, Q**(budget - 2))
            for setting, values in enumerate(conditional):
                incumbent = after_first[setting][first]
                for label, value in enumerate(values):
                    incumbent[label] = max(incumbent[label], value)
    full_n, fresh_short, all_short = (max(map(sum, scores)) for scores in after_first)
    return dict(fresh_n_prefix=full_n,
                fresh_budget_pooled=top(pooled, leaf_count(budget)),
                fresh_budget_prefix=fresh_short,
                full_budget_pooled=top(pooled, Q**budget),
                full_budget_prefix=all_short)


def evaluate(n, budget):
    assert 2 <= budget <= n
    assert sum(continuation(budget - 2, len({a, b})) for a in range(Q) for b in range(Q)) == leaf_count(budget)
    rows = {s: per_start(s, n, budget) for s in ORBITS}
    total = {k: Fraction(sum(ORBITS[p] * v[k] for p, v in rows.items()), len(STARTS) * DEN**n)
             for k in rows[0]}
    assert total["fresh_budget_prefix"] <= total["fresh_budget_pooled"]
    assert total["full_budget_prefix"] <= total["full_budget_pooled"]
    assert total["fresh_budget_prefix"] <= total["full_budget_prefix"]
    return total


def results():
    simple = json.loads((ROOT / "bounds.json").read_text(encoding="utf8"))
    small = json.loads((ROOT / "small.json").read_text(encoding="utf8"))
    feasible = json.loads((ROOT / "reverse.json").read_text(encoding="utf8"))
    data = []
    for n, budget in [(3, 3), (4, 4), (5, 5), (6, 6), (10, 6)]:
        values = evaluate(n, budget)
        lower = small[n - 1]["adaptive"] if n <= 6 else feasible[n - 1]["reverse"]
        assert (Fraction(lower["exact"]) <= values["fresh_n_prefix"]
                <= Fraction(simple[n - 1]["inventory_upper"]["exact"]))
        if n == 3:
            assert values["fresh_n_prefix"] == Fraction(33587, 37500)
        print(n, budget, {key: float(v) for key, v in values.items()}, flush=True)
        data.append(dict(n=n, budget=budget, **{k: display(v) for k, v in values.items()}))
    return data


if __name__ == "__main__":
    assert __debug__
    output("prefix.json", results())
