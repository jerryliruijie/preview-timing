"""Independent exhaustive check, then optimal query orders for small n.

Word generation and reporting here use neither the bounds DP nor the
prefix-vector DP. Only the JSON I/O helpers are shared.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from fractions import Fraction
from itertools import permutations, product
from math import factorial
import json

from bounds import ROOT, display, output


STEPS = (1, 1j, -1, -1j, 0)
POINTS = list(product(range(5), repeat=2))
MAX_BRUTE = 8
MAX_OPT = 6


def words(start, n):
    scale = 60**n

    def visit(p, prefix, denominator):
        if len(prefix) == n:
            yield prefix, scale // denominator
            return
        options = [(j, p + d) for j, d in enumerate(STEPS)
                   if 0 <= (p + d).real < 5 and 0 <= (p + d).imag < 5]
        for symbol, q in options:
            yield from visit(q, prefix + (symbol,), denominator * len(options))

    yield from visit(complex(*start), (), 1)


def transcript(word, order):
    observed = set()
    result = []
    for j in order:
        symbol = word[j]
        result.append(-1 if symbol in observed else symbol)
        observed.add(symbol)
    return tuple(result)


def direct(prior, order):
    scores = {}
    for w, v in prior:
        reports = transcript(w, order)
        scores[reports] = max(scores.get(reports, 0), v)
    return sum(scores.values())


def optimize(prior, n):
    """At each state return the adaptive optimum and every static score.

    The static score tuple follows itertools.permutations(remaining) order.
    Reports fix the candidate set. A subset of unread indices and the set
    of previously identified symbols suffice to continue.
    """
    @lru_cache(maxsize=30000)
    def solve(remaining, candidates, seen):
        m = len(remaining)
        if not m or len(candidates) == 1 or seen == 31:
            v = max(prior[j][1] for j in candidates)
            return v, (v,) * factorial(m)
        adaptive = 0
        static = []
        for pos, index in enumerate(remaining):
            tail = remaining[:pos] + remaining[pos + 1:]
            groups = defaultdict(list)
            for j in candidates:
                bit = 1 << prior[j][0][index]
                groups[0 if seen & bit else bit].append(j)
            score = 0
            fixed = [0] * factorial(m - 1)
            for report, indices in groups.items():
                value, suborders = solve(tail, tuple(indices), seen | report)
                score += value
                for k, subtotal in enumerate(suborders):
                    fixed[k] += subtotal
            adaptive = max(adaptive, score)
            static.extend(fixed)
        return adaptive, tuple(static)

    optimum, static = solve(tuple(range(n)), tuple(range(len(prior))), 0)
    solve.cache_clear()
    assert len(static) == factorial(n) and optimum >= max(static)
    return optimum, static


def representative(start):
    x, y = start
    return tuple(sorted((min(x, 4 - x), min(y, 4 - y))))


def one_length(n, bounds, orders):
    seq = tuple(range(n))
    pair = tuple(i ^ 1 if i ^ 1 < n else i for i in seq)
    scale = 25 * 60**n
    count = chronological = reversed_pairs = 0
    adaptive = by_start = 0
    fixed = [0] * factorial(n) if n <= MAX_OPT else []
    representatives = Counter(map(representative, POINTS))
    details = []
    for p in POINTS:
        prior = list(words(p, n))
        count += len(prior)
        assert sum(v for _, v in prior) == 60**n
        v1, v2 = direct(prior, seq), direct(prior, pair)
        chronological += v1
        reversed_pairs += v2
        if n > MAX_OPT or p not in representatives:
            continue
        mult = representatives[p]
        opt, scores = optimize(prior, n)
        all_orders = tuple(permutations(seq))
        assert scores[0] == v1 and scores[all_orders.index(pair)] == v2
        if n <= 5:
            # Direct scoring of every static order, independent of tree DP.
            assert tuple(direct(prior, order) for order in all_orders) == scores
        for j, value in enumerate(scores):
            fixed[j] += mult * value
        adaptive += mult * opt
        by_start += mult * max(scores)
        details.append(dict(start=p, multiplicity=mult, adaptive_score_over_60_pow_n=opt,
                            best_fixed_score_over_60_pow_n=max(scores)))
    assert count == bounds["start_word_pairs"]
    assert Fraction(chronological, scale) == Fraction(orders["chronological"]["exact"])
    assert Fraction(reversed_pairs, scale) == Fraction(orders["adjacent_reversed"]["exact"])
    row = dict(n=n, start_word_pairs=count,
               chronological=display(Fraction(chronological, scale)),
               adjacent_reversed=display(Fraction(reversed_pairs, scale)))
    if fixed:
        assert max(chronological, reversed_pairs) <= max(fixed) <= by_start <= adaptive
        assert Fraction(adaptive, scale) <= Fraction(bounds["inventory_upper"]["exact"])
        row.update(best_fixed=display(Fraction(max(fixed), scale)),
                   best_orders_one_based=[tuple(k + 1 for k in order)
                                          for order, score in zip(permutations(seq), fixed, strict=True)
                                          if score == max(fixed)],
                   best_fixed_by_start=display(Fraction(by_start, scale)),
                   adaptive=display(Fraction(adaptive, scale)),
                   adaptive_minus_best_by_start=display(Fraction(adaptive - by_start, scale)),
                   representatives=details)
    if n == 3:
        assert Fraction(chronological, scale) == Fraction(49453, 56250)
        assert Fraction(adaptive, scale) == Fraction(max(fixed), scale) == Fraction(33587, 37500)
    return row


def results():
    bounds = json.loads((ROOT / "bounds.json").read_text(encoding="utf8"))
    orders = json.loads((ROOT / "orders.json").read_text(encoding="utf8"))
    rows = []
    for n in range(1, MAX_BRUTE + 1):
        assert bounds[n - 1]["n"] == orders[n - 1]["n"] == n
        row = one_length(n, bounds[n - 1], orders[n - 1])
        rows.append(row)
        print(n, row["start_word_pairs"], row["chronological"]["decimal"],
              *[row[key]["decimal"] for key in ("best_fixed", "best_fixed_by_start", "adaptive")
                if key in row], flush=True)
    return rows


if __name__ == "__main__":
    assert __debug__
    output("small.json", results())
