"""Rebuild the exact results. Check the stored values without modifying them."""
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path

from lag import OnlineCache, boundaries, histogram, minimum_cache, success


def bellman(n, m, k, d):
    """Enumerate all preview histories and *all* feasible survivor subsets.

    At every action maximize each coordinate separately. This permits distinct
    optimal policies for each threshold, read budget and alphabet size.
    There is no age rule or state compression by number of active frames.
    """
    root = [sum(1 << i for i in subset) for subset in combinations(range(n), m)]
    histories = [defaultdict(list) for _ in range(n + 1)]
    for t, layer in enumerate(histories):
        visible = (1 << max(0, t - d)) - 1
        for mask in root:
            layer[mask & visible].append(mask)
    next_previews = [defaultdict(list) for _ in range(n)]
    for t, layer in enumerate(next_previews):
        visible = (1 << max(0, t - d)) - 1
        for p in histories[t + 1]:
            layer[p & visible].append(p)

    def terminal(x):
        return (*(int(x >= i) for i in range(1, k + 1)),
                *(q ** min(x, b) for q in (2, 5) for b in range(k + 1)))

    rewards = [terminal(x) for x in range(k + 1)]

    @lru_cache(None)
    def survivors(candidates):
        options = []
        subset = candidates
        while subset:
            if subset.bit_count() <= k:
                options.append(subset)
            subset = (subset - 1) & candidates
        return [*options, 0]

    @lru_cache(None)
    def solve(t, p, held):
        if t == n:
            return tuple(map(sum, zip(*(rewards[(mask & held).bit_count()]
                                        for mask in histories[t][p]))))
        choices = survivors(held | (1 << t))
        total = [0] * len(rewards[0])
        for preview in next_previews[t][p]:
            alternatives = [solve(t + 1, preview, keep) for keep in choices]
            for j, column in enumerate(zip(*alternatives)):
                total[j] += max(column)
        return tuple(total)

    optimum = solve(0, 0, 0)
    states = solve.cache_info().currsize
    solve.cache_clear()
    survivors.cache_clear()
    return optimum, states


def check_bellman(max_n):
    cases = states = coordinates = 0
    for n in range(max_n + 1):
        for m in range(n + 1):
            for k in range(n + 1):
                for d in range(n + 2):
                    optimum, size = bellman(n, m, k, d)
                    hist = histogram(n, m, k, d)
                    expected = [sum(hist[i:]) for i in range(1, k + 1)]
                    for q in (2, 5):
                        for b in range(k + 1):
                            prob = success(n, m, k, b, d, q)
                            expected.append(prob * comb(n, m) * q ** m)
                    assert optimum == tuple(expected), (n, m, k, d, optimum, expected)
                    cases += 1
                    states += size
                    coordinates += len(optimum)
    return dict(max_n=max_n, instances=cases, states=states, reward_values=coordinates)


def explicit_columns(active, k, d, u):
    """Pathwise prediction, including identities. Uses either valid prefix cut."""
    if d == 0 or len(active) <= u:
        return active[:k]
    t = active[u - 1] if u else 0
    used = set()
    kept = list(active[:u])
    for i in active[u:]:
        offset = (i - t - 1) % d
        if offset < k - u and offset not in used:
            kept.append(i)
            used.add(offset)
    return tuple(kept)


def check_paths(max_n):
    paths = cases = 0
    for n in range(max_n + 1):
        for k in range(n + 1):
            for d in range(n + 2):
                by_m = [Counter() for _ in range(n + 1)]
                for mask in range(1 << n):
                    bits = tuple(mask >> i & 1 for i in range(n))
                    active = tuple(i + 1 for i, x in enumerate(bits) if x)
                    policy = OnlineCache(k, d)
                    held = ()
                    for t in range(n):
                        previous = held
                        held = policy.step(bits[t - d] if t >= d else None)
                        assert len(held) <= k and set(held) <= {*previous, t + 1}
                    hits = policy.finish(bits[max(0, n - d):], k)
                    assert hits == tuple(i for i in held if bits[i - 1])
                    for u in {max(0, k - d), min(k, max(0, k - d + 1))}:
                        assert hits == explicit_columns(active, k, d, u), (bits, k, d, u)
                    by_m[len(active)][len(hits)] += 1
                    paths += 1
                for m, counts in enumerate(by_m):
                    assert tuple(counts[i] for i in range(min(m, k) + 1)) == histogram(n, m, k, d)
                    cases += 1
    return dict(max_n=max_n, inventory_trajectories=paths, histograms=cases)


def check_boundary_rules(max_n):
    conditions = comparisons = 0
    for n in range(max_n + 1):
        for k in range(n + 1):
            for m in range(n + 1):
                rows = [histogram(n, m, k, d) for d in range(n + 3)]
                assert all(min(row) >= 0 and sum(row) == comb(n, m) for row in rows)
                late = tuple(comb(k, j) * comb(n - k, m - j)
                             for j in range(min(k, m) + 1))
                assert rows[n] == late
                values = [comb(n, m)] * len(rows)
                for b in range(min(k, m) + 1):
                    if b:
                        tails = [sum(row[b:]) for row in rows]
                        assert all(x >= y for x, y in zip(tails, tails[1:]))
                        values = [v + (1 << (b - 1)) * t for v, t in zip(values, tails)]
                        comparisons += len(rows) - 1
                    for d in range(n + 2):
                        expected = dict(at_ceiling=(values[d] == values[0]),
                                        above_fully_late=(values[d] > values[n]),
                                        drops_next=(values[d] > values[d + 1]))
                        assert boundaries(n, m, k, b, d) == expected, (n, m, k, b, d)
                        assert (minimum_cache(n, m, b, d) <= k) == expected["at_ceiling"]
                        conditions += 1
    return dict(max_n=max_n, delay_tail_comparisons=comparisons,
                boundary_triples=conditions)


def example(n, m, k, b, q):
    rows = []
    for d in range(n + 1):
        value = success(n, m, k, b, d, q)
        rows.append(dict(d=d, counts=histogram(n, m, k, d),
                         success=str(value), decimal=float(value),
                         **boundaries(n, m, k, b, d)))
    return dict(n=n, m=m, k=k, b=b, q=q, curves=rows)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so all assertions are checked.")
    results = dict(bellman=check_bellman(7), paths=check_paths(10),
                   boundaries=check_boundary_rules(24))
    print(json.dumps(results, indent=2))
    results["examples"] = [example(*args) for args in (
        (3, 1, 1, 1, 2), (6, 1, 1, 1, 2), (10, 4, 4, 3, 2),
        (10, 6, 6, 6, 2), (20, 8, 6, 5, 4))]
    # Compare without rewriting a tracked Windows snapshot on Linux or macOS.
    expected = Path(__file__).with_name("verified.json").read_text(encoding="utf-8")
    assert json.loads(expected) == json.loads(json.dumps(results)), "lag results changed"
    print("PASS terminal timing results")
