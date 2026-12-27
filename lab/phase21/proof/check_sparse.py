"""Independent finite checks for full-report sparse strings. Standard library only."""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations, combinations_with_replacement, product
from math import comb
from pathlib import Path


@dataclass(frozen=True)
class Calendar:
    # Zero-based inclusive windows. The last tick has no use for a buffer.
    windows: tuple[tuple[int, int], ...]
    reads: tuple[int, ...]
    keep: tuple[int, ...]

    def __post_init__(self):
        assert self.windows and tuple(sorted(self.windows)) == self.windows
        assert len(self.reads) == len(self.keep)
        assert all(0 <= a <= d < len(self.reads) for a, d in self.windows)
        assert min(self.reads + self.keep) >= 0

    @property
    def n(self):
        return len(self.windows)

    @property
    def ordered(self):
        ends = [d for a, d in self.windows]
        return ends == sorted(ends)


def assignments(cal):
    """Offline oracle. Try every frame-to-tick assignment, including omissions."""
    reads = list(cal.reads)
    keep = list(cal.keep)
    feasible = set()
    count = 0

    def visit(i, mask):
        nonlocal count
        if i == cal.n:
            count += 1
            feasible.add(mask)
            return
        visit(i + 1, mask)
        arrival, deadline = cal.windows[i]
        for t in range(arrival, deadline + 1):
            if not reads[t] or 0 in keep[arrival:t]:
                continue
            reads[t] -= 1
            for s in range(arrival, t):
                keep[s] -= 1
            visit(i + 1, mask | (1 << i))
            reads[t] += 1
            for s in range(arrival, t):
                keep[s] += 1

    visit(0, 0)
    # Best feasible submask of each active mask, without any greedy choices.
    ranks = [0] * (1 << cal.n)
    for mask in range(1, len(ranks)):
        if mask in feasible:
            ranks[mask] = mask.bit_count()
        else:
            ranks[mask] = max(ranks[mask ^ (1 << i)] for i in range(cal.n)
                              if mask & (1 << i))
    return feasible, ranks, count


def greedy(cal, active, *, use_deadlines=True):
    """List distinct reads. A budget B takes the first B entries."""
    waiting = []
    chosen = []
    for t, (capacity, k) in enumerate(zip(cal.reads, cal.keep)):
        waiting = [i for i in waiting if cal.windows[i][1] >= t]
        waiting.extend(i for i, (a, d) in enumerate(cal.windows)
                       if a == t and active & (1 << i))
        if use_deadlines:
            waiting.sort(key=lambda i: (cal.windows[i][1], i))
        chosen.extend(waiting[:capacity])
        waiting = waiting[capacity:]
        if len(waiting) > k:
            waiting = waiting[len(waiting) - k:]
    return chosen


def cut_ranks(cal):
    """Enumerate cuts in a FIFO timeline with effective carry capacities."""
    assert cal.ordered
    nodes = []
    for t, (slots, k) in enumerate(zip(cal.reads, cal.keep)):
        arrivals = [(1 << i, d) for i, (a, d) in enumerate(cal.windows) if a == t]
        if not arrivals:
            arrivals = [(0, len(cal.reads) - 1)]
        # For ties, split the arrival batch in deadline order. The real
        # service and buffer apply only at its last virtual node.
        for bit, d in arrivals[:-1]:
            nodes.append((bit, 0, sum(cal.reads[t:d + 1])))
        bit, d = arrivals[-1]
        nodes.append((bit, slots, min(k, sum(cal.reads[t + 1:d + 1]))))
    cuts = {}
    for inside in range(1 << len(nodes)):
        external = 0
        paid = 0
        for t, (bit, slots, carry) in enumerate(nodes):
            if inside & (1 << t):
                paid += slots
                if not inside & (2 << t):
                    paid += carry
            else:
                external |= bit
        cuts[external] = min(paid, cuts.get(external, paid))
    return [min((mask & x).bit_count() + cost for x, cost in cuts.items())
            for mask in range(1 << cal.n)]


def verify_paths(cal, counts):
    feasible, ranks, num_assignments = assignments(cal)
    counts['calendars'] += 1
    counts['assignments'] += num_assignments
    counts['masks'] += len(ranks)
    if cal.ordered:
        assert ranks == cut_ranks(cal), cal
        counts['ordered_cut_masks'] += len(ranks)
    for mask, optimum in enumerate(ranks):
        seq = greedy(cal, mask)
        assert len(seq) == optimum, (cal, mask, optimum, seq)
        oldest = greedy(cal, mask, use_deadlines=False)
        if cal.ordered:
            assert seq == oldest, (cal, mask, seq, oldest)
        if len(oldest) < optimum:
            counts['arrival_order_losses'] += 1
        prefix = 0
        for b in range(cal.n + 1):
            if 0 < b <= len(seq):
                prefix |= 1 << seq[b - 1]
            assert prefix in feasible and prefix & mask == prefix
            assert prefix.bit_count() == min(b, optimum)
        counts['budget_mask_pairs'] += cal.n + 1

    # Check strictness without choosing a value for q. Each pointwise
    # inequality is in the exponent and all m-subsets have positive mass.
    live = sum(1 << i in feasible for i in range(cal.n))
    for b in range(cal.n + 1):
        r = min(b, ranks[-1])
        largest = [u for u in feasible if u.bit_count() == r]
        ref = min(largest)
        strict = set()
        for mask, optimum in enumerate(ranks):
            baseline = (ref & mask).bit_count()
            assert min(b, optimum) >= baseline
            if min(b, optimum) > baseline:
                strict.add(mask.bit_count())
        for m in range(cal.n + 1):
            predicted = (r > 0 and 0 < m < cal.n and
                         (live > r if cal.ordered or m < cal.n - 1
                          else len(largest) > 1))
            assert predicted == (m in strict), (cal, m, b, ref, largest, strict)
            counts['strictness_checks'] += 1
            if predicted:
                counts['strict_gaps'] += 1


def common(nmax):
    for n in range(1, nmax + 1):
        h = n + 1
        for ttl, k, clock in product(range(n + 1), sorted({0, 1, 2, n}),
                                     product(range(2), repeat=h)):
            windows = tuple((i, min(i + ttl, n)) for i in range(n))
            yield Calendar(windows, clock, (k,) * h)


def heterogeneous():
    for n in range(1, 5):
        h = n + 1
        for ends in product(*(range(i, h) for i in range(n))):
            windows = tuple(enumerate(ends))
            for k, clock in product(sorted({0, 1, 2, n}), product(range(2), repeat=h)):
                yield Calendar(windows, clock, (k,) * h)


def batches():
    intervals = [(a, d) for a in range(3) for d in range(a, 3)]
    for n in range(1, 4):
        for windows, clock, keep in product(combinations_with_replacement(intervals, n),
                                             product(range(3), repeat=3),
                                             product(range(3), repeat=2)):
            yield Calendar(windows, clock, keep + (0,))


def tree_value(cal, m, q, budget, early):
    """Optimize integer win counts over explicit words and all policy branches."""
    # World IDs are individual equally likely words. No hypergeometric
    # shortcuts, assumed optimal reading order, or rank calls in this solver.
    words = []
    supports = []
    for loc in combinations(range(cal.n), m):
        mask = sum(1 << i for i in loc)
        for letters in product(range(1, q + 1), repeat=m):
            word = [0] * cal.n
            for i, x in zip(loc, letters):
                word[i] = x
            words.append(tuple(word))
            supports.append(mask)

    def score(ids):
        # Each final support allows precisely one guess in this leaf.
        return len({supports[w] for w in ids})

    @cache
    def enter(t, pool, b, ids):
        if t == len(cal.reads) or b == 0:
            return score(ids)
        entrants = tuple(i for i, (a, d) in enumerate(cal.windows) if a == t)
        ready = tuple(i for i in pool if cal.windows[i][1] >= t) + entrants
        if early and entrants:
            by_preview = defaultdict(list)
            mask = sum(1 << i for i in entrants)
            for w in ids:
                by_preview[supports[w] & mask].append(w)
            return sum(act(t, ready, cal.reads[t], b, tuple(ws))
                       for ws in by_preview.values())
        return act(t, ready, cal.reads[t], b, ids)

    @cache
    def act(t, pool, slots, b, ids):
        if b == 0:
            return score(ids)
        # Stop reading this tick and try every admissible retention choice.
        best = max(enter(t + 1, kept, b, ids)
                   for size in range(min(len(pool), cal.keep[t]) + 1)
                   for kept in combinations(pool, size))
        if slots:
            for i in pool:
                by_answer = defaultdict(list)
                for w in ids:
                    by_answer[words[w][i]].append(w)
                rest = tuple(j for j in pool if j != i)
                value = sum(act(t, rest, slots - 1, b - 1, tuple(ws))
                            for ws in by_answer.values())
                best = max(best, value)
        return best

    wins = enter(0, (), budget, tuple(range(len(words))))
    states = enter.cache_info().currsize + act.cache_info().currsize
    enter.cache_clear()
    act.cache_clear()
    return Fraction(wins, len(words)), states


def formulas(n, ranks, m, q, b):
    r = min(b, ranks[-1])
    early = Fraction(sum(q ** min(b, rank) for mask, rank in enumerate(ranks)
                         if mask.bit_count() == m), comb(n, m) * q ** m)
    late = Fraction(sum(comb(m, x) * comb(n - m, r - x) * q ** x
                        for x in range(r + 1)), comb(n, r) * q ** m)
    return early, late


def examples():
    # 1-based time labels and frame IDs in the output, zero-based in code.
    windows = ((0, 2), (1, 1))
    return {
        'wrong_read': (Calendar(windows, (0, 1, 1), (1,) * 3), 2),
        'wrong_eviction': (Calendar(windows, (0, 0, 1), (1,) * 3), 2),
        'wrong_eviction_live': (Calendar(((0, 4), (1, 3), (2, 3)),
                                         (0, 0, 0, 1, 1), (2,) * 5), 2),
        'unique_maximum': (Calendar(((0, 3), (1, 2), (2, 2)),
                                    (0, 0, 1, 1), (1,) * 4), 2),
        'ignore_storage': (Calendar(((0, 3), (1, 3)), (0, 0, 1, 1), (1,) * 4), 2),
        'read_at_first': (Calendar(((0, 1), (1, 1)), (1, 0), (1, 1)), 1),
        'read_at_second': (Calendar(((0, 1), (1, 1)), (0, 1), (1, 1)), 1),
        'batch_variable': (Calendar(((0, 3), (0, 3), (1, 1), (2, 3)),
                                   (0, 2, 0, 1), (1, 2, 1, 0)), 3),
    }


def verify_trees():
    counts = Counter()
    report = {}

    def check(cal, ranks, m, q, b):
        expected = formulas(cal.n, ranks, m, q, b)
        obtained = []
        for early in (True, False):
            exact, states = tree_value(cal, m, q, b, early)
            obtained.append(exact)
            counts['states_across_trees'] += states
            counts['trees'] += 1
        assert tuple(obtained) == expected, (cal, m, q, b, obtained, expected)
        counts['paired_checks'] += 1
        return [str(x) for x in obtained]

    for cal in common(3):
        ranks = assignments(cal)[1]
        for m, q, b in product(range(cal.n + 1), (2, 3), range(cal.n + 1)):
            check(cal, ranks, m, q, b)

    # Simultaneous arrival gives unrestricted random access. Check the
    # sequential immediate-read version with the same total budget too.
    for n in range(1, 5):
        for cal in (Calendar(((0, 0),) * n, (n,), (0,)),
                    Calendar(tuple((i, i) for i in range(n)), (1,) * n, (0,) * n)):
            ranks = assignments(cal)[1]
            for m, q, b in product(range(n + 1), (2, 3), range(n + 2)):
                values = check(cal, ranks, m, q, b)
                assert Fraction(values[0]) == Fraction(1, q ** max(0, m - b))

    for name, (cal, b) in examples().items():
        feasible, ranks, _ = assignments(cal)
        full = (1 << cal.n) - 1
        r = min(b, ranks[-1])
        entry = {
            'inclusive_windows': [[a + 1, d + 1] for a, d in cal.windows],
            'reads': list(cal.reads), 'keep': list(cal.keep), 'budget': b,
            'B_star': r,
            'maximal_size_sets': [[i + 1 for i in range(cal.n) if u & (1 << i)]
                                  for u in sorted(feasible) if u.bit_count() == r],
            'all_active_oldest': [i + 1 for i in greedy(cal, full, use_deadlines=False)[:b]],
            'all_active_edf': [i + 1 for i in greedy(cal, full)[:b]],
            'q2_by_m_early_late': [check(cal, ranks, m, 2, b) for m in range(cal.n + 1)]
        }
        report[name] = entry
    for name in ('wrong_read', 'wrong_eviction', 'wrong_eviction_live'):
        assert len(report[name]['all_active_oldest']) < report[name]['B_star']
    assert report['unique_maximum']['maximal_size_sets'] == [[1, 3]]
    assert report['unique_maximum']['q2_by_m_early_late'][2] == ['2/3', '2/3']
    wider = Calendar(((0, 3), (1, 3)), (0, 0, 1, 1), (2,) * 4)
    assert report['ignore_storage']['B_star'] == 1 < assignments(wider)[1][-1] == 2
    assert report['read_at_first']['q2_by_m_early_late'][1] == ['3/4', '3/4']
    assert report['read_at_second']['q2_by_m_early_late'][1] == ['1', '3/4']
    return dict(counts), report


def run():
    out = {}
    for label, grid in [('common_ttl', common(6)), ('individual_deadlines', heterogeneous()),
                        ('batches_variable_capacities', batches())]:
        counts = Counter()
        for cal in grid:
            verify_paths(cal, counts)
        out[label] = dict(counts)
    out['decision_trees'], out['examples'] = verify_trees()
    return out


def main():
    if not __debug__:
        raise SystemExit('Run with assertions enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write', action='store_true', help='refresh nearby sparse_checks.json')
    group.add_argument('--check', action='store_true', help='recompute and compare saved data')
    args = parser.parse_args()
    path = Path(__file__).with_name('sparse_checks.json')
    result = run()
    if args.write:
        path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    if args.check:
        assert json.loads(path.read_text(encoding='utf-8')) == result
    print(json.dumps({k: v for k, v in result.items() if k != 'examples'}, indent=2))


if __name__ == '__main__':
    main()
