"""Check the joint DP against direct read-history search, including known signs."""
from collections import defaultdict
from functools import cache
from pathlib import Path
from subprocess import check_output


def brute(n, start):
    groups = defaultdict(list)
    steps = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]

    def walk(x, y, word, mass):
        if len(word) == n:
            groups[tuple("SHHVV"[i] for i in word)].append((word, mass))
            return
        options = [(i, x+a, y+b) for i, (a, b) in enumerate(steps)
                   if 0 <= x+a <= 4 and 0 <= y+b <= 4]
        for i, u, v in options:
            walk(u, v, word+(i,), mass*(60//len(options)))

    walk(*start, (), 1)
    assert sum(w for group in groups.values() for _, w in group) == 60**n
    total = 0
    for group in groups.values():
        @cache
        def bellman(indices, unread, seen):
            if not unread or len(indices) == 1:
                return max(group[j][1] for j in indices)
            score = 0
            for i in unread:
                children = defaultdict(list)
                for j in indices:
                    sign = 1 << group[j][0][i]
                    children[sign & ~seen].append(j)
                score = max(score, sum(bellman(tuple(child), unread-{i}, seen | obs)
                                       for obs, child in children.items()))
            return score
        total += bellman(tuple(range(len(group))), frozenset(range(n)), 0)
        bellman.cache_clear()
    return total


if __name__ == "__main__":
    assert __debug__
    for size in range(1, 7):
        lines = check_output(["node", Path(__file__).with_name("joint.js"), str(size)],
                             text=True).splitlines()
        assert len(lines) == 7
        for line in lines[:-1]:
            x, y, val = map(int, line.split()[:3])
            ref = brute(size, (x, y))
            assert ref == val, (size, x, y, ref, val)
        print("length", size, "matches", lines[-1], flush=True)
