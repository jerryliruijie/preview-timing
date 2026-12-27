"""Exact finite-delay cache law. All counts, including the CLI result, are exact.

One arrival per step. Old cache plus that arrival are the candidates. At t
the preview for t-d, if any, is delivered before retaining at most k frames.
After step n, the cache is frozen before its remaining previews are delivered.
"""
from argparse import ArgumentParser
from collections import deque
from fractions import Fraction
from math import comb


class OnlineCache:
    """Implement the optimal rule from one arriving preview bit at a time.

    Frame handles are 1-based arrival indices. An absent preview is None.
    The controller does not need n, m, b, q or any unobserved labels.
    """

    def __init__(self, k: int, d: int):
        if min(k, d) < 0:
            raise ValueError("capacity and delay must be nonnegative")
        self.k, self.d, self.time = k, d, 0
        self.active = []
        self.pending = deque()

    def step(self, bit: int | None) -> tuple[int, ...]:
        """Receive the new handle and today's preview. Return retained handles."""
        index = self.time + 1 - self.d
        if (index <= 0 and bit is not None) or (index > 0 and bit not in (0, 1)):
            raise ValueError("supply exactly the preview due at this step")
        self.time += 1
        if self.pending and self.pending[0] == index:
            handle = self.pending.popleft()
            if bit:
                self.active.append(handle)
        if len(self.active) + len(self.pending) < self.k:
            if self.d > 0:
                self.pending.append(self.time)
            elif bit:
                self.active.append(self.time)
        return (*self.active, *self.pending)

    def finish(self, tail, b: int) -> tuple[int, ...]:
        """After locking the cache, select at most b reads using trailing bits."""
        tail = tuple(tail)
        if not (0 <= b <= self.k):
            raise ValueError("require 0 <= b <= k")
        if len(tail) != min(self.time, self.d) or any(i not in (0, 1) for i in tail):
            raise ValueError("supply all remaining previews in order")
        start = self.time - len(tail) + 1
        extra = [i for i in self.pending if tail[i - start]]
        return tuple((self.active + extra)[:b])


def _columns(length: int, marks: int, h: int, d: int) -> list[int]:
    """Counts by number of hit columns. Ignore all offsets beyond h per cycle."""
    short, remainder = divmod(length, d)
    large = min(h, remainder)
    ignored = length - h * short - large
    # For each size s, sum over allowed subsets of columns. A mask hitting
    # x columns occurs in C(h-x,s-x) such terms. Invert from small to large s.
    exact = []
    for s in range(min(h, marks) + 1):
        total = sum(
            comb(large, a) * comb(h - large, s - a)
            * comb(ignored + short * s + a, marks)
            for a in range(max(0, s - h + large), min(s, large) + 1)
        )
        exact.append(total - sum(count * comb(h - x, s - x)
                                 for x, count in enumerate(exact)))
    return exact


def histogram(n: int, m: int, k: int, d: int) -> tuple[int, ...]:
    """At index x return the number of m-subsets leaving x active frames."""
    if not 0 <= m <= n or min(k, d) < 0:
        raise ValueError("require 0 <= m <= n, k >= 0 and d >= 0")
    k = min(k, n)
    u = max(0, k - d)
    if d == 0 or m <= u or n == k or not k:
        return (0,) * min(m, k) + (comb(n, m),)
    h = k - u
    if not u:
        return tuple(_columns(n, m, h, d))
    counts = [0] * (min(k, m) + 1)
    # Condition on the time t of the u-th active, all of which are admitted.
    for t in range(u, n - m + u + 1):
        prefix = comb(t - 1, u - 1)
        for hits, count in enumerate(_columns(n - t, m - u, h, d)):
            counts[u + hits] += prefix * count
    return tuple(counts)


def success(n: int, m: int, k: int, b: int, d: int, q: int = 2) -> Fraction:
    """Optimal exact-word success under independent uniform q-ary directions."""
    if q < 2 or not 0 <= b <= k:
        raise ValueError("require q >= 2 and 0 <= b <= k")
    counts = histogram(n, m, k, d)
    numerator = sum(c * q ** min(b, x) for x, c in enumerate(counts))
    return Fraction(numerator, comb(n, m) * q ** m)


def max_lossless_delay(n: int, m: int, k: int, b: int) -> int | None:
    """Largest delay matching immediate previews. None means unbounded."""
    if not (0 <= m <= n and 0 <= b <= k):
        raise ValueError("invalid parameters")
    k, b = min(k, n), min(b, m)
    e = k - b + 1
    a = (n - m) // e
    return None if not b or not a else e + (m - b) // a


def minimum_cache(n: int, m: int, target: int, d: int) -> int:
    """Fewest slots guaranteeing target active frames, 0 <= target <= m."""
    if not (0 <= target <= m <= n and d >= 0):
        raise ValueError("invalid parameters")
    if not target or not d:
        return target
    c, r = divmod(n - target + 1, d)
    f = n - m
    if f < (c + 1) * r:
        return target + f // (c + 1)
    return target + (f - r) // c


def boundaries(n: int, m: int, k: int, b: int, d: int) -> dict[str, bool]:
    """Classify the exact curve without evaluating the histogram."""
    if not (0 <= m <= n and 0 <= b <= k and d >= 0):
        raise ValueError("invalid parameters")
    k, b = min(k, n), min(m, b)
    if not b:
        return dict(at_ceiling=True, above_fully_late=False, drops_next=False)

    def mass(delay):
        # Sum floor(z/delay) over z in [n-k, n), plus k.
        def prefix(r):
            a, remainder = divmod(r, delay)
            return delay * a * (a - 1) // 2 + a * remainder
        return k + prefix(n) - prefix(n - k)

    safe = max_lossless_delay(n, m, k, b)
    return dict(
        at_ceiling=(safe is None or d <= safe),
        above_fully_late=(d < n and n - m >= k - b + 1),
        drops_next=(safe is not None and d >= safe and mass(d) > mass(d + 1)),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("n", "m", "k", "b", "d"):
        parser.add_argument(name, type=int)
    parser.add_argument("--q", type=int, default=2)
    args = vars(parser.parse_args())
    value = success(**args)
    args.pop("q")
    print("success", value, float(value))
    print("boundaries", boundaries(**args))
    print("minimum slots for target", minimum_cache(
        args["n"], args["m"], min(args["m"], args["b"]), args["d"]))
    print("maximum lossless delay", max_lossless_delay(
        args["n"], args["m"], args["k"], args["b"]))
    args.pop("b")
    print("counts by active cache size", histogram(**args))
