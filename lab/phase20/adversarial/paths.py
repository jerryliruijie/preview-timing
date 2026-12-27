"""Direct walk enumeration for the ten-command, perfect two-bit condition.

Keep every individual likelihood through the final preview group. There is
no prefix maximisation, belief recursion or normalisation of state vectors.
"""
import json
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOVES = {}
for x, y in product(range(5), repeat=2):
    moves = []
    for axis, dx, dy in ((0, 1, 0), (0, -1, 0), (1, 0, 1), (1, 0, -1), (2, 0, 0)):
        if 0 <= x+dx < 5 and 0 <= y+dy < 5:
            moves.append((axis, int(dx+dy < 0), (x+dx)*5+y+dy))
    MOVES[x*5+y] = [(a, sign, nxt, 60//len(moves)) for a, sign, nxt in moves]


def schedule(moving, carry, k):
    slots = [4, 12, 19, 24, 32, 39] if carry else [3, 11, 19, 23, 31, 39]
    keep = set()
    selected = 0
    for t in range(40):
        if t % 4 == 0:
            keep.add(t//4)
        if t in slots:
            # Motion preferred over stay. Oldest wins ties for service.
            i = min(keep, key=lambda u: (not moving & (1 << u), u))
            keep.remove(i)
            selected |= 1 << i
        # Capacity applies only at the end of each native tick.
        if len(keep) > k:
            i = min(keep, key=lambda u: (bool(moving & (1 << u)), u))
            keep.remove(i)
    assert selected.bit_count() == 6
    return selected & moving


def groups(p):
    def grow(t, moving, paths):
        if t == 10:
            yield moving, paths
            return
        children = [[], [], []]
        bit = 1 << t
        for pos, signs, mass in paths:
            for axis, negative, nxt, scale in MOVES[pos]:
                children[axis].append((nxt, signs | (bit if negative else 0), mass*scale))
        for axis, child in enumerate(children):
            yield from grow(t+1, moving | (bit if axis < 2 else 0), child)

    yield from grow(0, 0, [(p, 0, 1)])


def orbit(x, y):
    return {5*i+j for a, b in ((x, y), (y, x)) for i in (a, 4-a) for j in (b, 4-b)}


def main():
    design = json.loads((ROOT/"design.json").read_text(encoding="utf8"))
    names = ("expire", "carry", "expire2", "carry2", "fifo", "fixed", "preview_only")
    masks, strict = [], [0, 0, 0]
    for moving in range(1024):
        active = [schedule(moving, carry, k) for k in (1, 2) for carry in (0, 1)]
        fifo = sum(1 << i for i in (0, 2, 4, 5, 7, 9)) & moving
        early, late = active[:2]
        assert not (fifo & ~early or early & ~late)
        for j, yes in enumerate((fifo != early, early != late, fifo != late)):
            strict[j] += int(yes)
        masks.append(active + [fifo, 1008 & moving, 0])  # 1008 selects indices 4..9
    assert strict == [design["strict"][key] for key in ("exp_fifo", "def_exp", "def_fifo")]
    total = [0] * len(names)
    # Two schedules with the same first revealed command (index 1).
    conditional = [[0, 0], [0, 0], [0, 0]]
    common_first = ("146789", "126789")
    paths_seen = all_walks = group_count = 0
    for x in range(3):
        for y in range(x, 3):
            positions = orbit(x, y)
            here = [0] * len(names)
            norm = count = 0
            for moving, paths in groups(5*x+y):
                group_count += 1
                count += len(paths)
                norm += sum(mass for _, _, mass in paths)
                if (x, y) == (1, 1):
                    for j, pattern in enumerate(common_first):
                        mask = sum(1 << int(i) for i in pattern)
                        outcomes = {}
                        for _, signs, mass in paths:
                            obs = signs & mask
                            outcomes[obs] = max(outcomes.get(obs, 0), mass)
                        for obs, mass in outcomes.items():
                            group = 2 if not (moving & 2) else int(bool(obs & 2))
                            conditional[group][j] += mass
                # Final observation equals this preview word plus signs on
                # the selected indices. Given a start, signs identify a walk.
                values = {}
                for i, mask in enumerate(masks[moving]):
                    if mask not in values:
                        maximum = {}
                        for _, signs, mass in paths:
                            report = signs & mask
                            if mass > maximum.get(report, 0):
                                maximum[report] = mass
                        values[mask] = sum(maximum.values())
                    here[i] += values[mask]
            assert norm == 60**10
            for p in positions:
                assert here[4] == design["static"]["024579"][p]
                assert here[5] == design["static"]["456789"][p]
            paths_seen += count
            all_walks += count * len(positions)
            for i, value in enumerate(here):
                total[i] += len(positions) * value
            print("start", x, y, "orbit", len(positions), "walks", count, flush=True)
    for key, num in zip(names, total):
        prob = Fraction(num, 25*60**10)
        assert str(prob) == design["lines"][key]["exact"]
        print(key, str(prob), float(prob))
    print("observed-axis groups", group_count, "walks", paths_seen, "with symmetry", all_walks)
    print("strict containments", strict)
    static = max(v[6] for v in design["static"].values())
    assert [sum(x) for x in zip(*conditional)] == [design["static"][s][6] for s in common_first]
    assert static == design["static"]["146789"][6]
    # Read index 1 first. If right, down or stay, choose 126789, otherwise
    # 146789. Elsewhere choose the best static schedule for that start.
    better = conditional[0][1] + conditional[1][0] + conditional[2][1]
    assert better > static
    gain = Fraction(better-static, 60**10)
    baseline = Fraction(design["lines"]["best_by_start"]["exact"])
    print("start (1,1) conditioned on revealed direction", conditional)
    print("adaptive gain for (1,1)", gain, float(gain))
    print("one-start adaptive improvement", baseline+gain/25, float(baseline+gain/25))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()
