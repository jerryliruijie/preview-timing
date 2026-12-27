"""Exact five-frame grid calculation using only the Python standard library."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from functools import cache
from pathlib import Path


SIDE = 5
LENGTH = 5
SCALE = 60  # Common denominator for a transition from any grid cell.
CELLS = range(SIDE**2)
DELAYS = range(LENGTH + 1)
RESULTS = Path(__file__).with_name("results.json")


def edges(cell):
    """Yield (precise report, preview, next cell) for each legal command."""
    row, col = divmod(cell, SIDE)
    yield "S", "S", cell
    if col > 0:
        yield "L", "H", cell - 1
    if col + 1 < SIDE:
        yield "R", "H", cell + 1
    if row > 0:
        yield "U", "V", cell - SIDE
    if row + 1 < SIDE:
        yield "D", "V", cell + SIDE


EDGES = [tuple(edges(cell)) for cell in CELLS]


def paths(cell, word="", previews="", weight=1):
    """Enumerate every legal five-command word with its integer path weight."""
    if len(word) == LENGTH:
        yield word, previews, cell, weight
        return
    step = SCALE // len(EDGES[cell])
    for command, label, destination in EDGES[cell]:
        yield from paths(destination, word + command, previews + label, weight * step)


def terminal_tables(start, suffix_score):
    """For each preview string and final read index, return two joint MAP masses."""
    # Future commands depend on the hidden earlier path only through its endpoint.
    # Among indistinguishable paths ending at the same cell keep the largest mass.
    groups = defaultdict(dict)
    for word, previews, end, weight in paths(start):
        for j, answer in enumerate(word):
            by_end = groups[previews, j, answer]
            by_end[end] = max(by_end.get(end, 0), weight)

    alone = defaultdict(lambda: [0] * LENGTH)
    followed = defaultdict(lambda: [0] * LENGTH)
    for (previews, j, _answer), by_end in groups.items():
        # The answer is available only after selecting j. The decoder additionally
        # sees all previews and, in the second condition, the complete suffix.
        alone[previews][j] += max(by_end.values())
        followed[previews][j] += suffix_score(tuple(sorted(by_end.items())))
    return alone, followed


def optimum(table, delay):
    """Back up one-slot retention decisions, summing only unrevealed labels."""
    rows = table
    for t in range(LENGTH, 1, -1):
        # Before choosing between the old frame and frame t (one-based), group
        # histories by the first max(0, t-delay) previews. Use joint masses.
        visible = max(0, t - delay)
        merged = defaultdict(lambda: [0] * t)
        for labels, values in rows.items():
            masses = merged[labels[:visible]]
            for j, value in enumerate(values):
                masses[j] += value
        rows = {
            labels: [max(old, values[-1]) for old in values[:-1]]
            for labels, values in merged.items()
        }
    # At the first arrival there is no competitor. Delays >= 5 are identical.
    return sum(values[0] for values in rows.values())


def enumerate_cells():
    # A known five-command prefix determines the start cell of the focal block.
    # Sum its probability over all prefixes. No symmetry reduction is needed.
    after_five = [0] * len(CELLS)
    tails = []
    for start in CELLS:
        words = {}
        for word, _labels, end, weight in paths(start):
            after_five[end] += weight
            words[word] = weight
        assert sum(words.values()) == SCALE**LENGTH
        tails.append(words)
    assert sum(after_five) == len(CELLS) * SCALE**LENGTH

    @cache
    def suffix_score(end_weights):
        # Maximize over hidden paths *within* each observed suffix, then add
        # over suffixes. The read index has already been fixed at this stage.
        best = {}
        for end, weight in end_weights:
            for word, tail_weight in tails[end].items():
                score = weight * tail_weight
                if score > best.get(word, 0):
                    best[word] = score
        return sum(best.values())

    curves = []
    for start in CELLS:
        tables = terminal_tables(start, suffix_score)
        pair = [[optimum(table, d) for d in DELAYS] for table in tables]
        assert all(a * SCALE**LENGTH <= b for a, b in zip(*pair))
        curves.append(pair)
    return after_five, curves


def summarize(values):
    drops = [a - b for a, b in zip(values, values[1:])]
    assert 1 >= values[0] >= values[-1] >= 0 and min(drops) >= 0
    assert drops.count(max(drops)) == 1
    return {
        "success_probability": [str(x) for x in values],
        "loss_probability": [str(x) for x in drops],
        "loss_percentage_points": [round(float(100 * x), 8) for x in drops],
        "peak_right_endpoint": 1 + drops.index(max(drops)),
    }


def calculate():
    after_five, curves = enumerate_cells()
    result = {"delays": list(DELAYS), "conditions": {}}
    rows = result["conditions"]
    for name, weights in (("uniform", [1] * len(CELLS)), ("after5", after_five)):
        for tail in (0, 1):
            denom = sum(weights) * SCALE ** (LENGTH * (1 + tail))
            values = [
                Fraction(sum(weights[v] * curves[v][tail][d] for v in CELLS), denom)
                for d in DELAYS
            ]
            rows[f"{name}_suffix{tail * LENGTH}"] = summarize(values)

    # Compare the two original schedules with the printed values in Figure 3.
    targets = {
        "uniform_suffix5": [1.04, 1.94, 1.47, 0.85, 2.93],
        "after5_suffix0": [1.41, 2.01, 1.30, 0.85, 1.67],
    }
    for key, target in targets.items():
        losses = rows[key]["loss_probability"]
        observed = [round(float(100 * Fraction(x)), 2) for x in losses]
        if observed != target:
            raise ValueError(f"Figure 3 mismatch for {key}: {observed} vs {target}")
        rows[key]["figure_3_matches_at_two_decimals"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate results.json")
    args = parser.parse_args()
    data = calculate()
    if args.write:
        RESULTS.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    elif data != json.loads(RESULTS.read_text(encoding="utf-8")):
        raise SystemExit("Exact results differ from results.json")
    for condition, record in data["conditions"].items():
        values = " ".join(f"{x:.4f}" for x in record["loss_percentage_points"])
        print(f"{condition:17} {values}   peak {record['peak_right_endpoint']}")
    print("Both Figure 3 rows agree at two decimal places.")
