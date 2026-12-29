"""Selection checks that require neither annotations nor policy execution."""
from functools import lru_cache

from ..scheduler import select_indices


def first_capacity_example(records):
    """First differing block at d=2 in input order, chosen without outcomes."""
    candidates = {}
    for row in records:
        if row["condition"] in ("G", "K") and row.get("eviction_trace"):
            candidates.setdefault(row["episode_id"], {})[row["condition"]] = row
    for episode_id, cells in candidates.items():
        if len(cells) != 2:
            continue
        g, k = cells["G"], cells["K"]
        for block, (a, b) in enumerate(zip(g["selected_indices"], k["selected_indices"])):
            if a != b:
                return {
                    "episode_id": episode_id, "block": block, "G": a, "K": b,
                    "steps": [{"t": x["t"], "released": x["released"],
                               **{name: {key: step[key] for key in ("survivors", "evicted", "locked")}
                                  for name, step in (("G", x), ("K", y))}}
                              for x, y in zip(g["eviction_trace"], k["eviction_trace"])
                              if x["block"] == block],
                }
    return None


def timing_checks(episodes, names):
    """Compare with content-free low previews on the identical schedule.

    Unknown scores outrank low ones. The rule can therefore change choices as
    d varies even if no frame has a meaningful score. This is a diagnostic of
    indices only. No task score is imputed for the counterfactual selection.
    """
    @lru_cache(maxsize=256)
    def flat(length, budget, delay, capacity):
        return select_indices(length, [0.0] * length, history_budget=budget,
                              preview_delay=delay, candidate_capacity=capacity,
                              threshold=0.5)["selected_indices"]

    counts = {}
    for c in names:
        cells = [e[c] for e in episodes if c in e and e[c]["sampling_mode"] == "preview"]
        if not cells:
            continue
        comparable = [r for r in cells if "preview_scores" in r and "threshold" in r]
        if not comparable:
            continue
        same = high = 0
        for r in comparable:
            reference = flat(r["history_length"], r["history_budget"],
                             r["preview_delay"], r["candidate_capacity"])
            same += reference == list(r["selected_indices"])
            high += any(s >= r["threshold"] for s in r["preview_scores"])
        counts[c] = {"n": len(comparable), "same_as_all_low": same, "any_high_score": high}
    controls = {}
    for left, right in (("I", "E"), ("J", "F")):
        if left not in counts or right not in counts:
            continue
        pairs = [(e[left], e[right]) for e in episodes if left in e and right in e]
        changed = sum(a["selected_indices"] != b["selected_indices"] for a, b in pairs)
        valid = [(a, b) for a, b in pairs
                 if a["execution_status"] == b["execution_status"] == "completed"
                 and None not in (a["task_success"], b["task_success"])]
        controls[f"{left}-{right}"] = {
            "n": len(pairs), "different_indices": changed, "paired_outcomes": len(valid),
            "different_outcomes": sum(a["task_success"] != b["task_success"] for a, b in valid),
        }
    return {"all_low": counts, "equal_input_checks": controls}
