"""Estimate each contrast on the intersection of its own observed episodes."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from math import isfinite, log, sqrt
from statistics import mean

from ..config import DIAGNOSTICS, GROUPS
from .controls import first_capacity_example, timing_checks


METRICS = ("task_success", "first_target_correct", "evidence_covered")
RESOURCES = ("episode_steps", "inference_latency_ms", "gpu_peak_memory_mb", "execution_wall_ms")
STATUSES = ("completed", "timeout", "error", "skipped")
SETTINGS = ("experiment_id", "task", "model", "checkpoint", "model_seed", "source",
            "preview_method", "threshold", "preview_size", "selection_seed")
PRIMARY = ("E-F", "F-G", "E-G", "I-E", "K-G")
INTERACTIONS = {
    "D": ("(F-G)-(E-F)", {"E": -1, "F": 2, "G": -1}),
    "I": ("(K-G)-(I-E)", {"E": 1, "G": -1, "I": -1, "K": 1}),
}


def _validate_row(row):
    for key in ("episode_id", "history_digest", "condition"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Missing or invalid {key}")
    name = row["condition"]
    if name not in GROUPS:
        raise ValueError(f"Unknown condition {name!r}")
    group = GROUPS[name]
    for key, value in (("sampling_mode", group.mode), ("preview_delay", group.delay),
                       ("candidate_capacity", group.capacity)):
        if row.get(key) != value or type(row.get(key)) is not type(value):
            raise ValueError(f"{name}: inconsistent {key}")
    status = row.get("execution_status")
    if status not in STATUSES:
        raise ValueError(f"Invalid execution_status: {status!r}")
    if row["source"] == "offline" and status != "skipped":
        raise ValueError("Offline selection must have execution_status=skipped")
    for key in METRICS:
        if row.get(key) is not None and type(row[key]) is not bool:
            raise ValueError(f"Expected boolean or null for {key}")
    recall = row.get("evidence_recall")
    if recall is not None and (type(recall) not in (int, float) or not 0 <= recall <= 1):
        raise ValueError("Invalid evidence_recall")
    for key in RESOURCES:
        x = row.get(key)
        if x is not None and (type(x) not in (int, float) or not isfinite(x) or x < 0):
            raise ValueError(f"Invalid {key}")

    length, budget = row.get("history_length"), row.get("history_budget")
    if type(length) is not int or length < 1:
        raise ValueError("Invalid history_length")
    if type(budget) is not int or not 0 <= budget <= length:
        raise ValueError("Invalid history_budget")
    if name != "A" and (budget == 0) != (name == "NoHistory"):
        raise ValueError(f"Unexpected history_budget for {name}")
    ids = row.get("selected_indices")
    if name != "A" or ids:
        if (not isinstance(ids, (list, tuple)) or len(ids) != budget
                or any(type(i) is not int or not 0 <= i < length for i in ids)
                or list(ids) != sorted(set(ids))):
            raise ValueError(f"{name}: selected_indices must match history_budget and time order")
    tokens = row.get("effective_history_tokens")
    if tokens is not None and (type(tokens) is not int or tokens < 0):
        raise ValueError("Invalid effective_history_tokens")


def _panel(records):
    if not records:
        raise ValueError("No episode records")
    settings = {k: records[0].get(k) for k in SETTINGS}
    for key in ("experiment_id", "task", "model", "checkpoint", "model_seed",
                "source", "preview_method"):
        if key not in records[0]:
            raise ValueError(f"Missing {key}")
    episodes = defaultdict(dict)
    names = set()
    budgets = set()
    for row in records:
        if row.get("run_config") != records[0].get("run_config"):
            raise ValueError("Mixed run_config in one analysis")
        for key, value in settings.items():
            if row.get(key) != value:
                raise ValueError(f"Mixed {key} in one analysis")
        _validate_row(row)
        episode, name = row["episode_id"], row["condition"]
        if name in episodes[episode]:
            raise ValueError(f"Duplicate condition {name} for episode {episode}")
        episodes[episode][name] = row
        names.add(name)
        if name != "A" and name not in DIAGNOSTICS:
            budgets.add(row["history_budget"])
    if names & DIAGNOSTICS and names - DIAGNOSTICS:
        raise ValueError("Analyze history diagnostics separately")
    if len(budgets) > 1:
        raise ValueError("Mixed history_budget across B-L")

    run_config = records[0].get("run_config")
    for episode, cells in episodes.items():
        if run_config is not None and set(cells) != set(run_config["conditions"]):
            raise ValueError(f"Episode {episode} has missing or unplanned conditions")
        for key in ("history_digest", "history_length", "initial_observation_digest"):
            if len({r.get(key) for r in cells.values()}) != 1:
                raise ValueError(f"Episode {episode} has inconsistent {key}")
        comparable = [r for c, r in cells.items() if c not in ("A", "NoHistory")]
        for key in ("history_budget", "effective_history_tokens"):
            if len({r[key] for r in comparable if r.get(key) is not None}) > 1:
                raise ValueError(f"Episode {episode} has unequal {key}")
    return settings, list(episodes.values()), [c for c in GROUPS if c in names]


def _selection(row):
    if row["condition"] == "A" and not row.get("selected_indices"):
        return None  # An unobserved official selection is different from NoHistory.
    return row["selected_indices"]


def _value(row, metric):
    if metric in ("evidence_covered", "evidence_recall", "history_budget"):
        return row.get(metric) if _selection(row) is not None else None
    if metric == "effective_history_tokens":
        return row.get(metric)
    if row["execution_status"] == "completed":
        return row.get(metric)
    return None


def _condition(rows, total):
    counts = Counter(r["execution_status"] for r in rows)
    result = {k: rows[0].get(k) for k in ("sampling_mode", "preview_delay", "candidate_capacity")}
    result.update(n_records=len(rows), missing=total - len(rows),
                  execution_status={s: counts[s] for s in STATUSES})
    for key in METRICS:
        values = [x for r in rows if (x := _value(r, key)) is not None]
        result[key] = {"n": len(values), "positive": sum(values),
                       "negative": len(values) - sum(values),
                       "rate": sum(values) / len(values) if values else None}
    for key in ("history_budget", "effective_history_tokens", "evidence_recall", *RESOURCES):
        values = [x for r in rows if (x := _value(r, key)) is not None]
        result[key] = {"n": len(values), "mean": mean(values) if values else None,
                       "min": min(values, default=None), "max": max(values, default=None)}
    return result


def _estimate(values, bound):
    """Each signed within-episode score lies in [-bound, bound]."""
    n = len(values)
    if n == 0:
        return {"n": 0, "estimate_pp": None, "ci95_pp": None}
    estimate = sum(values) / n
    radius = 2 * bound * sqrt(log(2 / 0.05) / (2 * n))
    interval = [100 * max(-bound, estimate - radius), 100 * min(bound, estimate + radius)]
    return {"n": n, "estimate_pp": 100 * estimate, "ci95_pp": interval}


def _contrast(episodes, coefficients, formula):
    # Compute a single score per episode. In particular the two occurrences of F
    # in D must come from the same rollout, even when other episodes are missing.
    shared = [cells for cells in episodes if coefficients.keys() <= cells.keys()]
    result = {"formula": formula, "coefficients": coefficients, "n_shared": len(shared)}
    bound = sum(w for w in coefficients.values() if w > 0)
    for metric in METRICS:
        scores = []
        both_success = both_failure = 0
        for cells in shared:
            values = [_value(cells[c], metric) for c in coefficients]
            if None not in values:
                scores.append(sum(w * x for w, x in zip(coefficients.values(), values)))
                both_success += all(values)
                both_failure += not any(values)
        result[metric] = _estimate(scores, bound)
        if len(coefficients) == 2:
            result[metric].update(wins=scores.count(1), losses=scores.count(-1),
                                  ties=scores.count(0), both_success=both_success,
                                  both_failure=both_failure)
    return result


def _pairs(episodes, names):
    pairs = {}
    for left, right in combinations(names, 2):
        # For a capacity comparison the larger capacity is the minuend.
        if GROUPS[left].capacity == 1 and GROUPS[right].capacity == 2:
            left, right = right, left
        key = f"{left}-{right}"
        result = _contrast(episodes, {left: 1, right: -1}, key)
        overlaps = []
        for cells in episodes:
            if left not in cells or right not in cells:
                continue
            a, b = _selection(cells[left]), _selection(cells[right])
            if a is not None and b is not None:
                x, y = set(a), set(b)
                overlaps.append(len(x & y) / len(x | y) if x or y else 1.0)
        n, same = len(overlaps), overlaps.count(1.0)
        result["selection"] = {"n": n, "same": same, "same_rate": same / n if n else None,
                               "mean_jaccard": mean(overlaps) if n else None}
        pairs[key] = result
    return pairs


def analyze_paired_results(records: list[dict]) -> dict:
    """Analyze one logged panel. Only observed episodes and conditions are known."""
    config, episodes, names = _panel(records)
    conditions = {c: _condition([e[c] for e in episodes if c in e], len(episodes))
                  for c in names}
    pairs = _pairs(episodes, names)
    primary = tuple(pairs) if names[0] in DIAGNOSTICS else PRIMARY
    contrasts = {k: pairs[k] for k in primary if k in pairs}
    for key, (formula, weights) in INTERACTIONS.items():
        if weights.keys() <= conditions.keys():
            contrasts[key] = _contrast(episodes, weights, formula)

    curves = defaultdict(list)
    for name, summary in conditions.items():
        if summary["sampling_mode"] == "preview":
            capacity = str(summary["candidate_capacity"])
            curves[capacity].append({"condition": name, "delay": summary["preview_delay"],
                                     **{m: summary[m] for m in METRICS}})

    warnings = []
    if config["source"] == "synthetic":
        warnings.append("Synthetic validation only. These are simulated test outcomes.")
    if config["source"] == "offline":
        warnings.append("Offline frame selection only. No task success rate was measured.")
    if config["source"] == "robot" and any(not r.get("initial_observation_digest") for r in records):
        warnings.append("Missing execution-start fingerprints. Only the video prefix is verified.")
    missing = sum(r.get("effective_history_tokens") is None for r in records)
    if missing:
        warnings.append(f"effective_history_tokens unobserved on {missing}/{len(records)} "
                        "records. Equal frame counts alone cannot verify equal token budgets.")
    if any(_selection(r) is None for r in records):
        warnings.append("Unavailable official frame indices excluded from selection metrics.")
    if any(s["missing"] or s["task_success"]["n"] < s["n_records"]
           for s in conditions.values()) and config["source"] != "offline":
        warnings.append("Incomplete outcomes. Each contrast uses its own complete cases. "
                        "Systematic missingness can bias estimates.")
    checks = timing_checks(episodes, names)
    checks["first_capacity_example"] = first_capacity_example(records)
    for pair, check in checks["equal_input_checks"].items():
        if check["different_indices"]:
            raise ValueError(f"Inconsistent selection at {pair}. Recheck scores and pairing")
        if check["different_outcomes"]:
            warnings.append(f"{pair} has identical indices but discordant outcomes. "
                            "Check resets, state leakage and model randomness before interpreting effects.")
    if checks["all_low"] and all(v["n"] == v["same_as_all_low"]
                                 for v in checks["all_low"].values()):
        warnings.append("All preview selections match the all-low control. "
                        "Check the preview signal before spending more compute.")
    warnings.append("Treat small panels as descriptive. Intervals assume independent episodes.")
    return {
        "config": config, "n_episodes": len(episodes), "n_records": len(records),
        "conditions": conditions, "pairs": pairs, "contrasts": contrasts,
        "curves": dict(curves), "warnings": warnings, "timing_checks": checks,
        "interval": "Pointwise 95% two-sided Hoeffding intervals for the mean paired score "
                    "in percentage points, clipped to its possible range. No multiplicity "
                    "adjustment. Pair scores range from -1 to 1 and D/I from -2 to 2.",
    }
