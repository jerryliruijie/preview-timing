"""Condition definitions, online selection replay and post-selection diagnostics."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from math import isfinite

from .adapters.base import History, indices_for
from .config import Config, GROUPS
from .scheduler import preview_scores, select_indices


def selection_seed(config: Config, episode_id: str) -> int:
    # Independent of panel order, decoder seed, and process-specific hash salts.
    payload = json.dumps([config.selection_seed, config.task, episode_id])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big")


def diagnostic_replacement(default, evidence, length):
    """Keep every non-evidence frame. Fill holes with nearby unused controls."""
    if not default:
        raise ValueError("Supply official initial indices for the diagnostic")
    if not evidence:
        raise ValueError("EvidenceRemoved needs independent evidence annotations")
    blocked = set(evidence)
    # If Full already missed the evidence, keep this null pair in the panel.
    available = set(range(length)) - blocked - set(default)
    chosen = []
    for i in default:
        if i in blocked:
            if not available:
                raise ValueError("Not enough non-evidence frames for a matched control")
            i = min(available, key=lambda j: (abs(i - j), j))
            available.remove(i)
        chosen.append(i)
    return sorted(chosen)


def choose(config: Config, condition: str, episode_id: str, length: int,
           scores, default, evidence) -> dict:
    """All regular methods operate without annotation or model-state inputs."""
    group = GROUPS[condition]
    mode = group.mode
    seed = selection_seed(config, episode_id)
    if mode in ("preview", "uniform", "random", "latest"):
        result = select_indices(
            length, scores if mode == "preview" else None,
            sampling_mode=mode, history_budget=config.history_budget,
            preview_delay=group.delay or 0, candidate_capacity=group.capacity or 1,
            threshold=config.threshold, seed=seed,
        )
    else:
        if mode == "full" and not default:
            raise ValueError("Full needs the official initial selection")
        if mode == "removed":
            ids = diagnostic_replacement(default, evidence, length)
        elif mode == "none":
            ids = []
        else:
            ids = list(default or ())
        result = {"selected_indices": ids, "release_times": [], "eviction_trace": []}
    ids = indices_for(result["selected_indices"], length)
    # Scoring only. Never expose evidence indices, decisions, or scores to the policy.
    observable = evidence and (mode != "official" or default)
    hits = len(set(ids).intersection(evidence)) if observable else None
    return {
        "condition": condition,
        "sampling_mode": mode,
        "history_budget": len(ids),
        "candidate_capacity": group.capacity,
        "preview_delay": group.delay,
        "selected_indices": list(ids),
        "preview_scores": list(scores) if mode == "preview" else [],
        "preview_release_times": result["release_times"],
        "eviction_trace": result["eviction_trace"],
        "random_seed": seed if mode == "random" else None,
        "evidence_covered": bool(hits) if hits is not None else None,
        "evidence_recall": hits / len(evidence) if hits is not None else None,
    }


def plan(config: Config, episode_id: str, history: History, evidence=None) -> list[dict]:
    """Build the choices once per episode. This step has no model or GPU dependency."""
    n = len(history.images)
    if evidence is not None:
        evidence = indices_for(evidence, n)
        if not evidence:
            raise ValueError("Use None for missing evidence annotations")
    scores = []
    if any(GROUPS[c].mode == "preview" for c in config.conditions):
        scores = preview_scores(history.images, method=config.preview_method,
                                size=config.preview_size)
        if len(scores) != n or not all(isfinite(x) and 0 <= x <= 1 for x in scores):
            raise ValueError("Invalid preview output")
    return [choose(config, c, episode_id, n, scores, history.default_indices, evidence)
            for c in config.conditions]


def equivalent_choices(rows) -> list[list[str]]:
    """Potential duplicate inputs. Never assume two stochastic rollouts agree."""
    by_input = defaultdict(list)
    for row in rows:
        if row["sampling_mode"] != "official":
            by_input[tuple(row["selected_indices"])].append(row["condition"])
    return [group for group in by_input.values() if len(group) > 1]
