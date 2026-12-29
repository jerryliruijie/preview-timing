"""JSONL contract, replay of the discrete decisions, and fail-closed input checks."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .adapters.base import AuditError, HistoryUse, Outcome, indices_for
from .config import Config, GROUPS
from .selection import choose

VERSION = 1
METRICS = ("task_success", "first_target_correct", "episode_steps",
           "inference_latency_ms", "gpu_peak_memory_mb", "effective_history_tokens")


def empty_outcome(status, error_stage=None, error_type=None):
    return {**dict.fromkeys(METRICS), "execution_status": status,
            "history_uses": [], "error_stage": error_stage, "error_type": error_type}


def audit_outcome(result: Outcome, row: dict) -> dict:
    """Check the actual pre-action inputs on every call, even after the first."""
    if not isinstance(result, Outcome) or not result.calls:
        raise AuditError("A completed episode needs actual model input records")
    if type(result.success) is not bool or (result.first_target_correct is not None
                                            and type(result.first_target_correct) is not bool):
        raise AuditError("Expected boolean task outcomes")
    calls = []
    for call in result.calls:
        if not isinstance(call, HistoryUse):
            raise AuditError("Missing HistoryUse")
        ids = list(indices_for(call.indices, row["history_length"]))
        if type(call.tokens) is not int or call.tokens < 0 or bool(ids) != bool(call.tokens):
            raise AuditError("Invalid count of unmasked prefix tokens")
        if row["condition"] != "A":
            if ids != row["selected_indices"]:
                raise AuditError("Model accessed different prefix indices")
            if calls and calls[0]["tokens"] != call.tokens:
                raise AuditError("Effective prefix token budget changed within rollout")
        elif not calls and row["selected_indices"] and ids != row["selected_indices"]:
            raise AuditError("Initial input differs from the reported official selection")
        calls.append({"indices": ids, "tokens": call.tokens})
    for value in (result.inference_latency_ms, result.gpu_peak_memory_mb):
        if value is not None and (type(value) not in (int, float)
                                  or not math.isfinite(value) or value < 0):
            raise AuditError("Invalid resource measurement")
    if result.episode_steps is not None and (type(result.episode_steps) is not int
                                              or result.episode_steps < 0):
        raise AuditError("Invalid step count")
    return {
        **empty_outcome("completed"),
        "task_success": result.success,
        "first_target_correct": result.first_target_correct,
        "episode_steps": result.episode_steps,
        "inference_latency_ms": result.inference_latency_ms,
        "gpu_peak_memory_mb": result.gpu_peak_memory_mb,
        "history_uses": calls,
        "effective_history_tokens": calls[0]["tokens"],
    }


def require_same_tokens(panel: list[dict]):
    """Match actual costs of controlled conditions within an episode."""
    counts = {r["effective_history_tokens"] for r in panel
              if r["condition"] not in ("A", "NoHistory")
              and r["execution_status"] == "completed"}
    if len(counts) > 1:
        raise AuditError("Unmatched history token budgets within a pair")


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def verify_record(row: dict):
    """Replay without raw RGB. This verifies the log, not the truth of an adapter."""
    if row["schema_version"] != VERSION or row["source"] not in ("synthetic", "offline", "robot"):
        raise AuditError("Unknown record version or source")
    for key in ("history_digest", "initial_observation_digest"):
        if key == "initial_observation_digest" and row[key] is None:
            continue
        if not re.fullmatch("[0-9a-f]{64}", row[key]):
            raise AuditError(f"Expected SHA-256 for {key}")
    n = row["history_length"]
    if type(n) is not int or n <= 0:
        raise AuditError("Invalid history length")
    cfg = Config(**row["run_config"])
    if any(row[k] != getattr(cfg, k) for k in ("experiment_id", "task", "preview_method",
                                               "preview_size", "threshold", "selection_seed",
                                               "model_seed")):
        raise AuditError("Record configuration changed")
    if row["condition"] not in cfg.conditions:
        raise AuditError("Condition outside the configured panel")
    scores = row["preview_scores"]
    if GROUPS[row["condition"]].mode == "preview":
        if len(scores) != n or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in scores):
            raise AuditError("Expected one normalized score per frame")
    default = row["default_indices"]
    evidence = row["evidence_indices"]
    for value in (default, evidence):
        if value is not None:
            if not value:
                raise AuditError("Use null for unknown indices")
            indices_for(value, n)
    expected = choose(cfg, row["condition"], row["episode_id"], n, scores, default, evidence)
    for k, value in expected.items():
        if row[k] != value:
            raise AuditError(f"Selection replay mismatch in {k}")
    status = row["execution_status"]
    wall = row["execution_wall_ms"]
    if row["source"] == "robot" and status == "completed":
        if type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0:
            raise AuditError("Invalid rollout wall time")
    elif wall is not None:
        raise AuditError("Only completed robot runs report rollout wall time")
    if (status == "skipped") != (row["source"] == "offline"):
        raise AuditError("Only offline selection can have skipped scores")
    if status == "completed":
        result = Outcome(
            row["task_success"], tuple(HistoryUse(**call) for call in row["history_uses"]),
            row["first_target_correct"], row["episode_steps"],
            row["inference_latency_ms"], row["gpu_peak_memory_mb"],
        )
        if any(row[k] != value for k, value in audit_outcome(result, row).items()):
            raise AuditError("Malformed execution record")
    elif status not in ("skipped", "timeout", "error") or any(row[k] is not None for k in METRICS) or row["history_uses"]:
        raise AuditError("Failure or offline record must have null outcomes")


def read_records(path: str | Path) -> list[dict]:
    """Read a single run. Revalidate pair integrity and exact panel membership."""
    records = []
    panels = {}
    with Path(path).open(encoding="utf8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                verify_record(row)
                for k in ("episode_id", "model", "checkpoint"):
                    if not isinstance(row[k], str) or not row[k].strip():
                        raise AuditError(f"Invalid {k}")
                if records and any(row[k] != records[0][k] for k in
                                   ("run_config", "source", "model", "checkpoint")):
                    raise AuditError("Mixed experiments in one file")
                panels.setdefault(row["episode_id"], []).append(row)
                records.append(row)
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                raise AuditError(f"Invalid JSONL row {i}: {exc}") from exc
    if not records:
        raise AuditError("No episodes in log")
    for episode_id, rows in panels.items():
        expected = sorted(rows[0]["run_config"]["conditions"])
        if sorted(r["condition"] for r in rows) != expected:
            raise AuditError(f"Incomplete or duplicate conditions at {episode_id}")
        for k in ("history_length", "history_digest", "initial_observation_digest",
                  "evidence_indices", "default_indices"):
            if any(r[k] != rows[0][k] for r in rows):
                raise AuditError(f"Unpaired {k} at {episode_id}")
        streams = [r["preview_scores"] for r in rows if r["sampling_mode"] == "preview"]
        if any(s != streams[0] for s in streams):
            raise AuditError("Preview scores changed across paired runs")
        require_same_tokens(rows)
    return records
