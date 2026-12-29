"""Paired experiments with a frozen adapter or an offline directory of RGB prefixes."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import platform
from time import perf_counter
from typing import Iterable, Mapping, Sequence

import numpy as np
import PIL

from .adapters import Adapter, AuditError, History, InferenceError, SimulationError
from .adapters.base import indices_for
from .adapters.fixtures import FixtureAdapter, fixture, read_npz
from .analysis import write_report
from .config import Config
from .records import (VERSION, audit_outcome, empty_outcome, encode,
                      read_records, require_same_tokens, verify_record)
from .selection import equivalent_choices, plan


def _write(path: Path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def _run(config: Config, episode_ids, output_dir, *, source: str,
         adapter: Adapter | None = None, inputs=None, annotations=None):
    ids = list(episode_ids)
    if (not ids or any(not isinstance(i, str) or not i.strip() for i in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("Provide unique non-empty string episode IDs")
    if annotations is not None and any(not isinstance(k, str) for k in annotations):
        raise ValueError("Annotation IDs must be strings matching episode IDs")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    meta = {"source": source, "schema_version": VERSION, "episode_ids": ids,
            "config": config.snapshot(), "python": platform.python_version(),
            "pillow": PIL.__version__, "numpy": np.__version__}
    if adapter is not None:
        adapter.load_policy()
    model = adapter.model if adapter else "no-policy"
    checkpoint = adapter.checkpoint if adapter else "no-checkpoint"
    if any(not isinstance(x, str) or not x.strip() for x in (model, checkpoint)):
        raise ValueError("Identify both model and checkpoint")
    _write(root / "manifest.json", {**meta, "model": model, "checkpoint": checkpoint})
    log = root / "episodes.jsonl"
    duplicates = {}
    stage = "prepare"
    with log.open("x", encoding="utf8", newline="\n") as stream:
        for number, episode_id in enumerate(ids):
            panel = []
            for j, name in enumerate(config.conditions):
                try:
                    stage = "reset"
                    if adapter is not None:
                        # Never use user-supplied episode IDs as directory names.
                        out = root / "rollouts" / name / f"{number:05}"
                        out.mkdir(parents=True)
                        adapter.reset_policy_memory(seed=config.model_seed)
                        adapter.reset_episode(config.task, episode_id, output_dir=out)
                        stage = "observations"
                        history = adapter.get_initial_observations()
                        if j == 0:
                            evidence = (annotations or {}).get(episode_id)
                    elif j == 0:
                        stage = "npz"
                        history, evidence = read_npz(inputs[episode_id])
                    if not isinstance(history, History):
                        raise AuditError("Adapter must return a History")
                    stage = "pairing"
                    if j == 0:
                        digest = history.digest()
                        initial = history.initial_observation_digest
                        default = history.default_indices
                        n = len(history.images)
                        if evidence is not None:
                            evidence = indices_for(evidence, n)
                        stage = "selection"
                        choices = plan(config, episode_id, history, evidence)
                        duplicates[episode_id] = equivalent_choices(choices)
                    elif adapter is not None:
                        if (history.digest() != digest or history.default_indices != default
                                or history.initial_observation_digest != initial):
                            raise AuditError("Initial conditions changed after reset")
                    row = {
                        "schema_version": VERSION, "source": source, "model": model,
                        "checkpoint": checkpoint, "episode_id": episode_id,
                        "run_config": asdict(config), "history_digest": digest,
                        "initial_observation_digest": initial,
                        "history_length": n,
                        "execution_wall_ms": None,
                        "default_indices": list(default) if default is not None else None,
                        "evidence_indices": list(evidence) if evidence is not None else None,
                        **{k: getattr(config, k) for k in (
                            "experiment_id", "task", "model_seed", "selection_seed",
                            "preview_method", "preview_size", "threshold")},
                        **choices[j],
                    }
                    if adapter is None:
                        row.update(empty_outcome("skipped"))
                    else:
                        stage = "history_install"
                        if name != "A":
                            adapter.set_history_indices(history.select(row["selected_indices"]))
                        stage = "execution"
                        started = perf_counter()
                        try:
                            outcome = adapter.execute_episode()
                        except AuditError:
                            raise
                        except Exception as exc:
                            # These statuses never enter the success denominator.
                            status = "timeout" if isinstance(exc, TimeoutError) else "error"
                            if isinstance(exc, InferenceError):
                                stage = "inference"
                            elif isinstance(exc, SimulationError):
                                stage = "simulator"
                            row.update(empty_outcome(status, stage, type(exc).__name__))
                        else:
                            elapsed = perf_counter() - started
                            stage = "history_audit"
                            row.update(audit_outcome(outcome, row))
                            if source == "robot":
                                row["execution_wall_ms"] = elapsed * 1000
                    stage = "validation"
                    verify_record(row)
                    panel.append(row)
                    require_same_tokens(panel)
                    stream.write(encode(row) + "\n")
                    stream.flush()
                except Exception as exc:
                    # Abort on setup, pairing or access violations. A partial log is
                    # diagnostic only. Do not generate an apparently complete report.
                    _write(root / "aborted.json", {"episode_id": episode_id, "condition": name,
                                                   "stage": stage, "error": type(exc).__name__})
                    raise
    _write(root / "equal_inputs.json", duplicates)
    return analyze_run(root)


def analyze_run(run_dir: str | Path):
    """Recheck a completed log against the original plan before reporting."""
    path = Path(run_dir)
    if (path / "aborted.json").exists():
        raise AuditError("This run aborted. Inspect aborted.json and use a new directory")
    meta = json.loads((path / "manifest.json").read_text("utf8"))
    records = read_records(path / "episodes.jsonl")
    ids = list(dict.fromkeys(row["episode_id"] for row in records))
    row = records[0]
    if (ids != meta["episode_ids"]
            or Config(**row["run_config"]).snapshot() != meta["config"]
            or any(row[k] != meta[k] for k in ("source", "model", "checkpoint", "schema_version"))):
        raise AuditError("Manifest and data disagree")
    return write_report(records, path)


def run_panel(adapter: Adapter, config: Config, episode_ids: Iterable[str],
              output_dir: str | Path, *,
              annotations: Mapping[str, Sequence[int]] | None = None):
    """Public entry for real robot adapters. Supply GT separately for diagnostics."""
    if isinstance(adapter, FixtureAdapter) or adapter is None:
        raise ValueError("Use the synthetic or offline entry point for non-robot checks")
    return _run(config, episode_ids, output_dir, source="robot",
                adapter=adapter, annotations=annotations)


def run_synthetic(config: Config, episodes: int, output_dir: str | Path):
    ids = [f"synthetic-{i:04}" for i in range(episodes)]
    return _run(config, ids, output_dir, source="synthetic", adapter=FixtureAdapter(),
                annotations={i: fixture(i)[1] for i in ids})


def run_offline(config: Config, input_dir: str | Path, output_dir: str | Path,
                limit: int | None = None):
    """No model is called. IDs are NPZ stems in lexical order."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    paths = sorted(Path(input_dir).glob("*.npz"))[:limit]
    if not paths:
        raise ValueError("No .npz videos found")
    inputs = {p.stem: p for p in paths}
    return _run(config, inputs.keys(), output_dir, source="offline", inputs=inputs)
