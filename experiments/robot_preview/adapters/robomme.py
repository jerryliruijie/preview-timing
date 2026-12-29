"""Pure array utilities for RoboMME exports. No simulator or model imports.

These helpers assume original, contiguous buffer indices. For a physically
compacted store the adapter must translate IDs while preserving source times.
See UPSTREAM.md for the inspected upstream version and integration boundaries.
"""
from pathlib import Path

import numpy as np

from .base import AuditError, History, SelectedHistory, indices_for, observation_digest


def _slots(value, name):
    if type(value) is not int or value < 1:
        raise AuditError(f"Invalid {name}")


def from_pre_traj(pre_traj: dict, *, total_slots: int) -> History:
    """Convert EnvRunner.get_init_obs(). The final observation starts execution.

    total_slots is the *actual* token budget divided by tokens per frame across
    views. The reference evenly spaced selection includes the current frame.
    Only indices strictly before exec_start_idx are eligible for the diagnostic.
    """
    _slots(total_slots, "total_slots")
    images = np.asarray(pre_traj["images"])
    start = len(images) - 1
    if start <= 0 or total_slots < 2:
        raise ValueError("Need a prefix plus a separate execution-start frame")
    aligned = {}
    initial = [("images", images[start])]
    for key in ("states", "wrist_images"):
        values = np.asarray(pre_traj[key])
        if len(values) != len(images):
            raise ValueError(f"Misaligned {key}")
        aligned[key] = values[:start].copy()
        initial.append((key, np.asarray(values[start])))
    ids = np.linspace(0, start, min(start + 1, total_slots), dtype=np.int32)
    return History(images[:start].copy(), aligned, pre_traj["task_goal"],
                   tuple(int(i) for i in ids if i < start), observation_digest(*initial))


def export_npz(path: Path, history: History, *, evidence_indices=None):
    """Save a pre-action prefix for offline planning. Never overwrite an export."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Expected a .npz destination")
    if history.aligned.keys() - {"states", "wrist_images", "timestamps"}:
        raise ValueError("Unexpected auxiliary arrays")
    data = {"images": history.images, **history.aligned, "instruction": history.instruction}
    if history.default_indices is not None:
        data["default_indices"] = history.default_indices
    if history.initial_observation_digest is not None:
        data["initial_observation_digest"] = history.initial_observation_digest
    if evidence_indices is not None:
        data["evidence_indices"] = indices_for(evidence_indices, len(history.images))
        if not data["evidence_indices"]:
            raise ValueError("Omit evidence_indices if annotations are unavailable")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)


def gather_indices(selected: SelectedHistory, *, step_idx: int,
                   total_slots: int, prefix_slots: int) -> list[int]:
    """Proposed controlled full-index gather, called at EVERY inference.

    Reserve the same prefix_slots even in NoHistory. Admit the same number of
    recent execution frames across arms at a given step, including the current
    one. At least one live slot is necessary. Group A bypasses this helper.
    """
    _slots(prefix_slots, "prefix_slots")
    _slots(total_slots, "total_slots")
    start = selected.history_length
    if not isinstance(step_idx, (int, np.integer)) or isinstance(step_idx, bool) or step_idx < start:
        raise AuditError("No live observation available")
    if total_slots <= prefix_slots or len(selected.indices) not in (0, prefix_slots):
        raise AuditError("Check locked history and reserve at least one live slot")
    ids = indices_for(selected.indices, start)
    end = int(step_idx) + 1
    return list(ids) + list(range(max(start, end - (total_slots - prefix_slots)), end))
