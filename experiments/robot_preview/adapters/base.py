"""Only the runner and the observation adapter can access the original prefix.

Do not forward the History, scoring annotations, selection mode, preview scores,
or condition ID to the model. Hook the actual input builder to report HistoryUse.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np


class AuditError(ValueError):
    """The run violates the controlled input contract. Abort all comparisons."""


class InferenceError(RuntimeError):
    """An isolated policy call failed."""


class SimulationError(RuntimeError):
    """An isolated simulator step failed."""


def observation_digest(*arrays, instruction=""):
    """Stable hash of an ordered sequence of named numeric input arrays."""
    h = hashlib.sha256()

    def add(data):
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)

    add(instruction.encode("utf8"))
    for k, arr in arrays:
        if arr.dtype.kind not in "buif" or arr.size == 0:
            raise ValueError("Expected non-empty numeric observations")
        add(json.dumps([k, arr.shape, arr.dtype.str]).encode("ascii"))
        add(memoryview(np.ascontiguousarray(arr)).cast("B"))
    return h.hexdigest()


def indices_for(indices, length: int) -> tuple[int, ...]:
    """Preserve the original time base. No duplicates or implicit reordering."""
    raw = tuple(indices)
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in raw):
        raise AuditError("Indices must be integers")
    ids = tuple(map(int, raw))
    if ids != tuple(sorted(set(ids))) or any(i < 0 or i >= length for i in ids):
        raise AuditError("Indices must be strictly increasing within the prefix")
    return ids


@dataclass(frozen=True)
class SelectedHistory:
    indices: tuple[int, ...]
    history_length: int
    images: np.ndarray
    aligned: dict[str, np.ndarray]


@dataclass(frozen=True)
class History:
    images: np.ndarray
    # All other real input channels, aligned to the same pre-action clock.
    aligned: dict[str, np.ndarray] = field(default_factory=dict)
    instruction: str = ""
    # Official initial selection, required for the controlled diagnostic.
    default_indices: tuple[int, ...] | None = None
    initial_observation_digest: str | None = None

    def __post_init__(self):
        if (not isinstance(self.images, np.ndarray) or self.images.ndim != 4
                or self.images.shape[-1] != 3 or self.images.dtype != np.uint8
                or min(self.images.shape) == 0):
            raise ValueError("Pre-action RGB must be a nonempty uint8 [T,H,W,3] array")
        if not isinstance(self.instruction, str):
            raise ValueError("instruction must be text")
        for key, arr in self.aligned.items():
            if (key not in ("wrist_images", "states", "timestamps")
                    or not isinstance(arr, np.ndarray) or arr.ndim < 1
                    or arr.size == 0 or len(arr) != len(self.images) or arr.dtype.kind not in "buif"
                    or not np.isfinite(arr).all()):
                raise ValueError(f"Invalid synchronized array {key!r}")
        if (self.initial_observation_digest is not None
                and not re.fullmatch("[0-9a-f]{64}", self.initial_observation_digest)):
            raise ValueError("Invalid execution-start digest")
        if self.default_indices is not None:
            ids = indices_for(self.default_indices, len(self.images))
            if not ids:
                raise ValueError("An official initial selection cannot be empty")
            object.__setattr__(self, "default_indices", ids)

    def digest(self) -> str:
        """Hash actual observations, shapes, dtypes and instruction, never GT."""
        return observation_digest(("images", self.images), *sorted(self.aligned.items()),
                                  instruction=self.instruction)

    def select(self, indices) -> SelectedHistory:
        ids = indices_for(indices, len(self.images))
        index = np.asarray(ids, dtype=np.intp)

        def take(arr):
            # A slice could leave the whole prefix reachable via ndarray.base.
            return np.take(arr, index, axis=0).copy(order="C")

        return SelectedHistory(ids, len(self.images), take(self.images),
                               {k: take(arr) for k, arr in self.aligned.items()})


@dataclass(frozen=True)
class HistoryUse:
    """Actual pre-action IDs and valid pre-action visual tokens in ONE model call."""
    indices: tuple[int, ...]
    tokens: int


@dataclass(frozen=True)
class Outcome:
    success: bool
    calls: tuple[HistoryUse, ...]
    first_target_correct: bool | None = None
    episode_steps: int | None = None
    inference_latency_ms: float | None = None
    gpu_peak_memory_mb: float | None = None


class Adapter(Protocol):
    """Trusted in-process integration. Internal state isolation is adapter-owned."""

    model: str
    checkpoint: str

    def load_policy(self) -> None:
        """Load frozen weights once. Pass model-specific settings to the constructor."""
        ...

    def reset_policy_memory(self, *, seed: int) -> None:
        """Clear history features, latents, KV state, action queues and RNG state."""
        ...

    def reset_episode(self, task: str, episode_id: str, *, output_dir: Path) -> None:
        """Reset simulator to a reproducible initial state with isolated outputs."""
        ...

    def get_initial_observations(self) -> History:
        """Do not prefill the model from this prefix."""
        ...

    def set_history_indices(self, selected: SelectedHistory) -> None:
        """Install the locked prefix for every subsequent query, including empty."""
        ...

    def execute_episode(self) -> Outcome:
        """If set_history_indices was not called, use the unmodified official path."""
        ...
