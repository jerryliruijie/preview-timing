"""Offline RGB inputs and an intentionally simple wiring test. No robot models."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from .base import History, HistoryUse, Outcome, SelectedHistory


def read_npz(path: Path) -> tuple[History, tuple[int, ...] | None]:
    """One file per paired prefix. Reject unknown keys, pickles and hidden metadata."""
    with np.load(path, allow_pickle=False) as z:
        allowed = {"images", "wrist_images", "states", "timestamps", "instruction",
                   "default_indices", "evidence_indices", "initial_observation_digest"}
        if "images" not in z or set(z.files) - allowed:
            raise ValueError(f"{path.name}: missing images or unexpected NPZ keys")
        aligned = {k: z[k] for k in ("wrist_images", "states", "timestamps") if k in z}
        instruction = z["instruction"].item() if "instruction" in z else ""
        default = z["default_indices"] if "default_indices" in z else None
        evidence = tuple(z["evidence_indices"]) if "evidence_indices" in z else None
        initial = z["initial_observation_digest"].item() if "initial_observation_digest" in z else None
        return History(z["images"], aligned, instruction, default, initial), evidence


def fixture(episode_id: str):
    """A short green flash, a moving gray distractor, and deterministic timestamps."""
    rng = random.Random("robot-preview-fixture-v1/" + episode_id)
    n = rng.choice([79, 80, 81, 83])
    images = np.zeros((n, 64, 64, 3), dtype=np.uint8)
    for i in range(n):
        x = i * 5 % 49
        images[i, 3:15, x:x + 12] = 150
    right = bool(rng.getrandbits(1))
    x = 42 if right else 10
    start = rng.randrange(n - 2)
    evidence = tuple(range(start, start + 3))
    images[start:start + 3, 31:43, x:x + 12] = (10, 225, 10)
    history = History(images, {"timestamps": np.arange(n)}, "Synthetic left/right",
                      tuple(range(0, n, 3)))
    return history, evidence, right


class FixtureAdapter:
    """Hand-coded two-step reader. Its scores have no scientific interpretation."""

    model = "synthetic-green-reader"
    checkpoint = "fixture-v1"

    def load_policy(self):
        pass

    def reset_policy_memory(self, *, seed):
        self._selected = None

    def reset_episode(self, task, episode_id, *, output_dir):
        self._history, _, self._right = fixture(episode_id)

    def get_initial_observations(self):
        return self._history

    def set_history_indices(self, selected: SelectedHistory):
        self._selected = selected

    def execute_episode(self):
        selected = self._selected
        if selected is None:
            selected = self._history.select(self._history.default_indices)
        calls = []
        for _ in range(2):
            calls.append(HistoryUse(selected.indices, len(selected.indices)))
            visible = np.nonzero(selected.images[..., 1] > 200)[2]
        prediction = bool(visible.mean() >= 32) if visible.size else None
        correct = prediction == self._right
        return Outcome(correct, tuple(calls), first_target_correct=correct, episode_steps=2)
