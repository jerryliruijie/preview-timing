"""Selection decisions in the original pre-action clock, indexed from zero."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from numbers import Integral, Real
from random import Random

import numpy as np

from .previews import _check_preview, _iter_previews


def _integer(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _unit(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and in [0,1]")
    return float(value)


class PreviewSelector:
    """Online selection over a known prefix length, without unreleased scores.

    Call step once per incoming frame t. Supply only score[t - preview_delay]
    once t >= preview_delay. Before then, call step() with no score. Store
    the raw frames separately, retaining the returned survivors and locks.

    Each trace entry records the released index and score even when stale.
    survivors are the pending indices after the step, in priority order.
    evicted includes candidates discarded on block closure. locked is the
    single index committed on this step or None. No post-prefix flush occurs.
    """

    def __init__(self, length: int, *, history_budget: int = 8,
                 candidate_capacity: int = 1, preview_delay: int = 0,
                 threshold: float = 0.01):
        self.length = _integer("length", length, 1)
        self.budget = _integer("history_budget", history_budget, 1)
        if self.budget > self.length:
            raise ValueError("history_budget cannot exceed length")
        self.capacity = _integer("candidate_capacity", candidate_capacity, 1)
        self.delay = _integer("preview_delay", preview_delay, 0)
        self.threshold = _unit("threshold", threshold)
        self._pending: dict[int, int] = {}
        self._selected: list[int] = []
        self._trace: list[dict] = []

    def step(self, released_score: float | None = None) -> dict:
        """Admit the current arrival, apply the due preview, then prune and lock."""
        t = len(self._trace)
        if t >= self.length:
            raise RuntimeError("History already complete")
        due = t - self.delay
        released = []
        score = None
        if due >= 0:
            score = _unit("released_score", released_score)
            released.append({"index": due, "score": score})
        elif released_score is not None:
            raise ValueError("No preview is due yet")

        # Priorities 0, 1 and 2 mean high, unknown and low. A late score
        # can update a retained index but cannot reinsert a lost frame.
        self._pending[t] = 1
        if score is not None and due in self._pending:
            self._pending[due] = 0 if score >= self.threshold else 2
        ranked = sorted(self._pending, key=lambda i: (self._pending[i], i))
        block = len(self._selected)
        stop = (block + 1) * self.length // self.budget
        if t + 1 == stop:
            locked = ranked[0]
            self._selected.append(locked)
            survivors, evicted = [], ranked[1:]
        else:
            locked = None
            survivors, evicted = ranked[:self.capacity], ranked[self.capacity:]
        self._pending = {i: self._pending[i] for i in survivors}
        entry = {
            "t": t, "block": block, "released": released, "survivors": survivors,
            "evicted": evicted, "locked": locked, "candidate_capacity": self.capacity,
        }
        self._trace.append(entry)
        return entry

    def result(self) -> dict:
        """Return the complete trace and nominal release times, including late ones."""
        if len(self._trace) != self.length:
            raise RuntimeError("History is incomplete")
        return {
            "selected_indices": self._selected.copy(),
            "release_times": [i + self.delay for i in range(self.length)],
            "eviction_trace": self._trace.copy(),
        }


def _run(length, scores: Iterator[float] | None, *, history_budget, candidate_capacity,
         preview_delay, sampling_mode, seed, threshold) -> dict:
    seed = _integer("seed", seed, 0)
    selector = PreviewSelector(length, history_budget=history_budget,
                               candidate_capacity=candidate_capacity,
                               preview_delay=preview_delay, threshold=threshold)
    n, budget = selector.length, selector.budget
    if not isinstance(sampling_mode, str):
        raise ValueError("sampling_mode must be a string")
    if sampling_mode == "preview":
        if scores is None:
            raise ValueError("preview mode requires preview_scores or RGB frames")
        for t in range(n):
            selector.step(next(scores) if t >= selector.delay else None)
        return selector.result()
    if sampling_mode == "uniform":
        bounds = [j * n // budget for j in range(budget + 1)]
        indices = [(start + stop) // 2 for start, stop in zip(bounds, bounds[1:])]
    elif sampling_mode == "random":
        indices = sorted(Random(seed).sample(range(n), budget))
    elif sampling_mode == "latest":
        indices = list(range(n - budget, n))
    else:
        raise ValueError("Unknown sampling_mode")
    return {"selected_indices": indices, "release_times": [], "eviction_trace": []}


def select_indices(length: int, preview_scores: Sequence[float] | None = None, *,
                   history_budget: int = 8, candidate_capacity: int = 1,
                   preview_delay: int = 0, sampling_mode: str = "preview",
                   seed: int = 0, threshold: float = 0.01) -> dict:
    """Select chronological IDs from a sized score sequence or a baseline.

    Only due scores are fetched and validated. Uniform takes the upper
    middle index of each half-open block [floor(j*T/B), floor((j+1)*T/B)).
    Random samples globally without replacement using a local Python RNG.
    """
    n = _integer("length", length, 1)
    scores = None
    if preview_scores is not None:
        if isinstance(preview_scores, np.ndarray) and preview_scores.ndim != 1:
            raise ValueError("Expected a one-dimensional score sequence")
        if len(preview_scores) != n:
            raise ValueError("Expected one preview score per frame")
        scores = (preview_scores[i] for i in range(n))
    return _run(n, scores, history_budget=history_budget, candidate_capacity=candidate_capacity,
                preview_delay=preview_delay, sampling_mode=sampling_mode, seed=seed,
                threshold=threshold)


def select_history(frames: Sequence[np.ndarray], preview_scores: Sequence[float] | None = None,
                   *, history_budget: int = 8, candidate_capacity: int = 1,
                   preview_delay: int = 0, sampling_mode: str = "preview",
                   seed: int = 0, preview_method: str = "difference",
                   threshold: float = 0.01, size: int = 64) -> dict:
    """Use supplied scores or compute each RGB preview lazily at release.

    Array metadata is checked even if no frame is scored. Other sequences
    require only length and the RGB items actually consumed by the preview.
    """
    _check_preview(preview_method, size)
    if isinstance(frames, np.ndarray) and (
        frames.ndim != 4 or frames.shape[-1] != 3
        or frames.dtype != np.uint8 or min(frames.shape) == 0
    ):
        raise ValueError("Expected nonempty uint8 RGB [T,H,W,3]")
    options = dict(history_budget=history_budget, candidate_capacity=candidate_capacity,
                   preview_delay=preview_delay, sampling_mode=sampling_mode, seed=seed,
                   threshold=threshold)
    if preview_scores is not None or sampling_mode != "preview":
        return select_indices(len(frames), preview_scores, **options)
    return _run(len(frames), _iter_previews(frames, preview_method, size), **options)
