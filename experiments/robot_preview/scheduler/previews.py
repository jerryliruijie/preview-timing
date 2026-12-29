"""Low-resolution preview signals derived only from the observed RGB stream."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from numbers import Integral

import numpy as np
from PIL import Image


def _check_preview(method: str, size: int) -> None:
    if not isinstance(method, str) or method not in ("difference", "visibility"):
        raise ValueError("method must be 'difference' or 'visibility'")
    if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
        raise ValueError("size must be a positive integer")


def _thumbnail(frame: np.ndarray, size: int) -> np.ndarray:
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[-1] != 3
            or frame.dtype != np.uint8 or min(frame.shape) == 0):
        raise ValueError("Expected nonempty uint8 RGB [H,W,3]")
    image = Image.fromarray(frame).resize((int(size), int(size)), Image.Resampling.BOX)
    # Signed arithmetic keeps 0 - 255 from wrapping around to 1.
    return np.asarray(image, dtype=np.int16)


def _score(current: np.ndarray, previous: np.ndarray | None, method: str) -> float:
    if method == "visibility":
        red, green, blue = current.transpose(2, 0, 1)
        return float(((green >= 128) & (green - red >= 40) & (green - blue >= 40)).mean())
    if previous is None:
        return 0.0
    return float(np.abs(current - previous).mean() / 255.0)


def compute_preview(frame: np.ndarray, previous_frame: np.ndarray | None = None, *,
                    method: str = "difference", size: int = 64) -> float:
    """Resize uint8 HWC RGB to size x size with Pillow BOX before scoring.

    Difference is mean absolute RGB change / 255, zero for the first frame.
    Visibility counts the fraction of pixels with G >= 128, G-R >= 40 and
    G-B >= 40. This fixed colour heuristic can also detect green distractors.
    """
    _check_preview(method, size)
    current = _thumbnail(frame, size)
    previous = None if previous_frame is None else _thumbnail(previous_frame, size)
    return _score(current, previous, method)


def _iter_previews(frames: Iterable[np.ndarray], method: str, size: int) -> Iterator[float]:
    previous = None
    for frame in frames:
        current = _thumbnail(frame, size)
        yield _score(current, previous, method)
        previous = current


def preview_scores(frames: Iterable[np.ndarray], *, method: str = "difference",
                   size: int = 64) -> list[float]:
    """Compute one scalar per frame, retaining just the previous thumbnail."""
    _check_preview(method, size)
    return list(_iter_previews(frames, method, size))
