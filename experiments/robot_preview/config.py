"""One controlled intervention per condition. The protocol fixes the group labels."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Condition:
    mode: str
    capacity: int | None = None
    delay: int | None = None


GROUPS = {
    "A": Condition("official"),
    "B": Condition("uniform"),
    "C": Condition("random"),
    "D": Condition("latest"),
    **{name: Condition("preview", k, delay)
       for k, names in ((1, "EFGH"), (2, "IJKL"))
       for name, delay in zip(names, (0, 1, 2, 4))},
    "Full": Condition("full"),
    "NoHistory": Condition("none"),
    "EvidenceRemoved": Condition("removed"),
}
DIAGNOSTICS = {"Full", "NoHistory", "EvidenceRemoved"}
CONFIGS = Path(__file__).with_name("configs")


@dataclass(frozen=True)
class Config:
    experiment_id: str
    task: str
    conditions: tuple[str, ...]
    history_budget: int = 8
    preview_method: str = "visibility"
    threshold: float = 0.01
    preview_size: int = 64
    model_seed: int = 7
    selection_seed: int = 17

    def __post_init__(self):
        for key in ("experiment_id", "task"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Expected a nonempty {key}")
        if not isinstance(self.conditions, (tuple, list)) or not self.conditions:
            raise ValueError("conditions must be a non-empty list")
        object.__setattr__(self, "conditions", tuple(self.conditions))
        if (any(c not in GROUPS for c in self.conditions)
                or len(set(self.conditions)) != len(self.conditions)):
            raise ValueError("Unknown or duplicate condition")
        if DIAGNOSTICS.intersection(self.conditions) and set(self.conditions) - DIAGNOSTICS:
            raise ValueError("Use a separate panel for the history diagnostic")
        for key in ("history_budget", "preview_size", "selection_seed", "model_seed"):
            value = getattr(self, key)
            if type(value) is not int or value < (0 if key.endswith("_seed") else 1):
                raise ValueError(f"Invalid {key}")
        if self.preview_method not in ("visibility", "difference"):
            raise ValueError("Expected visibility or difference")
        if (type(self.threshold) not in (int, float) or not math.isfinite(self.threshold)
                or not 0 <= self.threshold <= 1):
            raise ValueError("threshold must be in [0,1]")

    def snapshot(self):
        return {**asdict(self), "conditions": list(self.conditions),
                "groups": {n: asdict(GROUPS[n]) for n in self.conditions}}


def load_config(path: str | Path) -> Config:
    """Accept either a bundled profile name or a path to a JSON config."""
    if path in ("baseline", "diagnostic", "pilot", "full"):
        path = CONFIGS / f"{path}.json"
    return Config(**json.loads(Path(path).read_text(encoding="utf-8-sig")))
