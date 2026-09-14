"""The WP4-to-WP5 reference-trajectory contract.

The format deliberately stores task-space quantities rather than policy
actions.  It can therefore be consumed by residual RL, direct PPO, behaviour
cloning, or trajectory optimisation without changing the perception pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


REQUIRED_FIELDS = (
    "time_s",
    "tcp_pos_m",
    "tcp_quat_wxyz",
    "gripper_width_m",
    "object_pos_m",
    "object_quat_wxyz",
    "phase",
)


@dataclass(frozen=True)
class ReferenceTrajectory:
    """A uniformly ordered, base-frame demonstration for one manipulation episode."""

    time_s: np.ndarray
    tcp_pos_m: np.ndarray
    tcp_quat_wxyz: np.ndarray
    gripper_width_m: np.ndarray
    object_pos_m: np.ndarray
    object_quat_wxyz: np.ndarray
    phase: np.ndarray

    def __post_init__(self) -> None:
        count = len(self.time_s)
        if count < 2 or self.time_s.ndim != 1 or not np.all(np.diff(self.time_s) > 0.0):
            raise ValueError("time_s must be a strictly increasing vector with at least two samples.")
        expected = {
            "tcp_pos_m": (count, 3),
            "tcp_quat_wxyz": (count, 4),
            "gripper_width_m": (count,),
            "object_pos_m": (count, 3),
            "object_quat_wxyz": (count, 4),
            "phase": (count,),
        }
        for field, shape in expected.items():
            if getattr(self, field).shape != shape:
                raise ValueError(f"{field} must have shape {shape}, got {getattr(self, field).shape}.")
        if not np.all((0.0 <= self.gripper_width_m) & (self.gripper_width_m <= 0.085)):
            raise ValueError("gripper_width_m must be in [0, 0.085].")
        for field in ("tcp_quat_wxyz", "object_quat_wxyz"):
            norms = np.linalg.norm(getattr(self, field), axis=1)
            if not np.allclose(norms, 1.0, atol=1e-3):
                raise ValueError(f"{field} must contain unit quaternions in wxyz order.")

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceTrajectory":
        """Load a validated ``reference.npz`` written by WP4."""
        with np.load(path) as archive:
            missing = set(REQUIRED_FIELDS).difference(archive.files)
            if missing:
                raise ValueError(f"Reference file is missing fields: {sorted(missing)}")
            return cls(**{field: archive[field] for field in REQUIRED_FIELDS})

    def save(self, path: str | Path) -> None:
        """Write the portable NPZ representation expected by WP5."""
        np.savez_compressed(path, **{field: getattr(self, field) for field in REQUIRED_FIELDS})

    def sample_index(self, time_s: float) -> int:
        """Return the nearest valid reference frame for an environment time."""
        return int(np.clip(np.searchsorted(self.time_s, time_s, side="left"), 0, len(self.time_s) - 1))
