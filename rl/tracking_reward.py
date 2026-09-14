"""Small, framework-independent terms for reference-trajectory rewards."""

from __future__ import annotations

import numpy as np


def gaussian_tracking_reward(distance_m: np.ndarray, scale_m: float) -> np.ndarray:
    """Return 1 at zero error and smoothly approach 0 as error grows.

    ``scale_m`` is the error at which the reward falls to approximately 0.37.
    This makes reward shaping interpretable in physical units.
    """
    if scale_m <= 0.0:
        raise ValueError("scale_m must be positive.")
    return np.exp(-np.square(np.asarray(distance_m) / scale_m))
