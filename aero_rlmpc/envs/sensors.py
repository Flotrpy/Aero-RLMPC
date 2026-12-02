from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.dynamics.model import STATE_DIM, as_state


@dataclass(frozen=True)
class SensorModel:
    noise_std: tuple[float, ...]

    def __post_init__(self) -> None:
        std = np.asarray(self.noise_std, dtype=np.float64)
        if std.shape != (STATE_DIM,):
            raise ValueError(f"noise_std must have shape ({STATE_DIM},), got {std.shape}")
        if not np.all(np.isfinite(std)) or np.any(std < 0.0):
            raise ValueError("noise_std must be finite and non-negative")
        object.__setattr__(self, "noise_std", tuple(float(value) for value in std))

    def observe(self, state: ArrayLike, rng: np.random.Generator) -> NDArray[np.float64]:
        noise = rng.standard_normal(STATE_DIM)
        return as_state(state) + np.asarray(self.noise_std) * noise
