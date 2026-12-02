from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


def require_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _require_positive(name: str, value: object) -> float:
    number = require_finite(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive, got {number}")
    return number


@dataclass(frozen=True)
class AtmosphereParams:
    surface_density: float = 1.0
    scale_height: float = 1.0
    min_density: float = 1e-3

    def __post_init__(self) -> None:
        for name in ("surface_density", "scale_height", "min_density"):
            object.__setattr__(self, name, _require_positive(name, getattr(self, name)))


def _as_finite_array(z: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(z, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("altitude must be finite")
    return values


def density(z: ArrayLike, params: AtmosphereParams) -> float | NDArray[np.float64]:
    altitude = _as_finite_array(z)
    base = params.surface_density * np.exp(-altitude / params.scale_height)
    values = np.maximum(base, params.min_density)
    return float(values) if altitude.ndim == 0 else values
