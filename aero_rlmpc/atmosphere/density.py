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
class AnomalyLayer:
    amplitude: float
    center: float
    width: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "amplitude", require_finite("amplitude", self.amplitude))
        object.__setattr__(self, "center", require_finite("center", self.center))
        object.__setattr__(self, "width", _require_positive("width", self.width))


@dataclass(frozen=True)
class AtmosphereParams:
    surface_density: float = 1.0
    scale_height: float = 1.0
    layers: tuple[AnomalyLayer, ...] = ()
    min_density: float = 1e-3

    def __post_init__(self) -> None:
        for name in ("surface_density", "scale_height", "min_density"):
            object.__setattr__(self, name, _require_positive(name, getattr(self, name)))
        layers = tuple(self.layers)
        for layer in layers:
            if not isinstance(layer, AnomalyLayer):
                raise TypeError(f"layers must contain AnomalyLayer, got {type(layer).__name__}")
        object.__setattr__(self, "layers", layers)


def _as_finite_array(z: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(z, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("altitude must be finite")
    return values


def _components(
    altitude: NDArray[np.float64], params: AtmosphereParams
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    base = params.surface_density * np.exp(-altitude / params.scale_height)
    bump = np.zeros_like(altitude)
    bump_slope = np.zeros_like(altitude)
    for layer in params.layers:
        offset = altitude - layer.center
        term = layer.amplitude * np.exp(-(offset**2) / (2.0 * layer.width**2))
        bump = bump + term
        bump_slope = bump_slope - term * offset / layer.width**2
    return base, bump, bump_slope


def density(z: ArrayLike, params: AtmosphereParams) -> float | NDArray[np.float64]:
    altitude = _as_finite_array(z)
    base, bump, _ = _components(altitude, params)
    values = np.maximum(base * (1.0 + bump), params.min_density)
    return float(values) if altitude.ndim == 0 else values


def density_gradient(z: ArrayLike, params: AtmosphereParams) -> float | NDArray[np.float64]:
    altitude = _as_finite_array(z)
    base, bump, bump_slope = _components(altitude, params)
    unclipped = base * (1.0 + bump)
    slope = base * (bump_slope - (1.0 + bump) / params.scale_height)
    values = np.where(unclipped > params.min_density, slope, 0.0)
    return float(values) if altitude.ndim == 0 else values
