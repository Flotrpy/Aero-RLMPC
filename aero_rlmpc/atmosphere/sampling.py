from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from aero_rlmpc.atmosphere.density import AnomalyLayer, AtmosphereParams, require_finite


def _require_range(name: str, value: object) -> tuple[float, float]:
    if not isinstance(value, tuple | list) or len(value) != 2:
        raise ValueError(f"{name} must be a (low, high) pair, got {value!r}")
    low = require_finite(f"{name}[0]", value[0])
    high = require_finite(f"{name}[1]", value[1])
    if low > high:
        raise ValueError(f"{name} must satisfy low <= high, got ({low}, {high})")
    return low, high


def _require_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


@dataclass(frozen=True)
class RelativeRange:
    min_magnitude: float = 0.0
    max_magnitude: float = 0.0

    def __post_init__(self) -> None:
        low = require_finite("min_magnitude", self.min_magnitude)
        high = require_finite("max_magnitude", self.max_magnitude)
        if not 0.0 <= low <= high:
            raise ValueError(f"magnitudes must satisfy 0 <= min <= max, got ({low}, {high})")
        object.__setattr__(self, "min_magnitude", low)
        object.__setattr__(self, "max_magnitude", high)

    def sample(self, rng: np.random.Generator) -> float:
        magnitude = rng.uniform(self.min_magnitude, self.max_magnitude)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        return float(sign * magnitude)

    def contains(self, value: float) -> bool:
        return self.min_magnitude <= abs(value) <= self.max_magnitude


@dataclass(frozen=True)
class LayerSampling:
    count_min: int = 0
    count_max: int = 0
    amplitude: RelativeRange = RelativeRange()
    center_range: tuple[float, float] = (0.2, 2.0)
    width_range: tuple[float, float] = (0.1, 0.3)

    def __post_init__(self) -> None:
        count_min = _require_count("count_min", self.count_min)
        count_max = _require_count("count_max", self.count_max)
        if not 0 <= count_min <= count_max:
            raise ValueError(f"counts must satisfy 0 <= min <= max, got ({count_min}, {count_max})")
        if not isinstance(self.amplitude, RelativeRange):
            raise TypeError(f"amplitude must be RelativeRange, got {type(self.amplitude).__name__}")
        width = _require_range("width_range", self.width_range)
        if width[0] <= 0.0:
            raise ValueError(f"width_range must be positive, got {width}")
        object.__setattr__(self, "count_min", count_min)
        object.__setattr__(self, "count_max", count_max)
        object.__setattr__(self, "center_range", _require_range("center_range", self.center_range))
        object.__setattr__(self, "width_range", width)


@dataclass(frozen=True)
class AtmosphereSampling:
    surface_density: RelativeRange
    scale_height: RelativeRange
    layers: LayerSampling
    nominal: AtmosphereParams = field(default_factory=AtmosphereParams)

    def __post_init__(self) -> None:
        for name, expected in (
            ("surface_density", RelativeRange),
            ("scale_height", RelativeRange),
            ("layers", LayerSampling),
            ("nominal", AtmosphereParams),
        ):
            value = getattr(self, name)
            if not isinstance(value, expected):
                raise TypeError(f"{name} must be {expected.__name__}, got {type(value).__name__}")
        for name in ("surface_density", "scale_height"):
            if getattr(self, name).max_magnitude >= 1.0:
                raise ValueError(f"{name} max_magnitude must be < 1 to keep the value positive")


def sample_atmosphere(rng: np.random.Generator, sampling: AtmosphereSampling) -> AtmosphereParams:
    nominal = sampling.nominal
    surface_density = nominal.surface_density * (1.0 + sampling.surface_density.sample(rng))
    scale_height = nominal.scale_height * (1.0 + sampling.scale_height.sample(rng))
    spec = sampling.layers
    span = spec.count_max - spec.count_min + 1
    count = spec.count_min + min(int(rng.random() * span), span - 1)
    layers = []
    for _ in range(count):
        amplitude = spec.amplitude.sample(rng)
        center = rng.uniform(*spec.center_range)
        width = rng.uniform(*spec.width_range)
        layers.append(AnomalyLayer(amplitude=amplitude, center=float(center), width=float(width)))
    return AtmosphereParams(
        surface_density=surface_density,
        scale_height=scale_height,
        layers=tuple(layers),
        min_density=nominal.min_density,
    )
