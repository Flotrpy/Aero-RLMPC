from __future__ import annotations

import os
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np

from aero_rlmpc.atmosphere.density import AnomalyLayer, AtmosphereParams, require_finite
from aero_rlmpc.utils.config import ConfigError, load_config

_T = TypeVar("_T")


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


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _check_keys(
    section: Mapping[str, Any],
    where: str,
    required: Collection[str],
    optional: Collection[str] = (),
) -> None:
    missing = sorted(set(required) - set(section))
    if missing:
        raise ConfigError(f"{where}: missing keys {missing}")
    unknown = sorted(set(section) - set(required) - set(optional))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{where} must be a number, got {value!r}")
    return float(value)


def _integer(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer, got {value!r}")
    return value


def _pair(value: object, where: str, parse: Callable[[object, str], _T]) -> tuple[_T, _T]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ConfigError(f"{where} must be a two-element list, got {value!r}")
    return parse(value[0], f"{where}[0]"), parse(value[1], f"{where}[1]")


def _relative_range(value: object, where: str) -> RelativeRange:
    section = _mapping(value, where)
    _check_keys(section, where, ("max_magnitude",), ("min_magnitude",))
    return RelativeRange(
        min_magnitude=_number(section.get("min_magnitude", 0.0), f"{where}.min_magnitude"),
        max_magnitude=_number(section["max_magnitude"], f"{where}.max_magnitude"),
    )


def _validated(where: str, build: Callable[[], _T]) -> _T:
    try:
        return build()
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def atmosphere_params_from_config(
    mapping: Mapping[str, Any], name: str = "atmosphere"
) -> AtmosphereParams:
    def build() -> AtmosphereParams:
        section = _mapping(mapping, "params")
        _check_keys(
            section,
            "params",
            ("surface_density", "scale_height", "min_density"),
            ("layers",),
        )
        raw_layers = section.get("layers", [])
        if not isinstance(raw_layers, list):
            raise ConfigError(f"layers must be a list, got {type(raw_layers).__name__}")
        layers = []
        for index, raw in enumerate(raw_layers):
            where = f"layers[{index}]"
            entry = _mapping(raw, where)
            _check_keys(entry, where, ("amplitude", "center", "width"))
            layers.append(
                AnomalyLayer(
                    amplitude=_number(entry["amplitude"], f"{where}.amplitude"),
                    center=_number(entry["center"], f"{where}.center"),
                    width=_number(entry["width"], f"{where}.width"),
                )
            )
        return AtmosphereParams(
            surface_density=_number(section["surface_density"], "surface_density"),
            scale_height=_number(section["scale_height"], "scale_height"),
            layers=tuple(layers),
            min_density=_number(section["min_density"], "min_density"),
        )

    return _validated(name, build)


def atmosphere_sampling_from_config(
    mapping: Mapping[str, Any], nominal: AtmosphereParams, name: str = "atmosphere"
) -> AtmosphereSampling:
    def build() -> AtmosphereSampling:
        section = _mapping(mapping, "sampling")
        _check_keys(section, "sampling", ("surface_density", "scale_height", "layers"))
        layers = _mapping(section["layers"], "layers")
        _check_keys(layers, "layers", ("count", "amplitude", "center", "width"))
        count_min, count_max = _pair(layers["count"], "layers.count", _integer)
        center = _pair(layers["center"], "layers.center", _number)
        width = _pair(layers["width"], "layers.width", _number)
        return AtmosphereSampling(
            surface_density=_relative_range(section["surface_density"], "surface_density"),
            scale_height=_relative_range(section["scale_height"], "scale_height"),
            layers=LayerSampling(
                count_min=count_min,
                count_max=count_max,
                amplitude=_relative_range(layers["amplitude"], "layers.amplitude"),
                center_range=center,
                width_range=width,
            ),
            nominal=nominal,
        )

    return _validated(name, build)


def load_atmosphere_presets(
    path: str | os.PathLike[str],
) -> tuple[AtmosphereParams, dict[str, AtmosphereSampling]]:
    section = _mapping(load_config(path).get("atmosphere"), "'atmosphere'")
    _check_keys(section, "'atmosphere'", ("nominal", "presets"))
    nominal = atmosphere_params_from_config(
        _mapping(section["nominal"], "'atmosphere.nominal'"), "nominal"
    )
    presets = _mapping(section["presets"], "'atmosphere.presets'")
    if not presets:
        raise ConfigError("'atmosphere.presets' must be non-empty")
    return nominal, {
        str(preset): atmosphere_sampling_from_config(
            _mapping(entry, f"preset {preset!r}"), nominal, str(preset)
        )
        for preset, entry in presets.items()
    }
