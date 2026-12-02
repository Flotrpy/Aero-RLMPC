from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from aero_rlmpc.atmosphere._checks import require_non_negative, require_positive
from aero_rlmpc.atmosphere.gusts import OneMinusCosineGust
from aero_rlmpc.atmosphere.sampling import (
    RelativeRange,
    config_pair,
    relative_range_from_config,
    require_range,
)
from aero_rlmpc.atmosphere.turbulence import OUTurbulence
from aero_rlmpc.atmosphere.wind import PowerLawShear
from aero_rlmpc.atmosphere.wind_model import WindModel
from aero_rlmpc.utils._validation import as_mapping, as_number, check_keys, validated
from aero_rlmpc.utils.config import ConfigError, load_config

_COMMON_KEYS = (
    "exponent",
    "time_constant",
    "vertical_ratio",
    "reference_altitude",
    "min_altitude",
    "gust_half_duration",
    "gust_onset",
)
_LEVEL_KEYS = ("mean_speed", "sigma", "gust_amplitude")


@dataclass(frozen=True)
class WindLevel:
    name: str
    mean_speed: RelativeRange
    sigma: float
    gust_amplitude: RelativeRange
    exponent_range: tuple[float, float] = (0.1, 0.3)
    time_constant: float = 1.0
    vertical_ratio: float = 0.5
    reference_altitude: float = 1.0
    min_altitude: float = 0.05
    gust_half_duration_range: tuple[float, float] = (0.5, 1.5)
    gust_onset_range: tuple[float, float] = (1.0, 12.0)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"name must be a non-empty string, got {self.name!r}")
        for name in ("mean_speed", "gust_amplitude"):
            value = getattr(self, name)
            if not isinstance(value, RelativeRange):
                raise TypeError(f"{name} must be RelativeRange, got {type(value).__name__}")
        object.__setattr__(self, "sigma", require_non_negative("sigma", self.sigma))
        object.__setattr__(
            self, "time_constant", require_positive("time_constant", self.time_constant)
        )
        object.__setattr__(
            self, "vertical_ratio", require_non_negative("vertical_ratio", self.vertical_ratio)
        )
        object.__setattr__(
            self,
            "reference_altitude",
            require_positive("reference_altitude", self.reference_altitude),
        )
        object.__setattr__(
            self, "min_altitude", require_positive("min_altitude", self.min_altitude)
        )
        exponent = require_range("exponent_range", self.exponent_range)
        half_duration = require_range("gust_half_duration_range", self.gust_half_duration_range)
        onset = require_range("gust_onset_range", self.gust_onset_range)
        if exponent[0] < 0.0:
            raise ValueError(f"exponent_range must be non-negative, got {exponent}")
        if half_duration[0] <= 0.0:
            raise ValueError(f"gust_half_duration_range must be positive, got {half_duration}")
        if onset[0] < 0.0:
            raise ValueError(f"gust_onset_range must be non-negative, got {onset}")
        object.__setattr__(self, "exponent_range", exponent)
        object.__setattr__(self, "gust_half_duration_range", half_duration)
        object.__setattr__(self, "gust_onset_range", onset)


@dataclass(frozen=True)
class WindConfig:
    levels: Mapping[str, WindLevel]
    splits: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        levels = dict(self.levels)
        if not levels:
            raise ValueError("levels must be non-empty")
        for key, level in levels.items():
            if not isinstance(level, WindLevel):
                raise TypeError(f"level {key!r} must be WindLevel, got {type(level).__name__}")
            if level.name != key:
                raise ValueError(f"level key {key!r} does not match its name {level.name!r}")
        splits = {split: tuple(names) for split, names in self.splits.items()}
        if not splits:
            raise ValueError("splits must be non-empty")
        for split, names in splits.items():
            if not names:
                raise ValueError(f"split {split!r} must name at least one level")
            if len(set(names)) != len(names):
                raise ValueError(f"split {split!r} lists a level more than once: {names}")
            unknown = sorted(set(names) - set(levels))
            if unknown:
                raise ValueError(f"split {split!r} names unknown levels {unknown}")
        object.__setattr__(self, "levels", MappingProxyType(levels))
        object.__setattr__(self, "splits", MappingProxyType(splits))

    def choices(self, split: str) -> tuple[WindLevel, ...]:
        if split not in self.splits:
            raise ValueError(
                f"split {split!r} has no wind levels; available: {sorted(self.splits)}"
            )
        return tuple(self.levels[name] for name in self.splits[split])


def _checked_choices(level_choices: Sequence[WindLevel]) -> Sequence[WindLevel]:
    if not level_choices:
        raise ValueError("level_choices must be non-empty")
    for level in level_choices:
        if not isinstance(level, WindLevel):
            raise TypeError(f"level_choices must contain WindLevel, got {type(level).__name__}")
    return level_choices


def sample_wind_level(rng: np.random.Generator, level_choices: Sequence[WindLevel]) -> WindLevel:
    choices = _checked_choices(level_choices)
    return choices[min(int(rng.random() * len(choices)), len(choices) - 1)]


def build_wind_model(
    level: WindLevel,
    wind_rng: np.random.Generator,
    gust_rng: np.random.Generator,
    turbulence_rng: np.random.Generator,
) -> WindModel:
    mean_speed = level.mean_speed.sample(wind_rng)
    exponent = float(wind_rng.uniform(*level.exponent_range))
    amplitude = level.gust_amplitude.sample(gust_rng)
    onset = float(gust_rng.uniform(*level.gust_onset_range))
    half_duration = float(gust_rng.uniform(*level.gust_half_duration_range))
    return WindModel(
        PowerLawShear(
            mean_speed,
            exponent,
            reference_altitude=level.reference_altitude,
            min_altitude=level.min_altitude,
        ),
        OUTurbulence(level.sigma, level.time_constant, level.vertical_ratio),
        OneMinusCosineGust(amplitude, onset, half_duration),
        turbulence_rng,
    )


def sample_wind_model(
    level_choices: Sequence[WindLevel],
    wind_rng: np.random.Generator,
    gust_rng: np.random.Generator,
    turbulence_rng: np.random.Generator,
) -> WindModel:
    level = sample_wind_level(wind_rng, level_choices)
    return build_wind_model(level, wind_rng, gust_rng, turbulence_rng)


def _level_from_config(name: str, raw: object, common: Mapping[str, Any]) -> WindLevel:
    where = f"levels.{name}"
    section = as_mapping(raw, where)
    check_keys(section, where, _LEVEL_KEYS)
    return WindLevel(
        name=name,
        mean_speed=relative_range_from_config(section["mean_speed"], f"{where}.mean_speed"),
        sigma=as_number(section["sigma"], f"{where}.sigma"),
        gust_amplitude=relative_range_from_config(
            section["gust_amplitude"], f"{where}.gust_amplitude"
        ),
        exponent_range=config_pair(common["exponent"], "common.exponent", as_number),
        time_constant=as_number(common["time_constant"], "common.time_constant"),
        vertical_ratio=as_number(common["vertical_ratio"], "common.vertical_ratio"),
        reference_altitude=as_number(common["reference_altitude"], "common.reference_altitude"),
        min_altitude=as_number(common["min_altitude"], "common.min_altitude"),
        gust_half_duration_range=config_pair(
            common["gust_half_duration"], "common.gust_half_duration", as_number
        ),
        gust_onset_range=config_pair(common["gust_onset"], "common.gust_onset", as_number),
    )


def _split_levels(raw: object, where: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ConfigError(f"{where} must be a list of level names, got {raw!r}")
    return tuple(raw)


def wind_config_from_config(mapping: Mapping[str, Any], name: str = "wind") -> WindConfig:
    def build() -> WindConfig:
        section = as_mapping(mapping, "wind")
        check_keys(section, "wind", ("common", "levels", "splits"))
        common = as_mapping(section["common"], "common")
        check_keys(common, "common", _COMMON_KEYS)
        levels = as_mapping(section["levels"], "levels")
        splits = as_mapping(section["splits"], "splits")
        return WindConfig(
            levels={
                str(level): _level_from_config(str(level), raw, common)
                for level, raw in levels.items()
            },
            splits={
                str(split): _split_levels(names, f"splits.{split}")
                for split, names in splits.items()
            },
        )

    return validated(name, build)


def load_wind_config(path: str | os.PathLike[str]) -> WindConfig:
    section = as_mapping(load_config(path).get("wind"), "'wind'")
    return wind_config_from_config(section)
