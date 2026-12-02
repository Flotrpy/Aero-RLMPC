from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from aero_rlmpc.atmosphere.sampling import RelativeRange, relative_range_from_config
from aero_rlmpc.dynamics.params import VehicleParams
from aero_rlmpc.utils._validation import as_mapping, check_keys, validated
from aero_rlmpc.utils.config import ConfigError, load_config

_FIELDS = ("mass", "inertia", "drag_coefficient", "angular_damping")


@dataclass(frozen=True)
class VehicleSampling:
    mass: RelativeRange
    inertia: RelativeRange
    drag_coefficient: RelativeRange
    angular_damping: RelativeRange

    def __post_init__(self) -> None:
        for name in _FIELDS:
            value = getattr(self, name)
            if not isinstance(value, RelativeRange):
                raise TypeError(f"{name} must be RelativeRange, got {type(value).__name__}")
            if value.max_magnitude >= 1.0:
                raise ValueError(f"{name} max_magnitude must be < 1 to keep the value positive")

    def check_nominal(self, nominal: VehicleParams) -> None:
        heaviest = nominal.mass * (1.0 + self.mass.max_magnitude)
        if heaviest * nominal.gravity >= nominal.max_thrust:
            raise ValueError(
                f"mass up to {heaviest} would make hover throttle reach 1 for max_thrust "
                f"{nominal.max_thrust}; reduce the mass range or raise max_thrust"
            )


def sample_vehicle(
    rng: np.random.Generator, sampling: VehicleSampling, nominal: VehicleParams
) -> VehicleParams:
    sampling.check_nominal(nominal)
    return dataclasses.replace(
        nominal,
        **{
            name: getattr(nominal, name) * (1.0 + getattr(sampling, name).sample(rng))
            for name in _FIELDS
        },
    )


@dataclass(frozen=True)
class VehicleRandomizationConfig:
    presets: Mapping[str, VehicleSampling]
    splits: Mapping[str, str]

    def __post_init__(self) -> None:
        presets = dict(self.presets)
        if not presets:
            raise ValueError("presets must be non-empty")
        for name, sampling in presets.items():
            if not isinstance(sampling, VehicleSampling):
                raise TypeError(
                    f"preset {name!r} must be VehicleSampling, got {type(sampling).__name__}"
                )
        splits = dict(self.splits)
        if not splits:
            raise ValueError("splits must be non-empty")
        for split, preset in splits.items():
            if preset not in presets:
                raise ValueError(f"split {split!r} names unknown preset {preset!r}")
        object.__setattr__(self, "presets", MappingProxyType(presets))
        object.__setattr__(self, "splits", MappingProxyType(splits))

    def sampling_for(self, split: str) -> VehicleSampling:
        if split not in self.splits:
            raise ValueError(
                f"split {split!r} has no vehicle preset; available: {sorted(self.splits)}"
            )
        return self.presets[self.splits[split]]

    def check_nominal(self, nominal: VehicleParams) -> None:
        for sampling in self.presets.values():
            sampling.check_nominal(nominal)


def vehicle_sampling_from_config(
    mapping: Mapping[str, Any], name: str = "vehicle_randomization"
) -> VehicleSampling:
    def build() -> VehicleSampling:
        section = as_mapping(mapping, "sampling")
        check_keys(section, "sampling", _FIELDS)
        return VehicleSampling(
            **{key: relative_range_from_config(section[key], key) for key in _FIELDS}
        )

    return validated(name, build)


def vehicle_randomization_from_config(
    mapping: Mapping[str, Any], name: str = "vehicle_randomization"
) -> VehicleRandomizationConfig:
    def build() -> VehicleRandomizationConfig:
        section = as_mapping(mapping, "vehicle_randomization")
        check_keys(section, "vehicle_randomization", ("presets", "splits"))
        presets = as_mapping(section["presets"], "presets")
        splits = as_mapping(section["splits"], "splits")
        for split, preset in splits.items():
            if not isinstance(preset, str):
                raise ConfigError(f"splits.{split} must be a preset name, got {preset!r}")
        return VehicleRandomizationConfig(
            presets={
                str(preset): vehicle_sampling_from_config(
                    as_mapping(entry, f"preset {preset!r}"), str(preset)
                )
                for preset, entry in presets.items()
            },
            splits={str(split): preset for split, preset in splits.items()},
        )

    return validated(name, build)


def load_vehicle_randomization(path: str | os.PathLike[str]) -> VehicleRandomizationConfig:
    section = as_mapping(load_config(path).get("vehicle_randomization"), "'vehicle_randomization'")
    return vehicle_randomization_from_config(section)
