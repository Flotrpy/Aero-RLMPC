from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from aero_rlmpc.atmosphere.density import require_finite
from aero_rlmpc.utils._validation import as_mapping, as_number, check_keys, validated
from aero_rlmpc.utils.config import load_config

_FIELDS = (
    "mass",
    "inertia",
    "drag_coefficient",
    "angular_damping",
    "gravity",
    "max_thrust",
    "max_torque",
)


@dataclass(frozen=True)
class VehicleParams:
    mass: float = 1.0
    inertia: float = 1.0
    drag_coefficient: float = 0.3
    angular_damping: float = 0.2
    gravity: float = 1.0
    max_thrust: float = 2.0
    max_torque: float = 0.5

    def __post_init__(self) -> None:
        for name in _FIELDS:
            object.__setattr__(self, name, require_finite(name, getattr(self, name)))
        for name in ("mass", "inertia", "gravity", "max_thrust", "max_torque"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        for name in ("drag_coefficient", "angular_damping"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")
        if self.hover_throttle >= 1.0:
            raise ValueError(
                f"max_thrust must exceed mass * gravity to decelerate, got hover throttle "
                f"{self.hover_throttle}"
            )

    @property
    def hover_throttle(self) -> float:
        return self.mass * self.gravity / self.max_thrust


def vehicle_params_from_config(mapping: Mapping[str, Any], name: str = "vehicle") -> VehicleParams:
    def build() -> VehicleParams:
        section = as_mapping(mapping, "params")
        check_keys(section, "params", _FIELDS)
        return VehicleParams(**{key: as_number(section[key], key) for key in _FIELDS})

    return validated(name, build)


def load_vehicle_params(path: str | os.PathLike[str]) -> VehicleParams:
    section = as_mapping(load_config(path).get("vehicle"), "'vehicle'")
    return vehicle_params_from_config(section)
