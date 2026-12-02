from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.atmosphere.density import require_finite
from aero_rlmpc.controllers.base import Controller, as_observation
from aero_rlmpc.dynamics import OMEGA, THETA, VX, VZ, VehicleParams, X, Z
from aero_rlmpc.envs import EnvConfig, ReferenceProfile
from aero_rlmpc.utils._validation import as_mapping, as_number, check_keys, validated
from aero_rlmpc.utils.config import load_config

_GAIN_FIELDS = (
    "kp_x",
    "kd_x",
    "max_tilt_command",
    "kp_v",
    "ki_v",
    "integral_limit",
    "kp_theta",
    "kd_theta",
)


@dataclass(frozen=True)
class BaselineGains:
    kp_x: float = 0.4
    kd_x: float = 1.0
    max_tilt_command: float = 0.3
    kp_v: float = 2.0
    ki_v: float = 0.5
    integral_limit: float = 0.5
    kp_theta: float = 8.0
    kd_theta: float = 4.0

    def __post_init__(self) -> None:
        for name in _GAIN_FIELDS:
            value = require_finite(name, getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
            object.__setattr__(self, name, value)
        if not 0.0 < self.max_tilt_command < math.pi / 2.0:
            raise ValueError(f"max_tilt_command must lie in (0, pi/2), got {self.max_tilt_command}")


class BaselineController(Controller):
    def __init__(
        self,
        gains: BaselineGains,
        vehicle: VehicleParams,
        reference: ReferenceProfile,
        dt: float,
        tilt_floor: float,
    ) -> None:
        for name, value, expected in (
            ("gains", gains, BaselineGains),
            ("vehicle", vehicle, VehicleParams),
            ("reference", reference, ReferenceProfile),
        ):
            if not isinstance(value, expected):
                raise TypeError(f"{name} must be {expected.__name__}, got {type(value).__name__}")
        if require_finite("dt", dt) <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if not 0.0 < require_finite("tilt_floor", tilt_floor) < math.pi / 2.0:
            raise ValueError(f"tilt_floor must lie in (0, pi/2), got {tilt_floor}")
        self._gains = gains
        self._vehicle = vehicle
        self._reference = reference
        self._dt = float(dt)
        self._cos_floor = math.cos(tilt_floor)
        self._integral = 0.0

    @classmethod
    def from_config(
        cls,
        gains: BaselineGains,
        env_config: EnvConfig,
        vehicle: VehicleParams | None = None,
    ) -> BaselineController:
        if not isinstance(gains, BaselineGains):
            raise TypeError(f"gains must be BaselineGains, got {type(gains).__name__}")
        if not isinstance(env_config, EnvConfig):
            raise TypeError(f"env_config must be EnvConfig, got {type(env_config).__name__}")
        limits = env_config.limits
        if gains.max_tilt_command > limits.soft_tilt:
            raise ValueError(
                f"max_tilt_command {gains.max_tilt_command} exceeds the soft tilt limit "
                f"{limits.soft_tilt}"
            )
        return cls(
            gains,
            VehicleParams() if vehicle is None else vehicle,
            env_config.reference,
            env_config.timing.dt,
            limits.tilt_failure,
        )

    @property
    def gains(self) -> BaselineGains:
        return self._gains

    @property
    def integral(self) -> float:
        return self._integral

    def reset(self, seed: int | None = None) -> None:
        self._integral = 0.0

    def act(self, observation: ArrayLike) -> tuple[NDArray[np.float64], dict[str, Any]]:
        obs = as_observation(observation)
        gains, vehicle = self._gains, self._vehicle
        tilt_limit = gains.max_tilt_command
        tilt_raw = -(gains.kp_x * obs[X] + gains.kd_x * obs[VX])
        theta_des = float(np.clip(tilt_raw, -tilt_limit, tilt_limit))
        velocity_error = float(obs[VZ] - self._reference.velocity(float(obs[Z]))[1])
        self._integral = float(
            np.clip(
                self._integral + velocity_error * self._dt,
                -gains.integral_limit,
                gains.integral_limit,
            )
        )
        accel_command = -gains.kp_v * velocity_error - gains.ki_v * self._integral
        cos_tilt = max(math.cos(obs[THETA]), self._cos_floor)
        throttle_raw = (
            vehicle.mass * (vehicle.gravity + accel_command) / (vehicle.max_thrust * cos_tilt)
        )
        torque_raw = -gains.kp_theta * (obs[THETA] - theta_des) - gains.kd_theta * obs[OMEGA]
        action = np.array([np.clip(throttle_raw, 0.0, 1.0), np.clip(torque_raw, -1.0, 1.0)])
        diagnostics = {
            "theta_des": theta_des,
            "velocity_error": velocity_error,
            "integral": self._integral,
            "tilt_command_saturated": bool(abs(tilt_raw) > tilt_limit),
            "throttle_saturated": bool(not 0.0 <= throttle_raw <= 1.0),
            "torque_saturated": bool(abs(torque_raw) > 1.0),
        }
        return action, diagnostics


def baseline_gains_from_config(mapping: Mapping[str, Any], name: str = "baseline") -> BaselineGains:
    def build() -> BaselineGains:
        section = as_mapping(mapping, "baseline")
        check_keys(section, "baseline", ("gains",), ("provenance",))
        as_mapping(section.get("provenance", {}), "provenance")
        raw = as_mapping(section["gains"], "gains")
        check_keys(raw, "gains", _GAIN_FIELDS)
        return BaselineGains(**{key: as_number(raw[key], f"gains.{key}") for key in _GAIN_FIELDS})

    return validated(name, build)


def load_baseline_gains(path: str | os.PathLike[str]) -> BaselineGains:
    section = as_mapping(load_config(path).get("baseline"), "'baseline'")
    return baseline_gains_from_config(section)
