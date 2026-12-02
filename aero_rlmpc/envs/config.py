from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rlmpc.atmosphere.density import require_finite
from aero_rlmpc.utils._validation import as_mapping, as_number, check_keys, validated
from aero_rlmpc.utils.config import ConfigError, load_config

_STATE_FIELDS = ("x", "z", "vx", "vz", "theta", "omega")
_SECTIONS = (
    "timing",
    "initial_state",
    "landing",
    "limits",
    "reference",
    "sensors",
    "reward",
    "actuator",
)


def _positive(name: str, value: object) -> float:
    number = require_finite(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive, got {number}")
    return number


def _non_negative(name: str, value: object) -> float:
    number = require_finite(name, value)
    if number < 0.0:
        raise ValueError(f"{name} must be non-negative, got {number}")
    return number


def _bounds(name: str, value: object) -> tuple[float, float]:
    if not isinstance(value, tuple | list) or len(value) != 2:
        raise ValueError(f"{name} must be a (low, high) pair, got {value!r}")
    low = require_finite(f"{name}[0]", value[0])
    high = require_finite(f"{name}[1]", value[1])
    if low > high:
        raise ValueError(f"{name} must satisfy low <= high, got ({low}, {high})")
    return low, high


def _six(name: str, value: object) -> tuple[float, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence | np.ndarray):
        raise TypeError(f"{name} must be a sequence of 6 numbers, got {type(value).__name__}")
    if len(value) != len(_STATE_FIELDS):
        raise ValueError(f"{name} must have {len(_STATE_FIELDS)} entries, got {len(value)}")
    return tuple(require_finite(f"{name}[{index}]", item) for index, item in enumerate(value))


@dataclass(frozen=True)
class TimingConfig:
    dt: float = 0.05
    substeps: int = 4
    t_max: float = 20.0

    def __post_init__(self) -> None:
        dt = _positive("dt", self.dt)
        t_max = _positive("t_max", self.t_max)
        if isinstance(self.substeps, bool) or not isinstance(self.substeps, int | np.integer):
            raise TypeError(f"substeps must be an integer, got {type(self.substeps).__name__}")
        if self.substeps < 1:
            raise ValueError(f"substeps must be at least 1, got {self.substeps}")
        if t_max < dt:
            raise ValueError(f"t_max must be at least dt, got t_max={t_max} and dt={dt}")
        object.__setattr__(self, "dt", dt)
        object.__setattr__(self, "t_max", t_max)
        object.__setattr__(self, "substeps", int(self.substeps))


@dataclass(frozen=True)
class InitialStateBox:
    x: tuple[float, float] = (-0.5, 0.5)
    z: tuple[float, float] = (1.8, 2.2)
    vx: tuple[float, float] = (-0.1, 0.1)
    vz: tuple[float, float] = (-0.6, -0.4)
    theta: tuple[float, float] = (-0.1, 0.1)
    omega: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        for name in _STATE_FIELDS:
            object.__setattr__(self, name, _bounds(name, getattr(self, name)))
        if self.z[0] <= 0.0:
            raise ValueError(f"z must start above the ground, got low={self.z[0]}")

    @property
    def low(self) -> NDArray[np.float64]:
        return np.array([getattr(self, name)[0] for name in _STATE_FIELDS])

    @property
    def high(self) -> NDArray[np.float64]:
        return np.array([getattr(self, name)[1] for name in _STATE_FIELDS])


@dataclass(frozen=True)
class LandingConfig:
    pad_half_width: float = 0.05
    soft_speed: float = 0.10
    tilt: float = 0.15
    rate: float = 0.3

    def __post_init__(self) -> None:
        for name in ("pad_half_width", "soft_speed", "tilt", "rate"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))


@dataclass(frozen=True)
class LimitsConfig:
    tilt_failure: float = 0.8
    x_bound: float = 2.5
    soft_tilt: float = 0.5

    def __post_init__(self) -> None:
        for name in ("tilt_failure", "x_bound", "soft_tilt"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))
        if self.soft_tilt >= self.tilt_failure:
            raise ValueError(
                f"soft_tilt must be below tilt_failure, got {self.soft_tilt} >= {self.tilt_failure}"
            )


@dataclass(frozen=True)
class ReferenceProfile:
    v_min: float = 0.05
    kappa: float = 0.3

    def __post_init__(self) -> None:
        object.__setattr__(self, "v_min", _positive("v_min", self.v_min))
        object.__setattr__(self, "kappa", _positive("kappa", self.kappa))

    def velocity(self, altitude: float) -> NDArray[np.float64]:
        return np.array([0.0, -max(self.v_min, self.kappa * max(altitude, 0.0))])


@dataclass(frozen=True)
class SensorConfig:
    noise_fraction: float = 0.01
    state_scale: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "noise_fraction", _non_negative("noise_fraction", self.noise_fraction)
        )
        scale = _six("state_scale", self.state_scale)
        for index, value in enumerate(scale):
            _positive(f"state_scale[{index}]", value)
        object.__setattr__(self, "state_scale", scale)

    @property
    def noise_std(self) -> NDArray[np.float64]:
        return self.noise_fraction * np.asarray(self.state_scale)


@dataclass(frozen=True)
class RewardConfig:
    w_x: float = 1.0
    w_v: float = 1.0
    w_theta: float = 0.5
    w_u: float = 0.05
    w_c: float = 1.0
    success_bonus: float = 10.0
    failure_penalty: float = 10.0
    touchdown_weight: float = 1.0

    def __post_init__(self) -> None:
        for item in fields(self):
            object.__setattr__(self, item.name, _non_negative(item.name, getattr(self, item.name)))


@dataclass(frozen=True)
class ActuatorConfig:
    lag_time_constant: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "lag_time_constant", _non_negative("lag_time_constant", self.lag_time_constant)
        )

    @property
    def enabled(self) -> bool:
        return self.lag_time_constant > 0.0


@dataclass(frozen=True)
class EnvConfig:
    timing: TimingConfig = field(default_factory=TimingConfig)
    initial_state: InitialStateBox = field(default_factory=InitialStateBox)
    landing: LandingConfig = field(default_factory=LandingConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    reference: ReferenceProfile = field(default_factory=ReferenceProfile)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    actuator: ActuatorConfig = field(default_factory=ActuatorConfig)

    def __post_init__(self) -> None:
        for name, expected in (
            ("timing", TimingConfig),
            ("initial_state", InitialStateBox),
            ("landing", LandingConfig),
            ("limits", LimitsConfig),
            ("reference", ReferenceProfile),
            ("sensors", SensorConfig),
            ("reward", RewardConfig),
            ("actuator", ActuatorConfig),
        ):
            value = getattr(self, name)
            if not isinstance(value, expected):
                raise TypeError(f"{name} must be {expected.__name__}, got {type(value).__name__}")
        if self.landing.tilt >= self.limits.soft_tilt:
            raise ValueError(
                f"landing tilt must be below soft_tilt, got {self.landing.tilt} >= "
                f"{self.limits.soft_tilt}"
            )
        if self.landing.pad_half_width >= self.limits.x_bound:
            raise ValueError("pad_half_width must be below x_bound")
        box = self.initial_state
        if max(abs(box.x[0]), abs(box.x[1])) >= self.limits.x_bound:
            raise ValueError("initial x range must lie inside x_bound")
        if max(abs(box.theta[0]), abs(box.theta[1])) >= self.limits.tilt_failure:
            raise ValueError("initial theta range must lie inside tilt_failure")


def _integer(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer, got {value!r}")
    return value


def _pair(value: object, where: str) -> tuple[float, float]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ConfigError(f"{where} must be a two-element list, got {value!r}")
    return as_number(value[0], f"{where}[0]"), as_number(value[1], f"{where}[1]")


def _flat_section(cls: Any, raw: object, where: str, integers: Sequence[str] = ()) -> Any:
    section = as_mapping(raw, where)
    names = tuple(item.name for item in fields(cls))
    check_keys(section, where, names)
    return cls(
        **{
            name: (
                _integer(section[name], f"{where}.{name}")
                if name in integers
                else as_number(section[name], f"{where}.{name}")
            )
            for name in names
        }
    )


def _initial_state(raw: object) -> InitialStateBox:
    where = "initial_state"
    section = as_mapping(raw, where)
    check_keys(section, where, _STATE_FIELDS)
    return InitialStateBox(
        **{name: _pair(section[name], f"{where}.{name}") for name in _STATE_FIELDS}
    )


def _sensors(raw: object) -> SensorConfig:
    where = "sensors"
    section = as_mapping(raw, where)
    check_keys(section, where, ("noise_fraction", "state_scale"))
    scale = section["state_scale"]
    if not isinstance(scale, list | tuple):
        raise ConfigError(f"{where}.state_scale must be a list, got {scale!r}")
    return SensorConfig(
        noise_fraction=as_number(section["noise_fraction"], f"{where}.noise_fraction"),
        state_scale=tuple(
            as_number(item, f"{where}.state_scale[{index}]") for index, item in enumerate(scale)
        ),
    )


def env_config_from_config(mapping: Mapping[str, Any], name: str = "env") -> EnvConfig:
    def build() -> EnvConfig:
        section = as_mapping(mapping, "env")
        check_keys(section, "env", _SECTIONS)
        return EnvConfig(
            timing=_flat_section(TimingConfig, section["timing"], "timing", ("substeps",)),
            initial_state=_initial_state(section["initial_state"]),
            landing=_flat_section(LandingConfig, section["landing"], "landing"),
            limits=_flat_section(LimitsConfig, section["limits"], "limits"),
            reference=_flat_section(ReferenceProfile, section["reference"], "reference"),
            sensors=_sensors(section["sensors"]),
            reward=_flat_section(RewardConfig, section["reward"], "reward"),
            actuator=_flat_section(ActuatorConfig, section["actuator"], "actuator"),
        )

    return validated(name, build)


def load_env_config(path: str | os.PathLike[str]) -> EnvConfig:
    section = as_mapping(load_config(path).get("env"), "'env'")
    return env_config_from_config(section)
