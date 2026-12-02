from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from aero_rlmpc.atmosphere.density import require_finite
from aero_rlmpc.dynamics import ACTION_DIM, STATE_DIM
from aero_rlmpc.utils._validation import as_mapping, as_number, check_keys, validated
from aero_rlmpc.utils.config import ConfigError, load_config

_WEIGHT_KEYS = ("q", "r", "r_delta", "slack")
_CONSTRAINT_KEYS = ("altitude_floor",)
_SOLVER_KEYS = ("max_iter", "tol_gap_abs", "tol_gap_rel", "tol_feas")


def _vector(name: str, value: object, size: int) -> tuple[float, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of {size} numbers, got {type(value).__name__}")
    if len(value) != size:
        raise ValueError(f"{name} must have {size} entries, got {len(value)}")
    return tuple(require_finite(f"{name}[{index}]", item) for index, item in enumerate(value))


@dataclass(frozen=True)
class MPCConfig:
    horizon: int = 20
    q: tuple[float, ...] = (4.0, 1.0, 2.0, 4.0, 4.0, 0.2)
    r: tuple[float, ...] = (0.1, 0.1)
    r_delta: tuple[float, ...] = (0.2, 0.2)
    slack_weight: float = 1.0e3
    altitude_floor: float = -0.05
    max_iter: int = 200
    tol_gap_abs: float = 1.0e-8
    tol_gap_rel: float = 1.0e-8
    tol_feas: float = 1.0e-8
    warm_start: bool = True
    provenance: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        for name in ("horizon", "max_iter"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        if not isinstance(self.warm_start, bool):
            raise TypeError(f"warm_start must be a bool, got {type(self.warm_start).__name__}")
        q = _vector("q", self.q, STATE_DIM)
        r = _vector("r", self.r, ACTION_DIM)
        r_delta = _vector("r_delta", self.r_delta, ACTION_DIM)
        if min(q) < 0.0:
            raise ValueError(f"q must be non-negative, got {q}")
        if min(r) <= 0.0:
            raise ValueError(f"r must be positive, got {r}")
        if min(r_delta) < 0.0:
            raise ValueError(f"r_delta must be non-negative, got {r_delta}")
        floor = require_finite("altitude_floor", self.altitude_floor)
        if floor > 0.0:
            raise ValueError(f"altitude_floor must be non-positive, got {floor}")
        object.__setattr__(self, "altitude_floor", floor)
        for name in ("slack_weight", "tol_gap_abs", "tol_gap_rel", "tol_feas"):
            value = require_finite(name, getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name} must be positive, got {value}")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "r_delta", r_delta)
        object.__setattr__(
            self, "provenance", MappingProxyType(dict(as_mapping(self.provenance, "provenance")))
        )


def _integer(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer, got {value!r}")
    return value


def _numbers(value: object, where: str) -> tuple[float, ...]:
    if not isinstance(value, list | tuple):
        raise ConfigError(f"{where} must be a list, got {value!r}")
    return tuple(as_number(item, f"{where}[{index}]") for index, item in enumerate(value))


def mpc_config_from_config(mapping: Mapping[str, Any], name: str = "mpc") -> MPCConfig:
    def build() -> MPCConfig:
        section = as_mapping(mapping, "mpc")
        check_keys(
            section,
            "mpc",
            ("horizon", "warm_start", "weights", "constraints", "solver"),
            ("provenance",),
        )
        weights = as_mapping(section["weights"], "weights")
        check_keys(weights, "weights", _WEIGHT_KEYS)
        constraints = as_mapping(section["constraints"], "constraints")
        check_keys(constraints, "constraints", _CONSTRAINT_KEYS)
        solver = as_mapping(section["solver"], "solver")
        check_keys(solver, "solver", _SOLVER_KEYS)
        warm_start = section["warm_start"]
        if not isinstance(warm_start, bool):
            raise ConfigError(f"mpc.warm_start must be a boolean, got {warm_start!r}")
        return MPCConfig(
            horizon=_integer(section["horizon"], "mpc.horizon"),
            q=_numbers(weights["q"], "weights.q"),
            r=_numbers(weights["r"], "weights.r"),
            r_delta=_numbers(weights["r_delta"], "weights.r_delta"),
            slack_weight=as_number(weights["slack"], "weights.slack"),
            altitude_floor=as_number(constraints["altitude_floor"], "constraints.altitude_floor"),
            max_iter=_integer(solver["max_iter"], "solver.max_iter"),
            tol_gap_abs=as_number(solver["tol_gap_abs"], "solver.tol_gap_abs"),
            tol_gap_rel=as_number(solver["tol_gap_rel"], "solver.tol_gap_rel"),
            tol_feas=as_number(solver["tol_feas"], "solver.tol_feas"),
            warm_start=warm_start,
            provenance=as_mapping(section.get("provenance", {}), "provenance"),
        )

    return validated(name, build)


def load_mpc_config(path: str | os.PathLike[str]) -> MPCConfig:
    section = as_mapping(load_config(path).get("mpc"), "'mpc'")
    return mpc_config_from_config(section)


def mpc_config_to_mapping(config: MPCConfig) -> dict[str, Any]:
    return {
        "horizon": config.horizon,
        "warm_start": config.warm_start,
        "weights": {
            "q": list(config.q),
            "r": list(config.r),
            "r_delta": list(config.r_delta),
            "slack": config.slack_weight,
        },
        "constraints": {"altitude_floor": config.altitude_floor},
        "solver": {
            "max_iter": config.max_iter,
            "tol_gap_abs": config.tol_gap_abs,
            "tol_gap_rel": config.tol_gap_rel,
            "tol_feas": config.tol_feas,
        },
        "provenance": dict(config.provenance),
    }
