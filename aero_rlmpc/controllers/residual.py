from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.atmosphere.density import require_finite
from aero_rlmpc.controllers.base import OBSERVATION_DIM, as_observation
from aero_rlmpc.dynamics import ACTION_DIM, STATE_DIM, clip_action
from aero_rlmpc.utils._validation import as_bool, as_mapping, as_number, check_keys, validated

RESIDUAL_ACTION_DIM = ACTION_DIM
RESIDUAL_OBSERVATION_DIM = OBSERVATION_DIM + ACTION_DIM + STATE_DIM + 1
REDUCED_RESIDUAL_OBSERVATION_DIM = OBSERVATION_DIM + 1
CHANNEL_RANGE = np.array([1.0, 2.0])
_ACTION_LOW = np.array([0.0, -1.0])
_ACTION_HIGH = np.array([1.0, 1.0])
_OPTIONAL_FLAGS = ("include_mpc_features", "zero_init")


@dataclass(frozen=True)
class ResidualConfig:
    rho_beta: float = 0.2
    sigma0: float = 0.1
    include_mpc_features: bool = True
    zero_init: bool = True

    def __post_init__(self) -> None:
        rho = require_finite("rho_beta", self.rho_beta)
        if not 0.0 < rho <= 1.0:
            raise ValueError(f"rho_beta must lie in (0, 1], got {rho}")
        sigma = require_finite("sigma0", self.sigma0)
        if sigma <= 0.0:
            raise ValueError(f"sigma0 must be positive, got {sigma}")
        for name in ("include_mpc_features", "zero_init"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool, got {type(getattr(self, name)).__name__}")
        object.__setattr__(self, "rho_beta", rho)
        object.__setattr__(self, "sigma0", sigma)

    @property
    def beta(self) -> NDArray[np.float64]:
        return self.rho_beta * CHANNEL_RANGE

    @property
    def log_sigma0(self) -> float:
        return math.log(self.sigma0)

    @property
    def observation_dim(self) -> int:
        if self.include_mpc_features:
            return RESIDUAL_OBSERVATION_DIM
        return REDUCED_RESIDUAL_OBSERVATION_DIM


def residual_config_from_config(
    mapping: Mapping[str, Any], name: str = "residual"
) -> ResidualConfig:
    def build() -> ResidualConfig:
        section = as_mapping(mapping, "residual")
        check_keys(section, "residual", ("rho_beta", "sigma0"), _OPTIONAL_FLAGS)
        return ResidualConfig(
            rho_beta=as_number(section["rho_beta"], "residual.rho_beta"),
            sigma0=as_number(section["sigma0"], "residual.sigma0"),
            **{
                name: as_bool(section[name], f"residual.{name}")
                for name in _OPTIONAL_FLAGS
                if name in section
            },
        )

    return validated(name, build)


def residual_config_to_mapping(config: ResidualConfig) -> dict[str, Any]:
    mapping: dict[str, Any] = {"rho_beta": config.rho_beta, "sigma0": config.sigma0}
    for name in _OPTIONAL_FLAGS:
        if not getattr(config, name):
            mapping[name] = False
    return mapping


def _vector(name: str, value: ArrayLike, size: int) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    return array


def _finite_vector(name: str, value: ArrayLike, size: int) -> NDArray[np.float64]:
    array = _vector(name, value, size)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def residual_observation(
    observation: ArrayLike,
    u_base: ArrayLike,
    predicted_next_state: ArrayLike,
    fallback_used: bool,
    include_mpc_features: bool = True,
) -> NDArray[np.float64]:
    base = _finite_vector("u_base", u_base, ACTION_DIM)
    prediction = _finite_vector("predicted_next_state", predicted_next_state, STATE_DIM)
    flag = [float(bool(fallback_used))]
    if not include_mpc_features:
        return np.concatenate([as_observation(observation), flag])
    return np.concatenate([as_observation(observation), base, prediction, flag])


def combine(
    u_base: ArrayLike, residual: ArrayLike, beta: ArrayLike
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    base = _finite_vector("u_base", u_base, ACTION_DIM)
    if np.any(base < _ACTION_LOW) or np.any(base > _ACTION_HIGH):
        raise ValueError(f"u_base must lie inside the action box, got {base}")
    scale = _finite_vector("beta", beta, ACTION_DIM)
    if np.any(scale <= 0.0):
        raise ValueError(f"beta must be positive, got {scale}")
    unit = np.clip(_vector("residual", residual, ACTION_DIM), -1.0, 1.0)
    scaled = scale * unit
    raw = base + scaled
    non_finite = not bool(np.all(np.isfinite(raw)))
    if non_finite:
        action, clip_active = base.copy(), False
    else:
        action = clip_action(raw)
        clip_active = bool(np.any(action != raw))
    return action, {
        "u_base": base.copy(),
        "residual": unit,
        "scaled_residual": scaled,
        "u_raw": raw,
        "clip_active": clip_active,
        "non_finite_output": non_finite,
    }
