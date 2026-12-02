from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import expm

from aero_rlmpc.atmosphere.density import AtmosphereParams, require_finite
from aero_rlmpc.dynamics.model import (
    ACTION_DIM,
    STATE_DIM,
    action_to_controls,
    as_state,
    clip_action,
    continuous_jacobians,
    dynamics,
)
from aero_rlmpc.dynamics.params import VehicleParams


def _frozen(name: str, value: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.float64]:
    array = np.array(value, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class DiscreteAffineModel:
    A: NDArray[np.float64]
    B: NDArray[np.float64]
    c: NDArray[np.float64]
    dt: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "A", _frozen("A", self.A, (STATE_DIM, STATE_DIM)))
        object.__setattr__(self, "B", _frozen("B", self.B, (STATE_DIM, ACTION_DIM)))
        object.__setattr__(self, "c", _frozen("c", self.c, (STATE_DIM,)))
        dt = require_finite("dt", self.dt)
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        object.__setattr__(self, "dt", dt)

    def predict(self, state: ArrayLike, action: ArrayLike) -> NDArray[np.float64]:
        u = np.asarray(action, dtype=np.float64)
        if u.shape != (ACTION_DIM,) or not np.all(np.isfinite(u)):
            raise ValueError(f"action must be a finite vector of shape ({ACTION_DIM},)")
        return self.A @ as_state(state) + self.B @ u + self.c


def linearize_discrete(
    state: ArrayLike,
    action: ArrayLike,
    params: VehicleParams,
    atmosphere: AtmosphereParams,
    dt: float,
    wind: ArrayLike = (0.0, 0.0),
) -> DiscreteAffineModel:
    period = require_finite("dt", dt)
    if period <= 0.0:
        raise ValueError(f"dt must be positive, got {period}")
    s = as_state(state)
    u = clip_action(action)
    controls = action_to_controls(u, params)
    a, b_physical = continuous_jacobians(s, controls, params, atmosphere, wind)
    b = b_physical * np.array([params.max_thrust, params.max_torque])
    offset = dynamics(s, controls, params, atmosphere, wind) - a @ s - b @ u
    augmented = np.zeros((STATE_DIM + ACTION_DIM + 1, STATE_DIM + ACTION_DIM + 1))
    augmented[:STATE_DIM, :STATE_DIM] = a
    augmented[:STATE_DIM, STATE_DIM:-1] = b
    augmented[:STATE_DIM, -1] = offset
    transition = expm(augmented * period)
    return DiscreteAffineModel(
        A=transition[:STATE_DIM, :STATE_DIM],
        B=transition[:STATE_DIM, STATE_DIM:-1],
        c=transition[:STATE_DIM, -1],
        dt=period,
    )
