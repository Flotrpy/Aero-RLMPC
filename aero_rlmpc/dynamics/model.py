from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.atmosphere.density import AtmosphereParams, density
from aero_rlmpc.dynamics.params import VehicleParams

X, Z, VX, VZ, THETA, OMEGA = range(6)
STATE_DIM = 6
ACTION_DIM = 2

_ACTION_LOW = np.array([0.0, -1.0])
_ACTION_HIGH = np.array([1.0, 1.0])


def _vector(name: str, value: ArrayLike, size: int) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def as_state(state: ArrayLike) -> NDArray[np.float64]:
    return _vector("state", state, STATE_DIM)


def clip_action(action: ArrayLike) -> NDArray[np.float64]:
    return np.clip(_vector("action", action, ACTION_DIM), _ACTION_LOW, _ACTION_HIGH)


def action_to_controls(action: ArrayLike, params: VehicleParams) -> NDArray[np.float64]:
    clipped = clip_action(action)
    return np.array([params.max_thrust * clipped[0], params.max_torque * clipped[1]])


def dynamics(
    state: ArrayLike,
    controls: ArrayLike,
    params: VehicleParams,
    atmosphere: AtmosphereParams,
    wind: ArrayLike = (0.0, 0.0),
) -> NDArray[np.float64]:
    s = as_state(state)
    thrust, torque = _vector("controls", controls, ACTION_DIM)
    relative = s[[VX, VZ]] - _vector("wind", wind, 2)
    drag = (
        -params.drag_coefficient * density(s[Z], atmosphere) * np.linalg.norm(relative) * relative
    )
    accel = thrust / params.mass
    derivative = np.empty(STATE_DIM)
    derivative[X] = s[VX]
    derivative[Z] = s[VZ]
    derivative[VX] = accel * np.sin(s[THETA]) + drag[0]
    derivative[VZ] = accel * np.cos(s[THETA]) - params.gravity + drag[1]
    derivative[THETA] = s[OMEGA]
    derivative[OMEGA] = torque / params.inertia - params.angular_damping * s[OMEGA]
    return derivative
