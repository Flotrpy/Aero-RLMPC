from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.atmosphere.density import AtmosphereParams, require_finite
from aero_rlmpc.dynamics.model import Z, action_to_controls, as_state, dynamics
from aero_rlmpc.dynamics.params import VehicleParams

WindFn = Callable[[float], ArrayLike]


def rk4_step(
    f: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    state: ArrayLike,
    dt: float,
) -> NDArray[np.float64]:
    y = np.asarray(state, dtype=np.float64)
    k1 = f(y)
    k2 = f(y + 0.5 * dt * k1)
    k3 = f(y + 0.5 * dt * k2)
    k4 = f(y + dt * k3)
    return y + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate_step(
    state: ArrayLike,
    action: ArrayLike,
    params: VehicleParams,
    atmosphere: AtmosphereParams,
    dt: float,
    substeps: int = 4,
    wind_fn: WindFn | None = None,
) -> NDArray[np.float64]:
    period = require_finite("dt", dt)
    if period <= 0.0:
        raise ValueError(f"dt must be positive, got {period}")
    if isinstance(substeps, bool) or not isinstance(substeps, int | np.integer):
        raise TypeError(f"substeps must be an integer, got {type(substeps).__name__}")
    if substeps < 1:
        raise ValueError(f"substeps must be at least 1, got {substeps}")
    controls = action_to_controls(action, params)
    current = as_state(state)

    def derivative(s: NDArray[np.float64]) -> NDArray[np.float64]:
        wind = (0.0, 0.0) if wind_fn is None else wind_fn(float(s[Z]))
        return dynamics(s, controls, params, atmosphere, wind)

    for _ in range(int(substeps)):
        current = rk4_step(derivative, current, period / substeps)
    return current
