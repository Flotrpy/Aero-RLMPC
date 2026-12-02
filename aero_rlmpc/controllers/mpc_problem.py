from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import LinAlgError, solve_discrete_are

from aero_rlmpc.atmosphere.density import AtmosphereParams, require_finite
from aero_rlmpc.controllers.mpc_config import MPCConfig
from aero_rlmpc.dynamics import STATE_DIM, VZ, VehicleParams, Z, linearize_discrete
from aero_rlmpc.envs import ReferenceProfile

HOVER_ALTITUDE = 1.0
_PSD_TOLERANCE = 1e-9


def horizon_reference(
    altitude: float, reference: ReferenceProfile, dt: float, horizon: int
) -> NDArray[np.float64]:
    z = require_finite("altitude", altitude)
    if require_finite("dt", dt) <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}")
    states = np.zeros((horizon + 1, STATE_DIM))
    for index in range(horizon + 1):
        speed = float(reference.velocity(z)[1])
        states[index, Z] = z
        states[index, VZ] = speed
        z = max(z + dt * speed, 0.0)
    return states


def terminal_cost(
    config: MPCConfig, vehicle: VehicleParams, atmosphere: AtmosphereParams, dt: float
) -> NDArray[np.float64]:
    hover_state = np.zeros(STATE_DIM)
    hover_state[Z] = HOVER_ALTITUDE
    model = linearize_discrete(hover_state, [vehicle.hover_throttle, 0.0], vehicle, atmosphere, dt)
    try:
        solution = solve_discrete_are(model.A, model.B, np.diag(config.q), np.diag(config.r))
    except (LinAlgError, ValueError) as exc:
        raise ValueError(f"terminal cost DARE failed at the nominal hover: {exc}") from exc
    cost = 0.5 * (solution + solution.T)
    scale = max(float(np.max(np.abs(cost))), 1.0)
    if not np.all(np.isfinite(cost)) or np.linalg.eigvalsh(cost)[0] < -_PSD_TOLERANCE * scale:
        raise ValueError("terminal cost DARE returned a non-finite or indefinite solution")
    return cost
