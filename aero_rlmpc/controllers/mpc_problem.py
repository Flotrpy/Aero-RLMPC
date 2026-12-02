from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from aero_rlmpc.atmosphere.density import require_finite
from aero_rlmpc.dynamics import STATE_DIM, VZ, Z
from aero_rlmpc.envs import ReferenceProfile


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
