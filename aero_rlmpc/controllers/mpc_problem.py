from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import LinAlgError, solve_discrete_are

from aero_rlmpc.atmosphere.density import AtmosphereParams, require_finite
from aero_rlmpc.controllers.mpc_config import MPCConfig
from aero_rlmpc.dynamics import (
    ACTION_DIM,
    STATE_DIM,
    THETA,
    VZ,
    DiscreteAffineModel,
    VehicleParams,
    Z,
    as_state,
    clip_action,
    linearize_discrete,
)
from aero_rlmpc.envs import ReferenceProfile

HOVER_ALTITUDE = 1.0
SOLVED_STATUSES = frozenset({cp.OPTIMAL, cp.OPTIMAL_INACCURATE})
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


@dataclass(frozen=True, eq=False)
class QPSolution:
    status: str
    states: NDArray[np.float64]
    actions: NDArray[np.float64]
    objective: float
    tilt_slack: NDArray[np.float64]
    altitude_slack: NDArray[np.float64]

    @property
    def solved(self) -> bool:
        return self.status in SOLVED_STATUSES


class MPCProblem:
    def __init__(
        self,
        config: MPCConfig,
        vehicle: VehicleParams,
        atmosphere: AtmosphereParams,
        reference: ReferenceProfile,
        dt: float,
        tilt_limit: float,
    ) -> None:
        for name, value, expected in (
            ("config", config, MPCConfig),
            ("vehicle", vehicle, VehicleParams),
            ("atmosphere", atmosphere, AtmosphereParams),
            ("reference", reference, ReferenceProfile),
        ):
            if not isinstance(value, expected):
                raise TypeError(f"{name} must be {expected.__name__}, got {type(value).__name__}")
        if require_finite("dt", dt) <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if not 0.0 < require_finite("tilt_limit", tilt_limit) < math.pi / 2.0:
            raise ValueError(f"tilt_limit must lie in (0, pi/2), got {tilt_limit}")
        self._config = config
        self._vehicle = vehicle
        self._reference = reference
        self._dt = float(dt)
        self._tilt_limit = float(tilt_limit)
        self._hover = np.array([vehicle.hover_throttle, 0.0])
        self._terminal_cost = terminal_cost(config, vehicle, atmosphere, self._dt)
        self._terminal_factor = _factor(self._terminal_cost)
        self._build()
        self._prime(atmosphere)

    @property
    def problem(self) -> cp.Problem:
        return self._problem

    @property
    def config(self) -> MPCConfig:
        return self._config

    @property
    def terminal_cost(self) -> NDArray[np.float64]:
        return self._terminal_cost.copy()

    @property
    def tilt_limit(self) -> float:
        return self._tilt_limit

    @property
    def hover_action(self) -> NDArray[np.float64]:
        return self._hover.copy()

    def _build(self) -> None:
        config = self._config
        horizon = config.horizon
        self._states = cp.Variable((horizon + 1, STATE_DIM))
        self._actions = cp.Variable((horizon, ACTION_DIM))
        self._tilt_slack = cp.Variable(horizon + 1, nonneg=True)
        self._altitude_slack = cp.Variable(horizon + 1, nonneg=True)
        self._a = cp.Parameter((STATE_DIM, STATE_DIM))
        self._b = cp.Parameter((STATE_DIM, ACTION_DIM))
        self._c = cp.Parameter(STATE_DIM)
        self._initial = cp.Parameter(STATE_DIM)
        self._targets = cp.Parameter((horizon + 1, STATE_DIM))
        self._previous = cp.Parameter(ACTION_DIM)
        states, actions = self._states, self._actions
        constraints = [states[0] == self._initial]
        constraints += [
            states[index + 1] == self._a @ states[index] + self._b @ actions[index] + self._c
            for index in range(horizon)
        ]
        constraints += [
            actions >= np.tile([0.0, -1.0], (horizon, 1)),
            actions <= np.ones((horizon, ACTION_DIM)),
            states[:, THETA] <= self._tilt_limit + self._tilt_slack,
            -states[:, THETA] <= self._tilt_limit + self._tilt_slack,
            states[:, Z] >= self._config.altitude_floor - self._altitude_slack,
        ]
        sqrt_q = np.tile(np.sqrt(config.q), (horizon, 1))
        sqrt_r = np.tile(np.sqrt(config.r), (horizon, 1))
        sqrt_r_delta = np.sqrt(config.r_delta)
        sqrt_r_delta_steps = np.tile(sqrt_r_delta, (horizon - 1, 1))
        cost = (
            cp.sum_squares(cp.multiply(sqrt_q, states[:horizon] - self._targets[:horizon]))
            + cp.sum_squares(cp.multiply(sqrt_r, actions - np.tile(self._hover, (horizon, 1))))
            + cp.sum_squares(cp.multiply(sqrt_r_delta, actions[0] - self._previous))
            + cp.sum_squares(cp.multiply(sqrt_r_delta_steps, actions[1:] - actions[:-1]))
            + cp.sum_squares(self._terminal_factor @ (states[horizon] - self._targets[horizon]))
            + config.slack_weight * (cp.sum(self._tilt_slack) + cp.sum(self._altitude_slack))
        )
        self._problem = cp.Problem(cp.Minimize(cost), constraints)

    def _prime(self, atmosphere: AtmosphereParams) -> None:
        hover_state = np.zeros(STATE_DIM)
        hover_state[Z] = HOVER_ALTITUDE
        model = linearize_discrete(hover_state, self._hover, self._vehicle, atmosphere, self._dt)
        solution = self.solve(model, hover_state, self._hover)
        if not solution.solved:
            raise RuntimeError(
                f"the MPC quadratic program is unsolved at the nominal hover: {solution.status}"
            )

    def solve(
        self, model: DiscreteAffineModel, state: ArrayLike, previous_action: ArrayLike
    ) -> QPSolution:
        estimate = as_state(state)
        horizon = self._config.horizon
        self._a.value = model.A
        self._b.value = model.B
        self._c.value = model.c
        self._initial.value = estimate
        self._targets.value = horizon_reference(estimate[Z], self._reference, self._dt, horizon)
        self._previous.value = clip_action(previous_action)
        config = self._config
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Solution may be inaccurate", category=UserWarning
            )
            self._problem.solve(
                solver=cp.CLARABEL,
                warm_start=config.warm_start,
                max_iter=config.max_iter,
                tol_gap_abs=config.tol_gap_abs,
                tol_gap_rel=config.tol_gap_rel,
                tol_feas=config.tol_feas,
            )
        status = str(self._problem.status)
        if self._states.value is None or self._actions.value is None:
            return QPSolution(
                status,
                np.full((horizon + 1, STATE_DIM), np.nan),
                np.full((horizon, ACTION_DIM), np.nan),
                math.nan,
                np.full(horizon + 1, np.nan),
                np.full(horizon + 1, np.nan),
            )
        return QPSolution(
            status,
            np.array(self._states.value),
            np.array(self._actions.value),
            float(self._problem.value),
            np.array(self._tilt_slack.value),
            np.array(self._altitude_slack.value),
        )


def _factor(cost: NDArray[np.float64]) -> NDArray[np.float64]:
    eigenvalues, eigenvectors = np.linalg.eigh(cost)
    return np.sqrt(np.clip(eigenvalues, 0.0, None))[:, None] * eigenvectors.T
