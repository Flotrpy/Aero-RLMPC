from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.atmosphere import AtmosphereParams, load_atmosphere_presets
from aero_rlmpc.controllers.base import Controller, as_observation
from aero_rlmpc.controllers.baseline import BaselineController, BaselineGains, load_baseline_gains
from aero_rlmpc.controllers.mpc_config import MPCConfig, load_mpc_config
from aero_rlmpc.controllers.mpc_problem import MPCProblem, QPSolution
from aero_rlmpc.dynamics import (
    ACTION_DIM,
    STATE_DIM,
    DiscreteAffineModel,
    VehicleParams,
    clip_action,
    linearize_discrete,
    load_vehicle_params,
)
from aero_rlmpc.envs import EnvConfig, ReferenceProfile, default_config_dir, load_env_config

FALLBACK_NONE = "none"
FALLBACK_SHIFTED_PLAN = "shifted_plan"
FALLBACK_BASELINE = "baseline"
STATUS_SOLVER_ERROR = "solver_error"
STATUS_INVALID_ACTION = "invalid_action"
ACTION_TOLERANCE = 1e-6

_ACTION_LOW = np.array([0.0, -1.0])
_ACTION_HIGH = np.array([1.0, 1.0])


@dataclass(frozen=True, eq=False)
class MPCSolution:
    action: NDArray[np.float64]
    status: str
    fallback: str
    states: NDArray[np.float64]
    actions: NDArray[np.float64]
    objective: float
    solve_time: float
    predicted_next_state: NDArray[np.float64]
    tilt_slack: float
    altitude_slack: float

    @property
    def fallback_used(self) -> bool:
        return self.fallback != FALLBACK_NONE


def solution_diagnostics(solution: MPCSolution) -> dict[str, Any]:
    return {
        "solve_time": solution.solve_time,
        "status": solution.status,
        "fallback": solution.fallback,
        "fallback_used": solution.fallback_used,
        "objective": solution.objective,
        "predicted_next_state": solution.predicted_next_state,
        "tilt_slack": solution.tilt_slack,
        "altitude_slack": solution.altitude_slack,
    }


def _usable(solution: QPSolution) -> bool:
    actions = solution.actions
    return bool(
        np.all(np.isfinite(solution.states))
        and np.all(np.isfinite(actions))
        and np.all(actions >= _ACTION_LOW - ACTION_TOLERANCE)
        and np.all(actions <= _ACTION_HIGH + ACTION_TOLERANCE)
    )


class MPCController(Controller):
    def __init__(
        self,
        config: MPCConfig,
        vehicle: VehicleParams,
        atmosphere: AtmosphereParams,
        reference: ReferenceProfile,
        dt: float,
        tilt_limit: float,
        baseline: BaselineController,
    ) -> None:
        if not isinstance(baseline, BaselineController):
            raise TypeError(f"baseline must be BaselineController, got {type(baseline).__name__}")
        self._problem = MPCProblem(config, vehicle, atmosphere, reference, dt, tilt_limit)
        self._vehicle = vehicle
        self._atmosphere = atmosphere
        self._dt = float(dt)
        self._baseline = baseline
        self._previous = self._problem.hover_action
        self._plan: NDArray[np.float64] = np.empty((0, ACTION_DIM))

    @classmethod
    def from_config(
        cls,
        mpc_config: MPCConfig,
        env_config: EnvConfig,
        baseline_gains: BaselineGains,
        vehicle: VehicleParams | None = None,
        atmosphere: AtmosphereParams | None = None,
    ) -> MPCController:
        if not isinstance(mpc_config, MPCConfig):
            raise TypeError(f"mpc_config must be MPCConfig, got {type(mpc_config).__name__}")
        if not isinstance(env_config, EnvConfig):
            raise TypeError(f"env_config must be EnvConfig, got {type(env_config).__name__}")
        nominal = VehicleParams() if vehicle is None else vehicle
        return cls(
            mpc_config,
            nominal,
            AtmosphereParams() if atmosphere is None else atmosphere,
            env_config.reference,
            env_config.timing.dt,
            env_config.limits.soft_tilt,
            BaselineController.from_config(baseline_gains, env_config, nominal),
        )

    @property
    def config(self) -> MPCConfig:
        return self._problem.config

    @property
    def problem(self) -> MPCProblem:
        return self._problem

    @property
    def baseline(self) -> BaselineController:
        return self._baseline

    @property
    def vehicle(self) -> VehicleParams:
        return self._vehicle

    @property
    def atmosphere(self) -> AtmosphereParams:
        return self._atmosphere

    @property
    def plan_length(self) -> int:
        return len(self._plan)

    @property
    def previous_action(self) -> NDArray[np.float64]:
        return self._previous.copy()

    def reset(self, seed: int | None = None) -> None:
        self._previous = self._problem.hover_action
        self._plan = np.empty((0, ACTION_DIM))
        self._baseline.reset(seed)

    def set_previous_action(self, action: ArrayLike) -> None:
        """Replace u_{k-1} (linearization point and Delta-u reference) by the applied action."""
        self._previous = clip_action(action)

    def solve(self, observation: ArrayLike) -> MPCSolution:
        obs = as_observation(observation)
        estimate = obs[:STATE_DIM]
        baseline_action, _ = self._baseline.act(obs)
        start = time.perf_counter()
        model = linearize_discrete(
            estimate, self._previous, self._vehicle, self._atmosphere, self._dt
        )
        qp, status = self._attempt(model, estimate)
        elapsed = time.perf_counter() - start
        if qp is not None:
            solution = self._accept(qp, status, elapsed)
        else:
            solution = self._fall_back(model, estimate, baseline_action, status, elapsed)
        self._previous = solution.action.copy()
        return solution

    def _attempt(
        self, model: DiscreteAffineModel, estimate: NDArray[np.float64]
    ) -> tuple[QPSolution | None, str]:
        try:
            qp = self._problem.solve(model, estimate, self._previous)
        except (cp.SolverError, ArithmeticError, ValueError):
            return None, STATUS_SOLVER_ERROR
        if not qp.solved:
            return None, qp.status
        if not _usable(qp):
            return None, STATUS_INVALID_ACTION
        return qp, qp.status

    def _accept(self, qp: QPSolution, status: str, elapsed: float) -> MPCSolution:
        self._plan = np.clip(qp.actions[1:], _ACTION_LOW, _ACTION_HIGH)
        return MPCSolution(
            action=clip_action(qp.actions[0]),
            status=status,
            fallback=FALLBACK_NONE,
            states=qp.states,
            actions=qp.actions,
            objective=qp.objective,
            solve_time=elapsed,
            predicted_next_state=qp.states[1].copy(),
            tilt_slack=float(np.sum(qp.tilt_slack)),
            altitude_slack=float(np.sum(qp.altitude_slack)),
        )

    def _fall_back(
        self,
        model: DiscreteAffineModel,
        estimate: NDArray[np.float64],
        baseline_action: NDArray[np.float64],
        status: str,
        elapsed: float,
    ) -> MPCSolution:
        if len(self._plan) > 0:
            action, fallback = self._plan[0].copy(), FALLBACK_SHIFTED_PLAN
            self._plan = self._plan[1:]
        else:
            action, fallback = clip_action(baseline_action), FALLBACK_BASELINE
        horizon = self.config.horizon
        return MPCSolution(
            action=action,
            status=status,
            fallback=fallback,
            states=np.full((horizon + 1, STATE_DIM), np.nan),
            actions=np.full((horizon, ACTION_DIM), np.nan),
            objective=float("nan"),
            solve_time=elapsed,
            predicted_next_state=model.predict(estimate, action),
            tilt_slack=float("nan"),
            altitude_slack=float("nan"),
        )

    def act(self, observation: ArrayLike) -> tuple[NDArray[np.float64], dict[str, Any]]:
        solution = self.solve(observation)
        return solution.action, solution_diagnostics(solution)


def load_mpc_controller(config_dir: str | os.PathLike[str] | None = None) -> MPCController:
    root = default_config_dir() if config_dir is None else Path(config_dir)
    nominal_atmosphere, _ = load_atmosphere_presets(root / "env" / "atmosphere.yaml")
    return MPCController.from_config(
        load_mpc_config(root / "controllers" / "mpc.yaml"),
        load_env_config(root / "env" / "default.yaml"),
        load_baseline_gains(root / "controllers" / "baseline.yaml"),
        load_vehicle_params(root / "env" / "vehicle.yaml"),
        nominal_atmosphere,
    )
