from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.dynamics import ACTION_DIM, OMEGA, STATE_DIM, THETA, VX, VZ, X, Z
from aero_rlmpc.envs import ReferenceProfile

OUTCOME_SUCCESS = "success"
FAILURE_CATEGORIES = ("hard_touchdown", "tilt_limit", "out_of_bounds", "timeout")
OUTCOMES = (OUTCOME_SUCCESS, *FAILURE_CATEGORIES)
TOUCHDOWN_OUTCOMES = (OUTCOME_SUCCESS, "hard_touchdown")
NO_FAILURE = "none"
BOUND_TOLERANCE = 1e-12
P95 = 95.0


def _readonly(name: str, value: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.float64]:
    array = np.array(value, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class EpisodeTrace:
    outcome: str
    states: NDArray[np.float64]
    commands: NDArray[np.float64]
    soft_violations: NDArray[np.bool_]
    step_times: NDArray[np.float64]
    terminal_state: NDArray[np.float64]
    touchdown_state: NDArray[np.float64] | None
    hover: NDArray[np.float64]
    dt: float
    diagnostics: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {list(OUTCOMES)}, got {self.outcome!r}")
        if isinstance(self.dt, bool) or not isinstance(self.dt, int | float):
            raise TypeError(f"dt must be a number, got {type(self.dt).__name__}")
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError(f"dt must be positive and finite, got {self.dt}")
        steps = int(np.shape(self.commands)[0]) if np.ndim(self.commands) else 0
        if steps < 1:
            raise ValueError("a trace needs at least one step")
        object.__setattr__(self, "states", _readonly("states", self.states, (steps, STATE_DIM)))
        object.__setattr__(
            self, "commands", _readonly("commands", self.commands, (steps, ACTION_DIM))
        )
        object.__setattr__(self, "step_times", _readonly("step_times", self.step_times, (steps,)))
        if np.any(self.step_times < 0.0):
            raise ValueError("step_times must be non-negative")
        object.__setattr__(
            self, "terminal_state", _readonly("terminal_state", self.terminal_state, (STATE_DIM,))
        )
        object.__setattr__(self, "hover", _readonly("hover", self.hover, (ACTION_DIM,)))
        flags = np.array(self.soft_violations, dtype=np.bool_)
        if flags.shape != (steps,):
            raise ValueError(f"soft_violations must have shape {(steps,)}, got {flags.shape}")
        flags.flags.writeable = False
        object.__setattr__(self, "soft_violations", flags)
        if (self.touchdown_state is not None) != (self.outcome in TOUCHDOWN_OUTCOMES):
            raise ValueError(
                f"outcome {self.outcome!r} is inconsistent with "
                f"touchdown_state {'present' if self.touchdown_state is not None else 'absent'}"
            )
        if self.touchdown_state is not None:
            object.__setattr__(
                self,
                "touchdown_state",
                _readonly("touchdown_state", self.touchdown_state, (STATE_DIM,)),
            )
        diagnostics = tuple(self.diagnostics)
        if diagnostics and len(diagnostics) != steps:
            raise ValueError(f"diagnostics must have {steps} entries, got {len(diagnostics)}")
        object.__setattr__(self, "diagnostics", diagnostics)

    @property
    def steps(self) -> int:
        return int(self.commands.shape[0])


@dataclass(frozen=True)
class EpisodeMetrics:
    success: bool
    failure_category: str | None
    terminal_miss: float
    terminal_speed: float
    touchdown_miss: float
    touchdown_speed: float
    touchdown_vx: float
    touchdown_vz: float
    touchdown_abs_theta: float
    touchdown_abs_omega: float
    rms_position_error: float
    rms_velocity_error: float
    control_effort: float
    control_smoothness: float
    soft_violation_fraction: float
    residual_mean_throttle: float
    residual_mean_torque: float
    residual_bound_fraction: float
    residual_clip_fraction: float
    step_time_mean: float
    step_time_p95: float
    solve_time_mean: float
    solve_time_p95: float
    fallback_count: float
    steps: int
    duration: float

    def to_mapping(self) -> dict[str, Any]:
        row = {item.name: getattr(self, item.name) for item in fields(self)}
        if row["failure_category"] is None:
            row["failure_category"] = NO_FAILURE
        return row


METRIC_COLUMNS = tuple(item.name for item in fields(EpisodeMetrics))


def _series(
    diagnostics: Sequence[Mapping[str, Any]], key: str, shape: tuple[int, ...] = ()
) -> NDArray[np.float64] | None:
    if not diagnostics or not all(key in item for item in diagnostics):
        return None
    return np.array([np.asarray(item[key], dtype=np.float64) for item in diagnostics]).reshape(
        (len(diagnostics), *shape)
    )


def _mean_and_p95(values: NDArray[np.float64] | None) -> tuple[float, float]:
    if values is None:
        return math.nan, math.nan
    return float(np.mean(values)), float(np.percentile(values, P95))


def compute_metrics(trace: EpisodeTrace, reference: ReferenceProfile) -> EpisodeMetrics:
    if not isinstance(trace, EpisodeTrace):
        raise TypeError(f"trace must be EpisodeTrace, got {type(trace).__name__}")
    if not isinstance(reference, ReferenceProfile):
        raise TypeError(f"reference must be ReferenceProfile, got {type(reference).__name__}")
    states, commands = trace.states, trace.commands
    terminal, touchdown = trace.terminal_state, trace.touchdown_state
    success = trace.outcome == OUTCOME_SUCCESS
    target = np.array([reference.velocity(float(altitude)) for altitude in states[:, Z]])
    velocity_error = np.linalg.norm(states[:, [VX, VZ]] - target, axis=1)
    if touchdown is None:
        landing = (math.nan,) * 6
    else:
        landing = (
            abs(float(touchdown[X])),
            float(np.linalg.norm(touchdown[[VX, VZ]])),
            float(touchdown[VX]),
            float(touchdown[VZ]),
            abs(float(touchdown[THETA])),
            abs(float(touchdown[OMEGA])),
        )
    scaled = _series(trace.diagnostics, "scaled_residual", (ACTION_DIM,))
    unit = _series(trace.diagnostics, "residual", (ACTION_DIM,))
    clipped = _series(trace.diagnostics, "clip_active")
    fallback = _series(trace.diagnostics, "fallback_used")
    solve_mean, solve_p95 = _mean_and_p95(_series(trace.diagnostics, "solve_time"))
    step_mean, step_p95 = _mean_and_p95(trace.step_times)
    residual_mean = (math.nan, math.nan) if scaled is None else tuple(np.mean(np.abs(scaled), 0))
    return EpisodeMetrics(
        success=success,
        failure_category=None if success else trace.outcome,
        terminal_miss=abs(float(terminal[X])),
        terminal_speed=float(np.linalg.norm(terminal[[VX, VZ]])),
        touchdown_miss=landing[0],
        touchdown_speed=landing[1],
        touchdown_vx=landing[2],
        touchdown_vz=landing[3],
        touchdown_abs_theta=landing[4],
        touchdown_abs_omega=landing[5],
        rms_position_error=float(np.sqrt(np.mean(states[:, X] ** 2))),
        rms_velocity_error=float(np.sqrt(np.mean(velocity_error**2))),
        control_effort=float(np.sum((commands - trace.hover) ** 2) * trace.dt),
        control_smoothness=float(np.sum(np.diff(commands, axis=0) ** 2)),
        soft_violation_fraction=float(np.mean(trace.soft_violations)),
        residual_mean_throttle=float(residual_mean[0]),
        residual_mean_torque=float(residual_mean[1]),
        residual_bound_fraction=(
            math.nan
            if unit is None
            else float(np.mean(np.any(np.abs(unit) >= 1.0 - BOUND_TOLERANCE, axis=1)))
        ),
        residual_clip_fraction=math.nan if clipped is None else float(np.mean(clipped)),
        step_time_mean=step_mean,
        step_time_p95=step_p95,
        solve_time_mean=solve_mean,
        solve_time_p95=solve_p95,
        fallback_count=math.nan if fallback is None else float(np.sum(fallback)),
        steps=trace.steps,
        duration=trace.steps * trace.dt,
    )
