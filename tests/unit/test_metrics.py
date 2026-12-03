from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

from aero_rlmpc.envs import ReferenceProfile
from aero_rlmpc.evaluation.metrics import (
    FAILURE_CATEGORIES,
    METRIC_COLUMNS,
    NO_FAILURE,
    OUTCOMES,
    EpisodeMetrics,
    EpisodeTrace,
    compute_metrics,
)

REFERENCE = ReferenceProfile(v_min=0.05, kappa=0.3)
DT = 0.5
STATES = [
    [0.2, 1.0, 0.0, -0.3, 0.1, 0.0],
    [0.1, 0.5, 0.0, -0.2, -0.1, 0.1],
    [-0.1, -0.05, 0.03, -0.04, 0.05, -0.2],
]
COMMANDS = [[0.5, 0.0], [0.7, 0.2], [0.4, -0.2]]
TOUCHDOWN = [-0.04, 0.0, 0.03, -0.04, -0.05, 0.2]


def make_trace(**changes: Any) -> EpisodeTrace:
    values: dict[str, Any] = {
        "outcome": "success",
        "states": STATES,
        "commands": COMMANDS,
        "soft_violations": [False, True, False],
        "step_times": [0.001, 0.002, 0.003],
        "terminal_state": STATES[-1],
        "touchdown_state": TOUCHDOWN,
        "hover": [0.5, 0.0],
        "dt": DT,
    }
    values.update(changes)
    return EpisodeTrace(**values)


def failure_trace(outcome: str) -> EpisodeTrace:
    return make_trace(outcome=outcome, touchdown_state=None)


def test_outcome_constants() -> None:
    assert ("success", *FAILURE_CATEGORIES) == OUTCOMES
    assert FAILURE_CATEGORIES == ("hard_touchdown", "tilt_limit", "out_of_bounds", "timeout")


def test_metric_columns_follow_the_dataclass_order() -> None:
    assert tuple(item.name for item in dataclasses.fields(EpisodeMetrics)) == METRIC_COLUMNS
    assert METRIC_COLUMNS[:2] == ("success", "failure_category")
    assert METRIC_COLUMNS[-2:] == ("steps", "duration")


def test_success_episode_primary_and_secondary_metrics() -> None:
    metrics = compute_metrics(make_trace(), REFERENCE)
    assert metrics.success is True
    assert metrics.failure_category is None
    assert metrics.terminal_miss == pytest.approx(0.1)
    assert metrics.terminal_speed == pytest.approx(math.hypot(0.03, -0.04))
    assert metrics.touchdown_miss == pytest.approx(0.04)
    assert metrics.touchdown_speed == pytest.approx(0.05)
    assert metrics.touchdown_vx == pytest.approx(0.03)
    assert metrics.touchdown_vz == pytest.approx(-0.04)
    assert metrics.touchdown_abs_theta == pytest.approx(0.05)
    assert metrics.touchdown_abs_omega == pytest.approx(0.2)
    assert metrics.steps == 3
    assert metrics.duration == pytest.approx(1.5)


@pytest.mark.parametrize("outcome", ["tilt_limit", "out_of_bounds", "timeout"])
def test_non_touchdown_failures_have_nan_secondary_metrics(outcome: str) -> None:
    metrics = compute_metrics(failure_trace(outcome), REFERENCE)
    assert metrics.success is False
    assert metrics.failure_category == outcome
    assert metrics.terminal_miss == pytest.approx(0.1)
    assert metrics.terminal_speed == pytest.approx(0.05)
    for name in (
        "touchdown_miss",
        "touchdown_speed",
        "touchdown_vx",
        "touchdown_vz",
        "touchdown_abs_theta",
        "touchdown_abs_omega",
    ):
        assert math.isnan(getattr(metrics, name))


def test_hard_touchdown_has_secondary_metrics_and_failure_category() -> None:
    metrics = compute_metrics(make_trace(outcome="hard_touchdown"), REFERENCE)
    assert metrics.success is False
    assert metrics.failure_category == "hard_touchdown"
    assert metrics.touchdown_speed == pytest.approx(0.05)


def test_rms_errors_against_the_reference_profile() -> None:
    metrics = compute_metrics(make_trace(), REFERENCE)
    assert metrics.rms_position_error == pytest.approx(math.sqrt((0.04 + 0.01 + 0.01) / 3))
    errors = [
        math.hypot(0.0, -0.3 - -0.3),
        math.hypot(0.0, -0.2 - -0.15),
        math.hypot(0.03, -0.04 - -0.05),
    ]
    assert metrics.rms_velocity_error == pytest.approx(
        math.sqrt(sum(value**2 for value in errors) / 3)
    )


def test_control_effort_and_smoothness() -> None:
    metrics = compute_metrics(make_trace(), REFERENCE)
    effort = (0.0 + 0.0) + (0.2**2 + 0.2**2) + (0.1**2 + 0.2**2)
    assert metrics.control_effort == pytest.approx(effort * DT)
    smoothness = (0.2**2 + 0.2**2) + (0.3**2 + 0.4**2)
    assert metrics.control_smoothness == pytest.approx(smoothness)


def test_single_step_smoothness_is_zero() -> None:
    trace = make_trace(
        states=STATES[:1],
        commands=COMMANDS[:1],
        soft_violations=[True],
        step_times=[0.01],
        terminal_state=STATES[0],
    )
    metrics = compute_metrics(trace, REFERENCE)
    assert metrics.control_smoothness == 0.0
    assert metrics.soft_violation_fraction == 1.0
    assert metrics.step_time_mean == pytest.approx(0.01)
    assert metrics.step_time_p95 == pytest.approx(0.01)


def test_soft_violation_fraction() -> None:
    assert compute_metrics(make_trace(), REFERENCE).soft_violation_fraction == pytest.approx(1 / 3)


def test_step_time_statistics() -> None:
    times = np.linspace(0.001, 0.02, 3)
    metrics = compute_metrics(make_trace(step_times=times), REFERENCE)
    assert metrics.step_time_mean == pytest.approx(float(np.mean(times)))
    assert metrics.step_time_p95 == pytest.approx(float(np.percentile(times, 95)))


def test_without_diagnostics_optional_metrics_are_nan() -> None:
    metrics = compute_metrics(make_trace(), REFERENCE)
    for name in (
        "residual_mean_throttle",
        "residual_mean_torque",
        "residual_bound_fraction",
        "residual_clip_fraction",
        "solve_time_mean",
        "solve_time_p95",
        "fallback_count",
    ):
        assert math.isnan(getattr(metrics, name))


def test_baseline_style_diagnostics_do_not_define_optional_metrics() -> None:
    diagnostics = tuple({"theta_des": 0.0} for _ in range(3))
    metrics = compute_metrics(make_trace(diagnostics=diagnostics), REFERENCE)
    assert math.isnan(metrics.solve_time_mean)
    assert math.isnan(metrics.residual_mean_throttle)


def test_mpc_diagnostics_define_solve_time_and_fallback_count() -> None:
    solve = [0.01, 0.02, 0.05]
    flags = [False, True, True]
    diagnostics = tuple(
        {"solve_time": time, "fallback_used": flag} for time, flag in zip(solve, flags, strict=True)
    )
    metrics = compute_metrics(make_trace(diagnostics=diagnostics), REFERENCE)
    assert metrics.solve_time_mean == pytest.approx(float(np.mean(solve)))
    assert metrics.solve_time_p95 == pytest.approx(float(np.percentile(solve, 95)))
    assert metrics.fallback_count == 2.0
    assert math.isnan(metrics.residual_mean_throttle)


def test_residual_diagnostics_define_usage_and_bound_fraction() -> None:
    scaled = [[0.1, -0.2], [-0.3, 0.0], [0.2, 0.4]]
    unit = [[0.5, -1.0], [-0.5, 0.0], [0.4, 0.5]]
    clipped = [False, True, False]
    diagnostics = tuple(
        {"scaled_residual": s, "residual": u, "clip_active": c}
        for s, u, c in zip(scaled, unit, clipped, strict=True)
    )
    metrics = compute_metrics(make_trace(diagnostics=diagnostics), REFERENCE)
    assert metrics.residual_mean_throttle == pytest.approx(0.2)
    assert metrics.residual_mean_torque == pytest.approx(0.2)
    assert metrics.residual_bound_fraction == pytest.approx(1 / 3)
    assert metrics.residual_clip_fraction == pytest.approx(1 / 3)


def test_diagnostics_missing_a_key_on_one_step_give_nan() -> None:
    diagnostics = ({"solve_time": 0.1}, {}, {"solve_time": 0.1})
    assert math.isnan(
        compute_metrics(make_trace(diagnostics=diagnostics), REFERENCE).solve_time_mean
    )


def test_to_mapping_encodes_no_failure_and_keeps_every_column() -> None:
    success = compute_metrics(make_trace(), REFERENCE).to_mapping()
    assert list(success) == list(METRIC_COLUMNS)
    assert success["failure_category"] == NO_FAILURE
    failed = compute_metrics(failure_trace("timeout"), REFERENCE).to_mapping()
    assert failed["failure_category"] == "timeout"


def test_trace_arrays_are_copied_and_read_only() -> None:
    commands = np.array(COMMANDS)
    trace = make_trace(commands=commands)
    commands[0, 0] = 9.0
    assert trace.commands[0, 0] == 0.5
    for array in (trace.states, trace.commands, trace.step_times, trace.soft_violations):
        assert not array.flags.writeable
    assert trace.steps == 3


@pytest.mark.parametrize(
    ("changes", "error", "match"),
    [
        ({"outcome": "landed"}, ValueError, "outcome must be one of"),
        ({"outcome": None}, ValueError, "outcome must be one of"),
        ({"dt": True}, TypeError, "dt must be a number"),
        ({"dt": "0.5"}, TypeError, "dt must be a number"),
        ({"dt": 0.0}, ValueError, "dt must be positive"),
        ({"dt": math.nan}, ValueError, "dt must be positive"),
        ({"commands": []}, ValueError, "at least one step"),
        ({"commands": np.zeros((0, 2))}, ValueError, "at least one step"),
        ({"states": STATES[:2]}, ValueError, "states must have shape"),
        ({"commands": [[0.5, 0.0, 0.1]] * 3}, ValueError, "commands must have shape"),
        ({"states": [[math.nan] * 6] * 3}, ValueError, "states must be finite"),
        ({"step_times": [0.1, 0.1]}, ValueError, "step_times must have shape"),
        ({"step_times": [0.1, -0.1, 0.1]}, ValueError, "step_times must be non-negative"),
        ({"terminal_state": [0.0] * 5}, ValueError, "terminal_state must have shape"),
        ({"hover": [0.5]}, ValueError, "hover must have shape"),
        ({"soft_violations": [True]}, ValueError, "soft_violations must have shape"),
        ({"touchdown_state": None}, ValueError, "inconsistent"),
        ({"outcome": "timeout"}, ValueError, "inconsistent"),
        ({"touchdown_state": [0.0] * 5}, ValueError, "touchdown_state must have shape"),
        ({"diagnostics": ({},)}, ValueError, "diagnostics must have 3 entries"),
    ],
)
def test_trace_validation(changes: dict[str, Any], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        make_trace(**changes)


def test_compute_metrics_checks_argument_types() -> None:
    with pytest.raises(TypeError, match="trace must be EpisodeTrace"):
        compute_metrics("trace", REFERENCE)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="reference must be ReferenceProfile"):
        compute_metrics(make_trace(), None)  # type: ignore[arg-type]
