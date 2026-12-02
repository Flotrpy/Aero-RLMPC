from __future__ import annotations

import dataclasses
import math
import warnings

import cvxpy as cp
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.linalg import LinAlgError

from aero_rlmpc.atmosphere import AtmosphereParams
from aero_rlmpc.controllers import mpc_problem
from aero_rlmpc.controllers.mpc_config import MPCConfig
from aero_rlmpc.controllers.mpc_problem import (
    SOLVED_STATUSES,
    MPCProblem,
    QPSolution,
    horizon_reference,
    terminal_cost,
)
from aero_rlmpc.dynamics import OMEGA, THETA, VX, VZ, VehicleParams, X, Z, linearize_discrete
from aero_rlmpc.envs import EnvConfig, ReferenceProfile

PROFILE = ReferenceProfile(v_min=0.05, kappa=0.3)
DT = 0.05
TILT_LIMIT = EnvConfig().limits.soft_tilt
BOX = EnvConfig().initial_state
HOVER = np.array([VehicleParams().hover_throttle, 0.0])
FAST = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def test_reference_shape_and_zero_channels() -> None:
    states = horizon_reference(2.0, PROFILE, DT, 20)
    assert states.shape == (21, 6)
    for channel in (X, VX, THETA, OMEGA):
        assert np.all(states[:, channel] == 0.0)


def test_reference_starts_at_the_estimate_and_follows_the_profile() -> None:
    states = horizon_reference(2.0, PROFILE, DT, 20)
    assert states[0, Z] == 2.0
    for index in range(20):
        assert states[index, VZ] == PROFILE.velocity(states[index, Z])[1]
        assert states[index + 1, Z] == pytest.approx(
            max(states[index, Z] + DT * states[index, VZ], 0.0)
        )
    assert states[-1, VZ] == PROFILE.velocity(states[-1, Z])[1]


def test_reference_altitude_is_monotone_and_non_negative() -> None:
    states = horizon_reference(1.0, PROFILE, DT, 60)
    assert np.all(np.diff(states[:, Z]) <= 0.0)
    assert np.all(states[:, Z] >= 0.0)


def test_reference_clamps_at_the_ground_with_the_minimum_speed() -> None:
    states = horizon_reference(0.01, PROFILE, DT, 5)
    assert np.all(states[4:, Z] == 0.0)
    assert np.all(states[:, Z] >= 0.0)
    assert np.all(states[:, VZ] == -PROFILE.v_min)


def test_reference_from_a_negative_estimate_starts_below_and_clamps_up() -> None:
    states = horizon_reference(-0.02, PROFILE, DT, 3)
    assert states[0, Z] == -0.02
    assert np.all(states[1:, Z] == 0.0)
    assert states[0, VZ] == -PROFILE.v_min


def test_reference_uses_the_exponential_profile_above_the_knee() -> None:
    states = horizon_reference(3.0, PROFILE, DT, 1)
    assert states[0, VZ] == pytest.approx(-0.9)
    assert states[1, Z] == pytest.approx(3.0 - 0.9 * DT)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"altitude": math.nan}, ValueError),
        ({"altitude": "1"}, TypeError),
        ({"dt": 0.0}, ValueError),
        ({"dt": math.inf}, ValueError),
        ({"horizon": 0}, ValueError),
        ({"horizon": 2.5}, ValueError),
        ({"horizon": True}, ValueError),
    ],
)
def test_reference_validation(kwargs: dict[str, object], error: type[Exception]) -> None:
    arguments: dict[str, object] = {
        "altitude": 1.0,
        "reference": PROFILE,
        "dt": DT,
        "horizon": 4,
    }
    arguments.update(kwargs)
    with pytest.raises(error):
        horizon_reference(**arguments)  # type: ignore[arg-type]


def test_terminal_cost_is_symmetric_positive_definite() -> None:
    cost = terminal_cost(MPCConfig(), VehicleParams(), AtmosphereParams(), DT)
    assert cost.shape == (6, 6)
    np.testing.assert_allclose(cost, cost.T, atol=1e-12)
    assert np.linalg.eigvalsh(cost)[0] > 0.0


def test_terminal_cost_solves_the_riccati_equation() -> None:
    config, vehicle = MPCConfig(), VehicleParams()
    cost = terminal_cost(config, vehicle, AtmosphereParams(), DT)
    state = np.zeros(6)
    state[Z] = 1.0
    model = linearize_discrete(
        state, [vehicle.hover_throttle, 0.0], vehicle, AtmosphereParams(), DT
    )
    q, r = np.diag(config.q), np.diag(config.r)
    gain = np.linalg.solve(r + model.B.T @ cost @ model.B, model.B.T @ cost @ model.A)
    closed = model.A - model.B @ gain
    residual = model.A.T @ cost @ closed + q
    np.testing.assert_allclose(cost, residual, atol=1e-8 * np.max(np.abs(cost)))
    assert np.max(np.abs(np.linalg.eigvals(closed))) < 1.0


def test_terminal_cost_grows_with_the_state_weights() -> None:
    base = terminal_cost(MPCConfig(), VehicleParams(), AtmosphereParams(), DT)
    heavy = terminal_cost(
        MPCConfig(q=(40.0, 10.0, 20.0, 40.0, 40.0, 2.0)), VehicleParams(), AtmosphereParams(), DT
    )
    assert np.linalg.eigvalsh(heavy - base)[0] > 0.0


def test_terminal_cost_reports_riccati_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise LinAlgError("no stabilizing solution")

    monkeypatch.setattr(mpc_problem, "solve_discrete_are", fail)
    with pytest.raises(ValueError, match="terminal cost DARE failed"):
        terminal_cost(MPCConfig(), VehicleParams(), AtmosphereParams(), DT)


@pytest.mark.parametrize("bad", [np.full((6, 6), np.nan), -np.eye(6)])
def test_terminal_cost_rejects_invalid_solutions(
    monkeypatch: pytest.MonkeyPatch, bad: np.ndarray
) -> None:
    monkeypatch.setattr(mpc_problem, "solve_discrete_are", lambda *args, **kwargs: bad)
    with pytest.raises(ValueError, match="non-finite or indefinite"):
        terminal_cost(MPCConfig(), VehicleParams(), AtmosphereParams(), DT)


def test_terminal_cost_vanishes_without_state_weights() -> None:
    config = MPCConfig(q=(0.0,) * 6)
    cost = terminal_cost(config, VehicleParams(), AtmosphereParams(), DT)
    assert np.allclose(cost, 0.0, atol=1e-9)


@pytest.fixture(scope="module")
def qp() -> MPCProblem:
    return MPCProblem(MPCConfig(), VehicleParams(), AtmosphereParams(), PROFILE, DT, TILT_LIMIT)


def linearized(state: np.ndarray, action: np.ndarray = HOVER) -> object:
    return linearize_discrete(state, action, VehicleParams(), AtmosphereParams(), DT)


def check_solution(
    qp: MPCProblem, solution: QPSolution, state: np.ndarray, model: object, tol: float = 1e-5
) -> None:
    horizon = qp.config.horizon
    assert solution.status in SOLVED_STATUSES
    assert solution.states.shape == (horizon + 1, 6)
    assert solution.actions.shape == (horizon, 2)
    np.testing.assert_allclose(solution.states[0], state, atol=tol)
    predicted = solution.states[:-1] @ model.A.T + solution.actions @ model.B.T + model.c  # type: ignore[attr-defined]
    np.testing.assert_allclose(solution.states[1:], predicted, atol=tol)
    assert np.all(solution.actions[:, 0] >= -tol)
    assert np.all(solution.actions[:, 0] <= 1.0 + tol)
    assert np.all(np.abs(solution.actions[:, 1]) <= 1.0 + tol)
    assert np.all(solution.tilt_slack >= -tol)
    assert np.all(solution.altitude_slack >= -tol)
    assert np.all(np.abs(solution.states[:, THETA]) <= TILT_LIMIT + solution.tilt_slack + tol)
    floor = qp.config.altitude_floor
    assert np.all(solution.states[:, Z] >= floor - solution.altitude_slack - tol)


def test_problem_is_dpp_with_declared_parameters(qp: MPCProblem) -> None:
    assert qp.problem.is_dcp()
    assert qp.problem.is_dpp()
    assert len(qp.problem.parameters()) == 6


def test_problem_exposes_its_settings(qp: MPCProblem) -> None:
    assert qp.tilt_limit == TILT_LIMIT
    np.testing.assert_array_equal(qp.hover_action, HOVER)
    np.testing.assert_allclose(
        qp.terminal_cost, terminal_cost(MPCConfig(), VehicleParams(), AtmosphereParams(), DT)
    )
    qp.hover_action[0] = 5.0
    np.testing.assert_array_equal(qp.hover_action, HOVER)


@given(
    st.tuples(
        *(
            st.floats(low, high, allow_nan=False)
            for low, high in zip(BOX.low, BOX.high, strict=True)
        )
    )
)
@FAST
def test_feasible_from_the_initial_state_box(qp: MPCProblem, sample: tuple[float, ...]) -> None:
    state = np.array(sample)
    model = linearized(state)
    check_solution(qp, qp.solve(model, state, HOVER), state, model)


@given(
    st.tuples(
        st.floats(-1.5, 1.5),
        st.floats(-0.1, 3.0),
        st.floats(-0.6, 0.6),
        st.floats(-1.5, 0.5),
        st.floats(-0.9, 0.9),
        st.floats(-1.0, 1.0),
    ),
    st.tuples(st.floats(0.0, 1.0), st.floats(-1.0, 1.0)),
)
@FAST
def test_feasible_from_perturbed_states(
    qp: MPCProblem, sample: tuple[float, ...], previous: tuple[float, float]
) -> None:
    state, action = np.array(sample), np.array(previous)
    model = linearized(state, action)
    check_solution(qp, qp.solve(model, state, action), state, model, tol=1e-4)


def test_tilt_beyond_the_soft_limit_is_paid_for_by_slack(qp: MPCProblem) -> None:
    state = np.array([0.0, 1.0, 0.0, -0.3, 0.7, 0.0])
    solution = qp.solve(linearized(state), state, HOVER)
    assert solution.tilt_slack[0] == pytest.approx(0.7 - TILT_LIMIT, abs=1e-5)
    assert solution.tilt_slack[-1] < solution.tilt_slack[0]


def test_altitude_below_the_floor_is_paid_for_by_slack(qp: MPCProblem) -> None:
    floor = qp.config.altitude_floor
    state = np.array([0.0, floor - 0.05, 0.0, -0.1, 0.0, 0.0])
    solution = qp.solve(linearized(state), state, HOVER)
    assert solution.altitude_slack[0] == pytest.approx(0.05, abs=1e-5)


def test_the_altitude_floor_sets_where_the_plan_may_go(qp: MPCProblem) -> None:
    state = np.array([0.0, 0.02, 0.0, -0.05, 0.0, 0.0])
    model = linearized(state)
    lenient = qp.solve(model, state, HOVER)
    strict_problem = MPCProblem(
        MPCConfig(altitude_floor=0.0), VehicleParams(), AtmosphereParams(), PROFILE, DT, TILT_LIMIT
    )
    strict = strict_problem.solve(model, state, HOVER)
    assert np.min(lenient.states[:, Z]) < 0.0 <= np.min(strict.states[:, Z]) + 1e-6


def test_slack_is_inactive_inside_the_limits(qp: MPCProblem) -> None:
    state = np.array([0.2, 1.5, 0.0, -0.4, 0.05, 0.0])
    solution = qp.solve(linearized(state), state, HOVER)
    assert np.max(solution.tilt_slack) < 1e-6
    assert np.max(solution.altitude_slack) < 1e-6


def test_objective_matches_the_stated_cost(qp: MPCProblem) -> None:
    config = qp.config
    state = np.array([0.3, 1.2, 0.05, -0.4, 0.05, 0.0])
    previous = np.array([0.6, 0.2])
    solution = qp.solve(linearized(state), state, previous)
    targets = horizon_reference(state[Z], PROFILE, DT, config.horizon)
    q, r, r_delta = np.array(config.q), np.array(config.r), np.array(config.r_delta)
    error = solution.states - targets
    steps = np.diff(np.vstack([previous, solution.actions]), axis=0)
    expected = (
        np.sum(q * error[:-1] ** 2)
        + np.sum(r * (solution.actions - HOVER) ** 2)
        + np.sum(r_delta * steps**2)
        + error[-1] @ qp.terminal_cost @ error[-1]
        + config.slack_weight * (solution.tilt_slack.sum() + solution.altitude_slack.sum())
    )
    assert solution.objective == pytest.approx(expected, rel=1e-6)


def test_previous_action_enters_through_the_rate_penalty() -> None:
    config = MPCConfig(r=(10.0, 10.0), r_delta=(1000.0, 1000.0))
    problem = MPCProblem(config, VehicleParams(), AtmosphereParams(), PROFILE, DT, TILT_LIMIT)
    state = np.array([0.0, 1.0, 0.0, -0.3, 0.0, 0.0])
    model = linearized(state)
    low = problem.solve(model, state, np.array([0.1, 0.0])).actions[0]
    high = problem.solve(model, state, np.array([0.9, 0.0])).actions[0]
    assert low[0] < HOVER[0] < high[0]


def test_solution_depends_on_parameters_without_recompiling(qp: MPCProblem) -> None:
    left = np.array([-0.4, 1.5, 0.0, -0.4, 0.0, 0.0])
    right = left * np.array([-1.0, 1.0, -1.0, 1.0, -1.0, -1.0])
    first = qp.solve(linearized(left), left, HOVER).actions[0]
    second = qp.solve(linearized(right), right, HOVER).actions[0]
    assert first[1] * second[1] < 0.0
    again = qp.solve(linearized(left), left, HOVER).actions[0]
    np.testing.assert_allclose(again, first, atol=1e-9)


def test_solve_rejects_malformed_inputs(qp: MPCProblem) -> None:
    state = np.zeros(6)
    state[Z] = 1.0
    with pytest.raises(ValueError, match="state"):
        qp.solve(linearized(state), np.zeros(5), HOVER)
    with pytest.raises(ValueError, match="action"):
        qp.solve(linearized(state), state, np.zeros(3))


def test_warm_start_flag_does_not_change_the_answer() -> None:
    state = np.array([0.3, 1.2, 0.05, -0.4, 0.05, 0.0])
    model = linearized(state)
    actions = []
    for flag in (True, False):
        problem = MPCProblem(
            MPCConfig(warm_start=flag), VehicleParams(), AtmosphereParams(), PROFILE, DT, TILT_LIMIT
        )
        problem.solve(model, state, HOVER)
        actions.append(problem.solve(model, state, HOVER).actions)
    np.testing.assert_allclose(actions[0], actions[1], atol=1e-7)


def test_horizon_one_is_supported() -> None:
    problem = MPCProblem(
        MPCConfig(horizon=1), VehicleParams(), AtmosphereParams(), PROFILE, DT, TILT_LIMIT
    )
    state = np.array([0.3, 1.2, 0.05, -0.4, 0.05, 0.0])
    solution = problem.solve(linearized(state), state, HOVER)
    assert solution.actions.shape == (1, 2)
    assert solution.states.shape == (2, 6)


def test_the_inaccurate_solution_warning_is_handled_through_the_status(
    qp: MPCProblem, monkeypatch: pytest.MonkeyPatch
) -> None:
    def warn(**kwargs: object) -> None:
        warnings.warn("Solution may be inaccurate. Try another solver.", UserWarning, stacklevel=2)

    monkeypatch.setattr(qp.problem, "solve", warn)
    state = np.array([0.3, 1.2, 0.05, -0.4, 0.05, 0.0])
    assert qp.solve(linearized(state), state, HOVER).status in SOLVED_STATUSES
    monkeypatch.setattr(
        qp.problem, "solve", lambda **kwargs: warnings.warn("other", UserWarning, stacklevel=2)
    )
    with pytest.warns(UserWarning, match="other"):
        qp.solve(linearized(state), state, HOVER)


def test_unsolved_problem_returns_nan_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = MPCProblem(
        MPCConfig(horizon=4), VehicleParams(), AtmosphereParams(), PROFILE, DT, TILT_LIMIT
    )

    def clear(**kwargs: object) -> None:
        for variable in problem.problem.variables():
            variable.value = None

    monkeypatch.setattr(problem.problem, "solve", clear)
    state = np.array([0.3, 1.2, 0.05, -0.4, 0.05, 0.0])
    solution = problem.solve(linearized(state), state, HOVER)
    assert solution.states.shape == (5, 6)
    assert solution.actions.shape == (4, 2)
    assert np.all(np.isnan(solution.states)) and np.all(np.isnan(solution.actions))
    assert np.all(np.isnan(solution.tilt_slack)) and np.all(np.isnan(solution.altitude_slack))
    assert math.isnan(solution.objective)


def test_construction_fails_clearly_when_the_nominal_hover_is_unsolved() -> None:
    with pytest.raises(RuntimeError, match="unsolved at the nominal hover"):
        MPCProblem(
            MPCConfig(max_iter=1), VehicleParams(), AtmosphereParams(), PROFILE, DT, TILT_LIMIT
        )


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("config", None, TypeError),
        ("vehicle", None, TypeError),
        ("atmosphere", None, TypeError),
        ("reference", None, TypeError),
        ("dt", 0.0, ValueError),
        ("dt", math.nan, ValueError),
        ("tilt_limit", 0.0, ValueError),
        ("tilt_limit", math.pi / 2.0, ValueError),
    ],
)
def test_constructor_validation(name: str, value: object, error: type[Exception]) -> None:
    arguments: dict[str, object] = {
        "config": MPCConfig(horizon=2),
        "vehicle": VehicleParams(),
        "atmosphere": AtmosphereParams(),
        "reference": PROFILE,
        "dt": DT,
        "tilt_limit": TILT_LIMIT,
    }
    arguments[name] = value
    with pytest.raises(error):
        MPCProblem(**arguments)  # type: ignore[arg-type]


def test_qp_solution_solved_property() -> None:
    solved = QPSolution(
        cp.OPTIMAL, np.zeros((2, 6)), np.zeros((1, 2)), 0.0, np.zeros(2), np.zeros(2)
    )
    assert solved.solved
    assert dataclasses.replace(solved, status=cp.OPTIMAL_INACCURATE).solved
    assert not dataclasses.replace(solved, status=cp.INFEASIBLE).solved
