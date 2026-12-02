from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import LinAlgError

from aero_rlmpc.atmosphere import AtmosphereParams
from aero_rlmpc.controllers import mpc_problem
from aero_rlmpc.controllers.mpc_config import MPCConfig
from aero_rlmpc.controllers.mpc_problem import horizon_reference, terminal_cost
from aero_rlmpc.dynamics import OMEGA, THETA, VX, VZ, VehicleParams, X, Z, linearize_discrete
from aero_rlmpc.envs import ReferenceProfile

PROFILE = ReferenceProfile(v_min=0.05, kappa=0.3)
DT = 0.05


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
