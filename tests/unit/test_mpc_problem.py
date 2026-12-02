from __future__ import annotations

import math

import numpy as np
import pytest

from aero_rlmpc.controllers.mpc_problem import horizon_reference
from aero_rlmpc.dynamics import OMEGA, THETA, VX, VZ, X, Z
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
