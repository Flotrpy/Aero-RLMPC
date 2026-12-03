from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aero_rlmpc.controllers import (
    CHANNEL_RANGE,
    OBSERVATION_DIM,
    RESIDUAL_ACTION_DIM,
    RESIDUAL_OBSERVATION_DIM,
    ResidualConfig,
    combine,
    residual_observation,
)

FAST = settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
BETA = ResidualConfig().beta
OBSERVATION = np.array([0.3, 1.2, 0.05, -0.4, 0.05, 0.0, 0.5])
PREDICTION = np.array([0.31, 1.18, 0.05, -0.39, 0.05, 0.01])


def test_dimensions_follow_the_specification() -> None:
    assert RESIDUAL_ACTION_DIM == 2
    assert OBSERVATION_DIM == 7
    assert RESIDUAL_OBSERVATION_DIM == 16
    np.testing.assert_array_equal(CHANNEL_RANGE, [1.0, 2.0])


def test_default_configuration_gives_the_documented_scale() -> None:
    config = ResidualConfig()
    assert (config.rho_beta, config.sigma0) == (0.2, 0.1)
    np.testing.assert_allclose(config.beta, [0.2, 0.4])
    assert config.log_sigma0 == pytest.approx(math.log(0.1))
    np.testing.assert_allclose(ResidualConfig(rho_beta=0.05).beta, [0.05, 0.1])
    np.testing.assert_allclose(ResidualConfig(rho_beta=1).beta, [1.0, 2.0])
    assert isinstance(ResidualConfig(rho_beta=1).rho_beta, float)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"rho_beta": 0.0}, ValueError, "rho_beta"),
        ({"rho_beta": -0.1}, ValueError, "rho_beta"),
        ({"rho_beta": 1.01}, ValueError, "rho_beta"),
        ({"rho_beta": float("nan")}, ValueError, "rho_beta"),
        ({"rho_beta": True}, TypeError, "rho_beta"),
        ({"rho_beta": "0.2"}, TypeError, "rho_beta"),
        ({"sigma0": 0.0}, ValueError, "sigma0"),
        ({"sigma0": -1.0}, ValueError, "sigma0"),
        ({"sigma0": float("inf")}, ValueError, "sigma0"),
        ({"sigma0": None}, TypeError, "sigma0"),
    ],
)
def test_configuration_validation(
    kwargs: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        ResidualConfig(**kwargs)


def test_residual_observation_layout() -> None:
    u_base = np.array([0.55, -0.1])
    features = residual_observation(OBSERVATION, u_base, PREDICTION, False)
    assert features.shape == (RESIDUAL_OBSERVATION_DIM,)
    assert features.dtype == np.float64
    np.testing.assert_array_equal(features[:7], OBSERVATION)
    np.testing.assert_array_equal(features[7:9], u_base)
    np.testing.assert_array_equal(features[9:15], PREDICTION)
    assert features[15] == 0.0
    assert residual_observation(OBSERVATION, u_base, PREDICTION, True)[15] == 1.0


@pytest.mark.parametrize(
    ("observation", "u_base", "prediction", "match"),
    [
        (OBSERVATION[:6], [0.5, 0.0], PREDICTION, "observation"),
        (OBSERVATION, [0.5], PREDICTION, "u_base"),
        (OBSERVATION, [0.5, np.nan], PREDICTION, "u_base"),
        (OBSERVATION, [0.5, 0.0], PREDICTION[:5], "predicted_next_state"),
        (OBSERVATION, [0.5, 0.0], np.full(6, np.inf), "predicted_next_state"),
    ],
)
def test_residual_observation_rejects_malformed_inputs(
    observation: Any, u_base: Any, prediction: Any, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        residual_observation(observation, u_base, prediction, False)


def test_zero_residual_reproduces_the_base_action_exactly() -> None:
    u_base = np.array([0.5373, -0.2111])
    action, info = combine(u_base, [0.0, 0.0], BETA)
    np.testing.assert_array_equal(action, u_base)
    np.testing.assert_array_equal(info["scaled_residual"], [0.0, 0.0])
    assert not info["clip_active"]
    assert not info["non_finite_output"]


def test_residual_is_scaled_by_beta_and_logged() -> None:
    action, info = combine([0.5, 0.0], [0.5, -0.25], BETA)
    np.testing.assert_allclose(action, [0.6, -0.1])
    np.testing.assert_array_equal(info["u_base"], [0.5, 0.0])
    np.testing.assert_array_equal(info["residual"], [0.5, -0.25])
    np.testing.assert_allclose(info["scaled_residual"], [0.1, -0.1])
    np.testing.assert_allclose(info["u_raw"], [0.6, -0.1])
    assert not info["clip_active"]


def test_raw_residual_is_clipped_before_scaling() -> None:
    action, info = combine([0.5, 0.0], [5.0, -9.0], BETA)
    np.testing.assert_array_equal(info["residual"], [1.0, -1.0])
    np.testing.assert_allclose(info["scaled_residual"], BETA * [1.0, -1.0])
    np.testing.assert_allclose(action, [0.7, -0.4])
    infinite, info = combine([0.5, 0.0], [np.inf, -np.inf], BETA)
    np.testing.assert_allclose(infinite, [0.7, -0.4])
    assert not info["non_finite_output"]


def test_output_clip_is_applied_and_flagged() -> None:
    action, info = combine([0.95, 0.9], [1.0, 1.0], BETA)
    np.testing.assert_allclose(action, [1.0, 1.0])
    assert info["clip_active"]
    np.testing.assert_allclose(info["u_raw"], [1.15, 1.3])
    low, info = combine([0.05, -0.9], [-1.0, -1.0], BETA)
    np.testing.assert_allclose(low, [0.0, -1.0])
    assert info["clip_active"]
    _, info = combine([1.0, 0.0], [0.0, 1.0], BETA)
    assert not info["clip_active"]


def test_non_finite_output_falls_back_to_the_base_action() -> None:
    u_base = np.array([0.4, 0.3])
    action, info = combine(u_base, [np.nan, 0.5], BETA)
    np.testing.assert_array_equal(action, u_base)
    assert action is not u_base
    assert info["non_finite_output"]
    assert not info["clip_active"]
    np.testing.assert_array_equal(info["u_base"], u_base)


@pytest.mark.parametrize(
    ("u_base", "residual", "beta", "match"),
    [
        ([0.5], [0.0, 0.0], BETA, "u_base"),
        ([0.5, np.nan], [0.0, 0.0], BETA, "u_base"),
        ([1.2, 0.0], [0.0, 0.0], BETA, "action box"),
        ([0.5, -1.5], [0.0, 0.0], BETA, "action box"),
        ([0.5, 0.0], [0.0], BETA, "residual"),
        ([0.5, 0.0], [[0.0, 0.0]], BETA, "residual"),
        ([0.5, 0.0], [0.0, 0.0], [0.2], "beta"),
        ([0.5, 0.0], [0.0, 0.0], [0.2, np.inf], "beta"),
        ([0.5, 0.0], [0.0, 0.0], [0.2, 0.0], "beta"),
    ],
)
def test_combine_rejects_malformed_inputs(
    u_base: Any, residual: Any, beta: Any, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        combine(u_base, residual, beta)


@FAST
@given(
    st.floats(0.0, 1.0),
    st.floats(-1.0, 1.0),
    st.lists(st.floats(-1e12, 1e12), min_size=2, max_size=2),
    st.floats(0.01, 1.0),
)
def test_deviation_from_the_base_action_never_exceeds_beta(
    throttle: float, torque: float, residual: list[float], rho: float
) -> None:
    beta = ResidualConfig(rho_beta=rho).beta
    u_base = np.array([throttle, torque])
    action, info = combine(u_base, residual, beta)
    assert np.all(np.abs(action - u_base) <= beta + 1e-12)
    assert np.all(np.abs(info["scaled_residual"]) <= beta)
    assert np.all(np.abs(info["residual"]) <= 1.0)
    assert 0.0 <= action[0] <= 1.0
    assert -1.0 <= action[1] <= 1.0


@FAST
@given(st.floats(0.0, 1.0), st.floats(-1.0, 1.0), st.floats(0.01, 1.0))
def test_zero_residual_is_exact_for_every_base_action(
    throttle: float, torque: float, rho: float
) -> None:
    u_base = np.array([throttle, torque])
    action, _ = combine(u_base, np.zeros(2), ResidualConfig(rho_beta=rho).beta)
    np.testing.assert_array_equal(action, u_base)


def test_importing_the_helpers_does_not_import_torch() -> None:
    import subprocess
    import sys

    code = "import sys, aero_rlmpc.controllers; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
