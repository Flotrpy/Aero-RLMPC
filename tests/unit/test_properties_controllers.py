from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aero_rlmpc.controllers import BaselineController, BaselineGains, MPCConfig, MPCController
from aero_rlmpc.dynamics import clip_action
from aero_rlmpc.envs import EnvConfig

PROFILE = settings(max_examples=40, deadline=None, suppress_health_check=list(HealthCheck))
SOLVER_PROFILE = settings(max_examples=15, deadline=None, suppress_health_check=list(HealthCheck))

# Ranges the environment can actually produce before an episode terminates.
observations = st.tuples(
    st.floats(-2.0, 2.0),
    st.floats(0.0, 3.0),
    st.floats(-1.5, 1.5),
    st.floats(-2.0, 1.0),
    st.floats(-0.8, 0.8),
    st.floats(-2.0, 2.0),
    st.floats(0.0, 1.0),
).map(np.array)
wild = st.lists(st.floats(-1e6, 1e6), min_size=7, max_size=7).map(np.array)
actions = st.lists(st.floats(-1e12, 1e12), min_size=2, max_size=2).map(np.array)


@pytest.fixture(scope="module")
def baseline() -> BaselineController:
    return BaselineController.from_config(BaselineGains(), EnvConfig())


@pytest.fixture(scope="module")
def mpc() -> MPCController:
    return MPCController.from_config(MPCConfig(horizon=5), EnvConfig(), BaselineGains())


def assert_boxed(action: np.ndarray) -> None:
    assert action.shape == (2,)
    assert np.all(np.isfinite(action))
    assert 0.0 <= action[0] <= 1.0
    assert -1.0 <= action[1] <= 1.0


@PROFILE
@given(actions)
def test_clipping_is_idempotent_and_lands_in_the_action_box(action: np.ndarray) -> None:
    clipped = clip_action(action)
    assert_boxed(clipped)
    np.testing.assert_array_equal(clip_action(clipped), clipped)
    inside = np.array([0.5, 0.0])
    np.testing.assert_array_equal(clip_action(inside), inside)


@PROFILE
@given(st.one_of(observations, wild), st.integers(0, 2**32))
def test_baseline_action_is_boxed_for_any_finite_observation(
    baseline: BaselineController, observation: np.ndarray, seed: int
) -> None:
    baseline.reset(seed)
    assert_boxed(baseline.act(observation)[0])


@PROFILE
@given(st.lists(observations, min_size=2, max_size=8))
def test_baseline_replays_identically_after_reset(
    baseline: BaselineController, sequence: list[np.ndarray]
) -> None:
    runs = []
    for _ in range(2):
        baseline.reset(0)
        runs.append([baseline.act(observation)[0] for observation in sequence])
    np.testing.assert_array_equal(runs[0], runs[1])


@SOLVER_PROFILE
@given(observations)
def test_mpc_action_is_boxed_and_diagnostics_are_consistent(
    mpc: MPCController, observation: np.ndarray
) -> None:
    mpc.reset(0)
    action, info = mpc.act(observation)
    assert_boxed(action)
    assert bool(info["fallback_used"]) == (info["fallback"] != "none")
    if not info["fallback_used"]:
        assert np.all(np.isfinite(info["predicted_next_state"]))


@SOLVER_PROFILE
@given(st.lists(observations, min_size=2, max_size=4))
def test_mpc_replays_identically_after_reset(
    mpc: MPCController, sequence: list[np.ndarray]
) -> None:
    runs = []
    for _ in range(2):
        mpc.reset(0)
        runs.append([mpc.act(observation)[0] for observation in sequence])
    np.testing.assert_array_equal(runs[0], runs[1])
