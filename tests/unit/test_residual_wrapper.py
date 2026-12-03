from __future__ import annotations

import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from gymnasium import spaces

from aero_rlmpc.controllers import (
    RESIDUAL_OBSERVATION_DIM,
    BaselineGains,
    MPCConfig,
    MPCController,
    ResidualConfig,
    combine,
    residual_observation,
)
from aero_rlmpc.envs import ResidualActionWrapper, make_env

SEED = 50_000
HORIZON = 5


def build_mpc(horizon: int = HORIZON) -> MPCController:
    return MPCController.from_config(
        MPCConfig(horizon=horizon), make_env("calm_nominal").config, BaselineGains()
    )


def build_wrapper(config: ResidualConfig | None = None) -> ResidualActionWrapper:
    return ResidualActionWrapper(make_env("calm_nominal"), build_mpc(), config)


def test_spaces_follow_the_specification() -> None:
    env = build_wrapper()
    assert isinstance(env.observation_space, spaces.Box)
    assert env.observation_space.shape == (RESIDUAL_OBSERVATION_DIM,)
    assert np.all(np.isneginf(env.observation_space.low))
    assert np.all(np.isposinf(env.observation_space.high))
    assert isinstance(env.action_space, spaces.Box)
    np.testing.assert_array_equal(env.action_space.low, [-1.0, -1.0])
    np.testing.assert_array_equal(env.action_space.high, [1.0, 1.0])
    assert env.action_space.dtype == np.float64
    assert env.config == ResidualConfig()
    assert isinstance(env.mpc, MPCController)


def test_config_must_be_a_residual_config() -> None:
    with pytest.raises(TypeError, match="ResidualConfig"):
        ResidualActionWrapper(make_env("calm_nominal"), build_mpc(), 0.2)  # type: ignore[arg-type]


def test_reset_returns_the_residual_observation() -> None:
    env = build_wrapper()
    features, info = env.reset(options={"episode_seed": SEED})
    assert features.shape == (RESIDUAL_OBSERVATION_DIM,)
    assert env.observation_space.contains(features)
    reference_env, reference_mpc = make_env("calm_nominal"), build_mpc()
    observation, _ = reference_env.reset(options={"episode_seed": SEED})
    reference_mpc.reset(SEED)
    solution = reference_mpc.solve(observation)
    expected = residual_observation(
        observation, solution.action, solution.predicted_next_state, False
    )
    np.testing.assert_array_equal(features, expected)
    np.testing.assert_array_equal(info["u_base"], solution.action)
    assert info["fallback"] is False
    assert info["episode_seed"] == SEED


def test_step_applies_the_combined_action_and_logs_the_residual() -> None:
    env = build_wrapper()
    twin = make_env("calm_nominal")
    features, _ = env.reset(options={"episode_seed": SEED})
    twin.reset(options={"episode_seed": SEED})
    beta = ResidualConfig().beta
    for action in ([0.5, -0.5], [1.0, 1.0], [-3.0, 7.0], [0.0, 0.0]):
        u_base = features[7:9].copy()
        command, diagnostics = combine(u_base, action, beta)
        features, reward, terminated, truncated, info = env.step(np.array(action))
        _, twin_reward, *_, twin_info = twin.step(command)
        np.testing.assert_array_equal(info["action_applied"], twin_info["action_applied"])
        assert reward == twin_reward
        np.testing.assert_array_equal(info["u_base"], u_base)
        np.testing.assert_array_equal(info["residual"], diagnostics["residual"])
        np.testing.assert_array_equal(info["scaled_residual"], diagnostics["scaled_residual"])
        assert info["clip_active"] == diagnostics["clip_active"]
        assert info["non_finite_output"] is False
        assert info["fallback"] is False
        assert info["mpc_solve_time"] > 0.0
        assert not (terminated or truncated)
        assert features.shape == (RESIDUAL_OBSERVATION_DIM,)


def test_the_applied_action_is_fed_back_to_the_mpc(monkeypatch: pytest.MonkeyPatch) -> None:
    env = build_wrapper()
    recorded: list[np.ndarray] = []
    original = env.mpc.set_previous_action

    def record(action: Any) -> None:
        recorded.append(np.array(action))
        original(action)

    monkeypatch.setattr(env.mpc, "set_previous_action", record)
    env.reset(options={"episode_seed": SEED})
    assert recorded == []
    for action in ([1.0, 1.0], [-1.0, 0.5]):
        _, _, _, _, info = env.step(np.array(action))
        np.testing.assert_array_equal(recorded[-1], info["action_applied"])
    assert len(recorded) == 2
    assert not np.allclose(recorded[0], env.mpc.previous_action)


def test_feedback_changes_the_next_base_action() -> None:
    fed = build_wrapper()
    plain = build_mpc()
    first, _ = fed.reset(options={"episode_seed": SEED})
    plain.reset(SEED)
    plain.solve(first[:7])
    second, *_ = fed.step(np.ones(2))
    unfed = plain.solve(second[:7]).action
    assert not np.array_equal(second[7:9], unfed)


def test_zero_residual_reproduces_the_mpc_closed_loop_exactly() -> None:
    wrapped = ResidualActionWrapper(make_env("calm_nominal"), build_mpc())
    reference_env, reference_mpc = make_env("calm_nominal"), build_mpc()
    wrapped.reset(options={"episode_seed": SEED})
    observation, _ = reference_env.reset(options={"episode_seed": SEED})
    reference_mpc.reset(SEED)
    for _ in range(12):
        action, _ = reference_mpc.act(observation)
        observation, _, terminated, truncated, reference_info = reference_env.step(action)
        _, _, _, _, info = wrapped.step(np.zeros(2))
        np.testing.assert_array_equal(info["action_applied"], reference_info["action_applied"])
        np.testing.assert_array_equal(info["state"], reference_info["state"])
        assert not (terminated or truncated)


def test_non_finite_policy_output_applies_the_base_action() -> None:
    env = build_wrapper()
    features, _ = env.reset(options={"episode_seed": SEED})
    _, _, _, _, info = env.step(np.array([np.nan, 0.0]))
    assert info["non_finite_output"] is True
    np.testing.assert_array_equal(info["action_applied"], features[7:9])


def test_episodes_are_deterministic_for_a_fixed_seed() -> None:
    def rollout() -> tuple[list[np.ndarray], list[np.ndarray]]:
        env = build_wrapper()
        features, _ = env.reset(options={"episode_seed": SEED})
        observations, applied = [features], []
        for index in range(8):
            action = np.array([np.sin(index), np.cos(index)])
            features, _, _, _, info = env.step(action)
            observations.append(features)
            applied.append(info["action_applied"])
        return observations, applied

    first, second = rollout(), rollout()
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(np.array(left), np.array(right))


def test_reset_restarts_the_mpc_for_every_episode() -> None:
    env = build_wrapper()
    first, _ = env.reset(options={"episode_seed": SEED})
    for _ in range(3):
        env.step(np.ones(2))
    again, _ = env.reset(options={"episode_seed": SEED})
    np.testing.assert_array_equal(first, again)


def test_step_requires_a_reset() -> None:
    with pytest.raises(RuntimeError, match="reset"):
        build_wrapper().step(np.zeros(2))


def test_terminal_steps_still_return_a_residual_observation() -> None:
    env = build_wrapper()
    env.reset(options={"episode_seed": 1, "initial_state": [0.0, 0.3, 0.0, -1.5, 0.0, 0.0]})
    done = False
    steps = 0
    while not done:
        features, _, terminated, truncated, info = env.step(np.zeros(2))
        done = terminated or truncated
        steps += 1
        assert features.shape == (RESIDUAL_OBSERVATION_DIM,)
        assert np.all(np.isfinite(features))
    assert info["outcome"] != "timeout"
    assert steps < 20


@pytest.mark.parametrize(
    "module",
    [
        "aero_rlmpc.envs",
        "aero_rlmpc.controllers",
        "aero_rlmpc.envs.wrappers",
        "aero_rlmpc.controllers.mpc",
        "aero_rlmpc.controllers.baseline",
    ],
)
def test_modules_import_first_without_cycles(module: str) -> None:
    code = f"import {module}, aero_rlmpc.envs, aero_rlmpc.controllers"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
