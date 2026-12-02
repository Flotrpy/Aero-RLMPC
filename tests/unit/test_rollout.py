from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.controllers import BaselineController, BaselineGains, Controller
from aero_rlmpc.dynamics import VehicleParams
from aero_rlmpc.envs import DescentEnv, ReferenceProfile, make_env
from aero_rlmpc.evaluation import EpisodeResult, run_episode, run_episodes

HOVER = np.array([0.5, 0.0])


class Fixed(Controller):
    def __init__(self, action: ArrayLike = HOVER) -> None:
        self.action = np.asarray(action, dtype=np.float64)
        self.seeds: list[int | None] = []
        self.observations: list[NDArray[np.float64]] = []

    def reset(self, seed: int | None = None) -> None:
        self.seeds.append(seed)

    def act(self, observation: ArrayLike) -> tuple[NDArray[np.float64], dict[str, Any]]:
        self.observations.append(np.asarray(observation))
        return self.action, {}


@pytest.fixture(scope="module")
def env() -> DescentEnv:
    return make_env("calm_nominal")


class Climber(BaselineController):
    def act(self, observation: ArrayLike) -> tuple[NDArray[np.float64], dict[str, Any]]:
        action, info = super().act(observation)
        action[0] = 0.6
        return action, info


def baseline(env: DescentEnv) -> BaselineController:
    return BaselineController.from_config(BaselineGains(), env.config)


def test_result_fields_and_immutability(env: DescentEnv) -> None:
    result = run_episode(env, baseline(env), 50000)
    assert [item.name for item in dataclasses.fields(result)] == [
        "episode_seed",
        "split",
        "outcome",
        "steps",
        "total_reward",
        "terminal_state",
        "touchdown_state",
        "control_effort",
        "soft_violation_steps",
    ]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.steps = 1  # type: ignore[misc]


def test_baseline_episode_lands(env: DescentEnv) -> None:
    result = run_episode(env, baseline(env), 50000)
    assert result.success
    assert result.outcome == "success"
    assert result.episode_seed == 50000
    assert result.split == "calm_nominal"
    assert result.steps > 0
    assert len(result.terminal_state) == 6
    assert result.touchdown_state is not None
    assert len(result.touchdown_state) == 6
    assert result.terminal_state[1] <= 0.0
    assert result.control_effort > 0.0
    assert result.soft_violation_steps == 0
    assert result.total_reward != 0.0


def test_same_seed_gives_identical_results(env: DescentEnv) -> None:
    first = run_episode(env, baseline(env), 50001)
    second = run_episode(env, baseline(env), 50001)
    assert first == second
    assert run_episode(env, baseline(env), 50002) != first


def test_episode_seed_and_split_reach_env_and_controller(env: DescentEnv) -> None:
    controller = Fixed()
    result = run_episode(env, controller, 123, split="id_test", max_steps=1)
    assert controller.seeds == [123]
    assert result.episode_seed == 123
    assert result.split == "id_test"
    assert env.scenario.episode_seed == 123
    assert env.scenario.split == "id_test"


def test_default_split_is_the_environment_split(env: DescentEnv) -> None:
    assert run_episode(env, Fixed(), 5, max_steps=1).split == "calm_nominal"


def test_controller_sees_the_reset_observation_first(env: DescentEnv) -> None:
    controller = Fixed()
    observation, _ = env.reset(options={"episode_seed": 9})
    run_episode(env, controller, 9, max_steps=1)
    np.testing.assert_array_equal(controller.observations[0], observation)


def test_hard_touchdown_outcome_and_terminal_state(env: DescentEnv) -> None:
    result = run_episode(env, Fixed([0.0, 0.0]), 50000)
    assert result.outcome == "hard_touchdown"
    assert not result.success
    assert result.touchdown_state is not None
    assert result.terminal_state[1] <= 0.0


def test_timeout_outcome_without_touchdown(env: DescentEnv) -> None:
    result = run_episode(
        env, Climber(BaselineGains(), VehicleParams(), ReferenceProfile(), 0.05, 0.8), 50000
    )
    assert result.outcome == "timeout"
    assert result.touchdown_state is None
    assert result.steps == round(env.config.timing.t_max / env.config.timing.dt)


def test_max_steps_stops_the_episode_early(env: DescentEnv) -> None:
    result = run_episode(env, Fixed(), 50000, max_steps=3)
    assert result.steps == 3
    assert result.outcome == "max_steps"
    assert not result.success


def test_max_steps_larger_than_the_episode_has_no_effect(env: DescentEnv) -> None:
    free = run_episode(env, baseline(env), 50000)
    capped = run_episode(env, baseline(env), 50000, max_steps=10_000)
    assert capped == free


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_max_steps_validation(env: DescentEnv, bad: object) -> None:
    with pytest.raises(ValueError, match="max_steps"):
        run_episode(env, Fixed(), 1, max_steps=bad)  # type: ignore[arg-type]


def test_seed_is_validated(env: DescentEnv) -> None:
    with pytest.raises(TypeError, match="seed"):
        run_episode(env, Fixed(), 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        run_episode(env, Fixed(), -1)


def test_control_effort_is_squared_distance_to_hover_times_dt(env: DescentEnv) -> None:
    action = np.array([0.8, -0.5])
    result = run_episode(env, Fixed(action), 50000, max_steps=10)
    expected = 10 * float(np.sum((action - HOVER) ** 2)) * env.config.timing.dt
    assert result.control_effort == pytest.approx(expected)


def test_hover_action_has_zero_effort(env: DescentEnv) -> None:
    assert run_episode(env, Fixed(HOVER), 50000, max_steps=20).control_effort == 0.0


def test_effort_uses_the_clipped_command(env: DescentEnv) -> None:
    clipped = run_episode(env, Fixed([1.0, 1.0]), 50000, max_steps=5)
    wild = run_episode(env, Fixed([5.0, 9.0]), 50000, max_steps=5)
    assert wild.control_effort == pytest.approx(clipped.control_effort)


def test_effort_uses_the_true_hover_throttle() -> None:
    heavy = make_env("train")
    result = run_episode(heavy, Fixed(HOVER), 3, max_steps=4)
    assert result.control_effort == pytest.approx(
        4 * (HOVER[0] - heavy.scenario.vehicle.hover_throttle) ** 2 * heavy.config.timing.dt
    )


def test_total_reward_is_the_sum_of_step_rewards(env: DescentEnv) -> None:
    result = run_episode(env, Fixed(), 50000, max_steps=6)
    env.reset(options={"episode_seed": 50000})
    total = sum(env.step(HOVER)[1] for _ in range(6))
    assert result.total_reward == pytest.approx(total)


def test_soft_violation_steps_count_tilted_steps(env: DescentEnv) -> None:
    result = run_episode(env, Fixed([0.5, 1.0]), 50000, max_steps=40)
    assert result.soft_violation_steps > 0
    assert result.soft_violation_steps < 40
    assert run_episode(env, Fixed(HOVER), 50000, max_steps=40).soft_violation_steps == 0


def test_run_episodes_preserves_seed_order(env: DescentEnv) -> None:
    results = run_episodes(env, baseline(env), [50003, 50001, 50002])
    assert [item.episode_seed for item in results] == [50003, 50001, 50002]
    assert all(isinstance(item, EpisodeResult) for item in results)
    assert results[1] == run_episode(env, baseline(env), 50001)


def test_run_episodes_passes_the_split_and_accepts_ranges(env: DescentEnv) -> None:
    results = run_episodes(env, baseline(env), range(100000, 100002), split="id_test")
    assert [item.split for item in results] == ["id_test", "id_test"]
    assert run_episodes(env, baseline(env), []) == []
