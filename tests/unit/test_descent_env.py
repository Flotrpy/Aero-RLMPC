from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env

from aero_rlmpc.atmosphere import AtmosphereParams, AtmosphereSampling, load_atmosphere_presets
from aero_rlmpc.dynamics import VehicleParams, simulate_step
from aero_rlmpc.envs import (
    DescentEnv,
    EnvConfig,
    LimitsConfig,
    Scenario,
    TimingConfig,
    default_config_dir,
    descent_env,
    make_env,
)

REPO = Path(__file__).resolve().parents[2]
PRESETS: dict[str, AtmosphereSampling] = load_atmosphere_presets(
    REPO / "configs" / "env" / "atmosphere.yaml"
)[1]
HOVER = np.array([0.5, 0.0])
INFO_KEYS = {
    "state",
    "time",
    "episode_seed",
    "split",
    "outcome",
    "soft_constraint_violation",
    "touchdown_state",
    "terminal_state",
    "action_applied",
}
HIGH_HOVER = {"initial_state": [0.0, 1000.0, 0.0, 0.0, 0.0, 0.0]}


def make(config: EnvConfig | None = None, split: str = "train", **kwargs: Any) -> DescentEnv:
    return DescentEnv(config, split, atmosphere_sampling=PRESETS, **kwargs)


def rollout(env: DescentEnv, options: dict[str, Any], actions: np.ndarray) -> np.ndarray:
    observations = [env.reset(options=options)[0]]
    for action in actions:
        observations.append(env.step(action)[0])
    return np.array(observations)


@pytest.mark.filterwarnings(
    r"ignore:.*Box observation space (minimum|maximum) value is.*:UserWarning"
)
def test_gymnasium_env_checker_passes() -> None:
    check_env(make(), skip_render_check=True)


def test_spaces_and_metadata() -> None:
    env = make()
    assert isinstance(env.action_space, spaces.Box)
    assert env.action_space.shape == (2,)
    assert env.action_space.dtype == np.float64
    assert env.action_space.low.tolist() == [0.0, -1.0]
    assert env.action_space.high.tolist() == [1.0, 1.0]
    assert isinstance(env.observation_space, spaces.Box)
    assert env.observation_space.shape == (7,)
    assert env.observation_space.dtype == np.float64
    assert np.all(np.isneginf(env.observation_space.low))
    assert np.all(np.isposinf(env.observation_space.high))
    assert env.metadata == {"render_modes": []}


def test_reset_returns_finite_observation_and_full_info() -> None:
    env = make()
    observation, info = env.reset(seed=0)
    assert observation.shape == (7,)
    assert observation.dtype == np.float64
    assert np.all(np.isfinite(observation))
    assert observation in env.observation_space
    assert set(info) == INFO_KEYS
    assert info["outcome"] is None
    assert info["action_applied"] is None
    assert info["touchdown_state"] is None
    assert info["terminal_state"] is None
    assert info["time"] == 0.0
    assert info["split"] == "train"
    assert info["soft_constraint_violation"] is False
    assert np.array_equal(info["state"], env.state)


def test_properties_before_reset_raise() -> None:
    env = make()
    with pytest.raises(RuntimeError, match="state"):
        env.state  # noqa: B018
    with pytest.raises(RuntimeError, match="scenario"):
        env.scenario  # noqa: B018
    assert env.time == 0.0
    assert env.config == EnvConfig()


def test_properties_after_reset() -> None:
    env = make()
    env.reset(options={"episode_seed": 12})
    assert isinstance(env.scenario, Scenario)
    assert env.scenario.episode_seed == 12
    assert np.array_equal(env.state, env.scenario.initial_state_array)
    state = env.state
    state[:] = 99.0
    assert not np.array_equal(env.state, state)


def test_step_before_reset_raises() -> None:
    with pytest.raises(RuntimeError, match="reset"):
        make().step(HOVER)


def test_initial_state_is_inside_box_and_noise_is_small() -> None:
    env = make()
    box = env.config.initial_state
    for seed in range(40):
        observation, _ = env.reset(options={"episode_seed": seed})
        assert np.all(env.state >= box.low)
        assert np.all(env.state <= box.high)
        assert np.max(np.abs(observation[:6] - env.state)) < 0.08
        assert observation[6] == 1.0


def test_same_episode_seed_gives_identical_trajectory_across_instances() -> None:
    actions = np.random.default_rng(0).uniform([0.3, -0.2], [0.7, 0.2], size=(40, 2))
    first = rollout(make(), {"episode_seed": 99}, actions)
    second = rollout(make(), {"episode_seed": 99}, actions)
    third_env = make()
    third_env.reset(options={"episode_seed": 5})
    third = rollout(third_env, {"episode_seed": 99}, actions)
    assert np.array_equal(first, second)
    assert np.array_equal(first, third)
    assert not np.array_equal(first, rollout(make(), {"episode_seed": 100}, actions))


def test_reset_seed_reproduces_episode_and_advances_without_seed() -> None:
    env = make()
    first, first_info = env.reset(seed=7)
    second, second_info = env.reset(seed=7)
    assert np.array_equal(first, second)
    assert first_info["episode_seed"] == second_info["episode_seed"]
    assert 0 <= first_info["episode_seed"] < 2**63
    third, third_info = env.reset()
    assert third_info["episode_seed"] != first_info["episode_seed"]
    assert not np.array_equal(first, third)
    other, other_info = make().reset(seed=8)
    assert other_info["episode_seed"] != first_info["episode_seed"]
    again, again_info = make().reset(seed=7)
    assert np.array_equal(first, again)
    assert again_info["episode_seed"] == first_info["episode_seed"]
    assert not np.array_equal(first, other)


def test_explicit_episode_seed_overrides_generator_seed() -> None:
    env = make()
    _, info = env.reset(seed=3, options={"episode_seed": 41})
    assert info["episode_seed"] == 41


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"episode_seed": -1}, ValueError),
        ({"episode_seed": 2**63}, ValueError),
        ({"episode_seed": 1.5}, TypeError),
        ({"episode_seed": "1"}, TypeError),
        ({"split": "bogus"}, ValueError),
        ({"unknown": 1}, ValueError),
        ({"initial_state": [0.0, 1.0]}, ValueError),
        ({"initial_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, ValueError),
        ({"initial_state": [0.0, float("nan"), 0.0, 0.0, 0.0, 0.0]}, ValueError),
    ],
)
def test_invalid_reset_options_raise(options: dict[str, Any], error: type[Exception]) -> None:
    with pytest.raises(error):
        make().reset(options=options)


def test_split_option_overrides_environment_split() -> None:
    env = make(split="train")
    _, info = env.reset(options={"episode_seed": 4, "split": "calm_nominal"})
    assert info["split"] == "calm_nominal"
    assert env.scenario.atmosphere == AtmosphereParams()
    _, info = env.reset(options={"episode_seed": 4})
    assert info["split"] == "train"
    assert env.scenario.atmosphere != AtmosphereParams()


def test_initial_state_option_overrides_only_the_initial_state() -> None:
    plain = make()
    plain.reset(options={"episode_seed": 6})
    env = make()
    observation, _ = env.reset(options={"episode_seed": 6, **HIGH_HOVER})
    assert env.state.tolist() == HIGH_HOVER["initial_state"]
    assert env.scenario.atmosphere == plain.scenario.atmosphere
    assert abs(observation[1] - 1000.0) < 0.2


def test_time_to_go_component_counts_down_to_zero() -> None:
    config = EnvConfig(timing=TimingConfig(dt=0.05, substeps=1, t_max=0.5))
    env = make(config)
    observation, _ = env.reset(options={"episode_seed": 1, **HIGH_HOVER})
    assert observation[6] == 1.0
    values = [observation[6]]
    for _ in range(10):
        observation, *_ = env.step(HOVER)
        values.append(observation[6])
    assert values == pytest.approx([1.0 - 0.1 * k for k in range(11)], abs=1e-9)
    assert values[-1] >= 0.0
    assert all(0.0 <= value <= 1.0 for value in values)


def test_action_is_clipped_and_reported() -> None:
    env = make()
    env.reset(options={"episode_seed": 2, **HIGH_HOVER})
    _, _, _, _, info = env.step(np.array([3.0, -7.0]))
    assert info["action_applied"].tolist() == [1.0, -1.0]
    _, _, _, _, info = env.step(np.array([-2.0, 4.0]))
    assert info["action_applied"].tolist() == [0.0, 1.0]
    _, _, _, _, info = env.step(np.array([0.3, 0.2]))
    assert info["action_applied"].tolist() == [0.3, 0.2]
    info["action_applied"][0] = 5.0
    assert env.step(np.array([0.3, 0.2]))[4]["action_applied"][0] == 0.3


def test_clipped_action_drives_the_plant() -> None:
    env = make()
    env.reset(options={"episode_seed": 2, **HIGH_HOVER})
    start, scenario = env.state, env.scenario
    env.step(np.array([5.0, 0.0]))
    timing = env.config.timing
    expected = simulate_step(
        start,
        [1.0, 0.0],
        scenario.vehicle,
        scenario.atmosphere,
        timing.dt,
        timing.substeps,
    )
    assert np.array_equal(env.state, expected)
    assert env.time == pytest.approx(timing.dt)


@pytest.mark.parametrize(
    "action", [[0.5], [0.5, 0.0, 0.0], [[0.5, 0.0]], [float("nan"), 0.0], [0.5, float("inf")]]
)
def test_invalid_action_raises(action: list[Any]) -> None:
    env = make()
    env.reset(seed=0)
    with pytest.raises(ValueError, match="action"):
        env.step(action)


def test_step_returns_five_tuple_with_full_info() -> None:
    env = make()
    env.reset(options={"episode_seed": 3})
    observation, reward, terminated, truncated, info = env.step(HOVER)
    assert observation.shape == (7,)
    assert isinstance(reward, float)
    assert (terminated, truncated) == (False, False)
    assert set(info) == INFO_KEYS
    assert info["time"] == pytest.approx(0.05)
    assert info["terminal_state"] is None
    assert info["outcome"] is None
    assert info["episode_seed"] == 3


def test_timeout_truncates_at_t_max_and_blocks_further_steps() -> None:
    config = EnvConfig(timing=TimingConfig(dt=0.05, substeps=2, t_max=0.2))
    env = make(config)
    env.reset(options={"episode_seed": 1, **HIGH_HOVER})
    flags = [env.step(HOVER)[2:4] for _ in range(3)]
    assert flags == [(False, False)] * 3
    _, _, terminated, truncated, info = env.step(HOVER)
    assert (terminated, truncated) == (False, True)
    assert info["outcome"] == "timeout"
    assert np.array_equal(info["terminal_state"], env.state)
    assert info["time"] == pytest.approx(0.2)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(HOVER)
    env.reset(options={"episode_seed": 1, **HIGH_HOVER})
    assert env.step(HOVER)[3] is False


def test_default_horizon_is_four_hundred_steps() -> None:
    env = make()
    env.reset(options={"episode_seed": 1, **HIGH_HOVER})
    steps = 0
    truncated = False
    while not truncated:
        _, _, _, truncated, _ = env.step(HOVER)
        steps += 1
    assert steps == 400


def test_soft_constraint_flag_tracks_tilt_limit() -> None:
    env = make()
    tilted = {"initial_state": [0.0, 1000.0, 0.0, 0.0, 0.6, 0.0]}
    _, info = env.reset(options={"episode_seed": 1, **tilted})
    assert info["soft_constraint_violation"] is True
    upright = {"initial_state": [0.0, 1000.0, 0.0, 0.0, 0.4, 0.0]}
    _, info = env.reset(options={"episode_seed": 1, **upright})
    assert info["soft_constraint_violation"] is False


def test_wind_factory_hook_receives_scenario_and_streams() -> None:
    seen: list[tuple[Scenario, set[str]]] = []

    def factory(scenario: Scenario, rngs: Any) -> Any:
        seen.append((scenario, set(rngs)))
        return lambda z: (0.2, 0.0)

    windy = make(wind_factory=factory)
    calm = make()
    options = {"episode_seed": 8, **HIGH_HOVER}
    windy.reset(options=options)
    calm.reset(options=options)
    assert seen[0][0] == windy.scenario
    assert {"turbulence", "gusts", "sensor_noise"} <= seen[0][1]
    windy.step(HOVER)
    calm.step(HOVER)
    assert windy.state[3] != calm.state[3] or windy.state[2] != calm.state[2]


def test_wind_factory_may_return_no_wind() -> None:
    env = make(wind_factory=lambda scenario, rngs: None)
    plain = make()
    options = {"episode_seed": 8, **HIGH_HOVER}
    env.reset(options=options)
    plain.reset(options=options)
    env.step(HOVER)
    plain.step(HOVER)
    assert np.array_equal(env.state, plain.state)


def test_vehicle_sampler_hook_changes_true_vehicle() -> None:
    def sampler(rng: np.random.Generator, nominal: VehicleParams) -> VehicleParams:
        return dataclasses.replace(nominal, mass=nominal.mass * (1.0 + rng.uniform(-0.2, 0.2)))

    env = make(vehicle_sampler=sampler)
    env.reset(options={"episode_seed": 5})
    assert env.scenario.vehicle != VehicleParams()
    other = make(vehicle_sampler=sampler)
    other.reset(options={"episode_seed": 5})
    assert other.scenario.vehicle == env.scenario.vehicle


def test_custom_vehicle_is_used() -> None:
    vehicle = VehicleParams(max_thrust=3.0)
    env = make(vehicle=vehicle)
    env.reset(seed=0)
    assert env.scenario.vehicle == vehicle


def test_constructor_validation() -> None:
    with pytest.raises(TypeError, match="EnvConfig"):
        make(config={})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown split"):
        make(split="bogus")
    partial = {name: value for name, value in PRESETS.items() if name != "nominal"}
    with pytest.raises(ValueError, match="nominal"):
        DescentEnv(split="calm_nominal", atmosphere_sampling=partial)


def test_default_config_is_used_when_none_given() -> None:
    assert DescentEnv(atmosphere_sampling=PRESETS).config == EnvConfig()


def test_from_files_and_make_env_use_repository_configs() -> None:
    root = REPO / "configs" / "env"
    from_files = DescentEnv.from_files(
        root / "default.yaml", root / "atmosphere.yaml", "validation", root / "vehicle.yaml"
    )
    made = make_env("validation")
    assert from_files.config == made.config == EnvConfig()
    assert from_files.reset(options={"episode_seed": 3})[1]["split"] == "validation"
    assert np.array_equal(
        from_files.reset(options={"episode_seed": 3})[0],
        made.reset(options={"episode_seed": 3})[0],
    )
    without_vehicle = DescentEnv.from_files(root / "default.yaml", root / "atmosphere.yaml")
    without_vehicle.reset(seed=0)
    assert without_vehicle.scenario.vehicle == VehicleParams()


def test_make_env_accepts_config_dir_and_hooks(tmp_path: Path) -> None:
    root = tmp_path / "configs"
    (root / "env").mkdir(parents=True)
    for name in ("default", "atmosphere", "vehicle"):
        source = REPO / "configs" / "env" / f"{name}.yaml"
        (root / "env" / f"{name}.yaml").write_text(source.read_text(encoding="utf-8"))
    env = make_env("id_test", config_dir=root, wind_factory=lambda scenario, rngs: None)
    _, info = env.reset(seed=1)
    assert info["split"] == "id_test"


def test_default_config_dir_points_at_repository_configs() -> None:
    assert default_config_dir() == REPO / "configs"


def test_default_config_dir_missing_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(descent_env, "__file__", str(tmp_path / "pkg" / "envs" / "descent_env.py"))
    with pytest.raises(FileNotFoundError, match="config"):
        default_config_dir()


def test_limits_config_is_respected_by_soft_constraint_flag() -> None:
    config = EnvConfig(limits=LimitsConfig(soft_tilt=0.2))
    env = make(config)
    _, info = env.reset(options={"episode_seed": 1, "initial_state": [0, 1000, 0, 0, 0.25, 0]})
    assert info["soft_constraint_violation"] is True
