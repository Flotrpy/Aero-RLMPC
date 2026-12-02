from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env
from hypothesis import given, settings
from hypothesis import strategies as st

from aero_rlmpc.atmosphere import AtmosphereParams, AtmosphereSampling, load_atmosphere_presets
from aero_rlmpc.dynamics import VehicleParams, simulate_step
from aero_rlmpc.envs import (
    ENV_ID,
    ActuatorConfig,
    DescentEnv,
    EnvConfig,
    LimitsConfig,
    Scenario,
    TimingConfig,
    default_config_dir,
    descent_env,
    make_env,
    register_envs,
)
from aero_rlmpc.envs.descent_env import touchdown_state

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
    "wind",
    "wind_level",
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


def lagged(tau: float) -> EnvConfig:
    return EnvConfig(actuator=ActuatorConfig(lag_time_constant=tau))


def test_actuator_lag_is_off_by_default_and_applies_commands_unchanged() -> None:
    assert not EnvConfig().actuator.enabled
    plain, explicit = make(), make(lagged(0.0))
    actions = np.random.default_rng(3).uniform([-0.5, -1.5], [1.5, 1.5], size=(30, 2))
    first = rollout(plain, {"episode_seed": 4, **HIGH_HOVER}, actions)
    second = rollout(explicit, {"episode_seed": 4, **HIGH_HOVER}, actions)
    assert np.array_equal(first, second)
    explicit.reset(options={"episode_seed": 4, **HIGH_HOVER})
    _, _, _, _, info = explicit.step(np.array([0.9, -0.4]))
    assert info["action_applied"].tolist() == [0.9, -0.4]


def test_vanishing_lag_time_constant_reproduces_the_unlagged_plant() -> None:
    actions = np.random.default_rng(5).uniform([0.0, -1.0], [1.0, 1.0], size=(20, 2))
    plain = rollout(make(), {"episode_seed": 6, **HIGH_HOVER}, actions)
    nearly = rollout(make(lagged(1e-9)), {"episode_seed": 6, **HIGH_HOVER}, actions)
    assert np.array_equal(plain, nearly)


def test_step_response_matches_first_order_lag() -> None:
    tau, dt = 0.4, 0.05
    env = make(lagged(tau))
    env.reset(options={"episode_seed": 2, **HIGH_HOVER})
    hover = env.scenario.vehicle.hover_throttle
    command = np.array([1.0, 1.0])
    for k in range(1, 25):
        info = env.step(command)[4]
        fraction = 1.0 - np.exp(-k * dt / tau)
        assert info["action_applied"][0] == pytest.approx(hover + (1.0 - hover) * fraction)
        assert info["action_applied"][1] == pytest.approx(fraction)


def test_lag_follows_recursion_for_changing_commands() -> None:
    tau, dt = 0.3, 0.05
    gain = 1.0 - np.exp(-dt / tau)
    env = make(lagged(tau))
    env.reset(options={"episode_seed": 2, **HIGH_HOVER})
    applied = np.array([env.scenario.vehicle.hover_throttle, 0.0])
    for command in np.random.default_rng(1).uniform([-0.5, -1.5], [1.5, 1.5], size=(40, 2)):
        info = env.step(command)[4]
        applied = applied + gain * (np.clip(command, [0.0, -1.0], [1.0, 1.0]) - applied)
        assert info["action_applied"] == pytest.approx(applied, abs=1e-12)


def test_lagged_action_drives_the_plant_and_info_is_a_copy() -> None:
    env = make(lagged(0.5))
    env.reset(options={"episode_seed": 2, **HIGH_HOVER})
    start, scenario = env.state, env.scenario
    info = env.step(np.array([1.0, 0.0]))[4]
    timing = env.config.timing
    expected = simulate_step(
        start,
        info["action_applied"],
        scenario.vehicle,
        scenario.atmosphere,
        timing.dt,
        timing.substeps,
    )
    assert np.array_equal(env.state, expected)
    assert info["action_applied"][0] < 1.0
    info["action_applied"][:] = 5.0
    assert env.step(np.array([1.0, 0.0]))[4]["action_applied"][0] < 1.0


def test_reset_reinitializes_the_lag_state_to_hover() -> None:
    env = make(lagged(0.5), vehicle=VehicleParams(max_thrust=4.0))
    env.reset(options={"episode_seed": 2, **HIGH_HOVER})
    for _ in range(10):
        env.step(np.array([1.0, 1.0]))
    env.reset(options={"episode_seed": 2, **HIGH_HOVER})
    info = env.step(np.array([1.0, 1.0]))[4]
    gain = 1.0 - np.exp(-0.05 / 0.5)
    assert info["action_applied"] == pytest.approx([0.25 + 0.75 * gain, gain])


def test_invalid_action_leaves_the_lag_state_untouched() -> None:
    env = make(lagged(0.5))
    env.reset(options={"episode_seed": 2, **HIGH_HOVER})
    with pytest.raises(ValueError, match="action"):
        env.step([float("nan"), 0.0])
    reference = make(lagged(0.5))
    reference.reset(options={"episode_seed": 2, **HIGH_HOVER})
    first = env.step(np.array([1.0, 1.0]))[4]["action_applied"]
    assert np.array_equal(first, reference.step(np.array([1.0, 1.0]))[4]["action_applied"])


def test_reward_effort_term_uses_the_commanded_action() -> None:
    env = make(lagged(0.5))
    env.reset(options=state_option(x=0.4, z=1.5, vx=0.1, vz=-0.2, theta=0.3))
    command = np.array([0.8, 0.3])
    reward = env.step(command)[1]
    assert reward == pytest.approx(expected_shaping(env, command), rel=1e-12)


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
    for name in ("default", "atmosphere", "vehicle", "vehicle_randomization"):
        source = REPO / "configs" / "env" / f"{name}.yaml"
        (root / "env" / f"{name}.yaml").write_text(
            source.read_text(encoding="utf-8"), encoding="utf-8"
        )
    env = make_env("id_test", config_dir=root, wind_factory=lambda scenario, rngs: None)
    _, info = env.reset(seed=1)
    assert info["split"] == "id_test"
    assert info["wind_level"] is None
    assert info["wind"].tolist() == [0.0, 0.0]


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


def state_option(
    x: float = 0.0,
    z: float = 1000.0,
    vx: float = 0.0,
    vz: float = 0.0,
    theta: float = 0.0,
    omega: float = 0.0,
) -> dict[str, Any]:
    return {"episode_seed": 1, "initial_state": [x, z, vx, vz, theta, omega]}


def run_until_done(
    env: DescentEnv, action: np.ndarray, limit: int = 400
) -> tuple[bool, bool, dict[str, Any]]:
    for _ in range(limit):
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return terminated, truncated, info
    raise AssertionError("episode did not end")


def test_soft_landing_succeeds_and_terminates() -> None:
    env = make()
    env.reset(options=state_option(z=0.002, vz=-0.05))
    _, _, terminated, truncated, info = env.step(HOVER)
    assert (terminated, truncated) == (True, False)
    assert info["outcome"] == "success"
    touchdown = info["touchdown_state"]
    assert touchdown[1] == pytest.approx(0.0, abs=1e-12)
    assert abs(touchdown[0]) <= 0.05
    assert np.array_equal(info["terminal_state"], env.state)
    assert env.state[1] < 0.0


def test_free_fall_is_a_hard_touchdown() -> None:
    env = make()
    env.reset(options=state_option(z=1.0, vz=-0.5))
    terminated, truncated, info = run_until_done(env, np.zeros(2))
    assert (terminated, truncated) == (True, False)
    assert info["outcome"] == "hard_touchdown"
    assert np.linalg.norm(info["touchdown_state"][2:4]) > 0.1
    assert info["touchdown_state"][1] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"x": 0.2}, id="pad-miss"),
        pytest.param({"x": -0.2}, id="pad-miss-negative"),
        pytest.param({"vz": -0.5}, id="speed"),
        pytest.param({"vx": 0.3, "vz": -0.05}, id="lateral-speed"),
        pytest.param({"theta": 0.3}, id="tilt"),
        pytest.param({"theta": -0.3}, id="tilt-negative"),
        pytest.param({"omega": 0.6}, id="rate"),
    ],
)
def test_each_touchdown_criterion_can_fail_alone(fields: dict[str, float]) -> None:
    env = make()
    base = {"z": 0.002, "vz": -0.05}
    env.reset(options=state_option(**{**base, **fields}))
    _, _, terminated, _, info = env.step(HOVER)
    assert terminated is True
    assert info["outcome"] == "hard_touchdown"


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"x": 0.04}, id="pad-edge"),
        pytest.param({"vz": -0.08}, id="speed-near-limit"),
        pytest.param({"theta": 0.14}, id="tilt-near-limit"),
        pytest.param({"omega": 0.25}, id="rate-near-limit"),
    ],
)
def test_touchdown_criteria_accept_values_inside_thresholds(fields: dict[str, float]) -> None:
    env = make()
    env.reset(options=state_option(**{"z": 0.002, "vz": -0.05, **fields}))
    assert env.step(HOVER)[4]["outcome"] == "success"


def test_tilt_limit_failure() -> None:
    env = make()
    env.reset(options=state_option(theta=0.7))
    terminated, truncated, info = run_until_done(env, np.array([0.5, 1.0]))
    assert (terminated, truncated) == (True, False)
    assert info["outcome"] == "tilt_limit"
    assert abs(env.state[4]) > 0.8
    assert info["touchdown_state"] is None
    assert np.array_equal(info["terminal_state"], env.state)


def test_out_of_bounds_failure() -> None:
    env = make()
    env.reset(options=state_option(x=2.4, vx=1.0, theta=0.1))
    terminated, truncated, info = run_until_done(env, HOVER)
    assert (terminated, truncated) == (True, False)
    assert info["outcome"] == "out_of_bounds"
    assert abs(env.state[0]) > 2.5
    assert info["touchdown_state"] is None


def test_out_of_bounds_on_the_negative_side() -> None:
    env = make()
    env.reset(options=state_option(x=-2.4, vx=-1.0))
    assert run_until_done(env, HOVER)[2]["outcome"] == "out_of_bounds"


def test_ground_contact_takes_priority_over_tilt_and_bounds() -> None:
    env = make()
    env.reset(options=state_option(x=3.0, z=0.002, vz=-0.05, theta=0.7))
    assert env.step(HOVER)[4]["outcome"] == "hard_touchdown"


def test_tilt_is_checked_before_bounds() -> None:
    env = make()
    env.reset(options=state_option(x=3.0, theta=0.9))
    assert env.step(HOVER)[4]["outcome"] == "tilt_limit"


def test_step_after_termination_raises_until_reset() -> None:
    env = make()
    env.reset(options=state_option(z=0.002, vz=-0.05))
    env.step(HOVER)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(HOVER)
    env.reset(options=state_option())
    assert env.step(HOVER)[2] is False


def test_outcome_is_none_and_no_terminal_state_while_running() -> None:
    env = make()
    env.reset(options=state_option())
    for _ in range(5):
        _, _, terminated, truncated, info = env.step(HOVER)
        assert (terminated, truncated) == (False, False)
        assert info["outcome"] is None
        assert info["touchdown_state"] is None
        assert info["terminal_state"] is None


def test_touchdown_state_helper_interpolates_linearly() -> None:
    previous = np.array([0.0, 0.2, 0.1, -0.5, 0.0, 0.0])
    current = np.array([0.3, -0.1, 0.4, -0.2, 0.3, 0.6])
    touchdown = touchdown_state(previous, current)
    alpha = 2.0 / 3.0
    assert touchdown[1] == pytest.approx(0.0, abs=1e-15)
    assert touchdown == pytest.approx(previous + alpha * (current - previous))
    assert touchdown[0] == pytest.approx(0.2)
    assert touchdown[3] == pytest.approx(-0.3)


def test_touchdown_state_fraction_is_clipped() -> None:
    previous = np.array([1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
    current = np.array([2.0, -0.1, 0.0, -1.0, 0.0, 0.0])
    assert np.array_equal(touchdown_state(previous, current), previous)
    below = np.array([1.0, -0.1, 0.0, -1.0, 0.0, 0.0])
    deeper = np.array([2.0, -0.2, 0.0, -1.0, 0.0, 0.0])
    assert np.array_equal(touchdown_state(below, deeper), below)
    exact = np.array([2.0, 0.0, 0.0, -1.0, 0.0, 0.0])
    start = np.array([1.0, 0.1, 0.0, -1.0, 0.0, 0.0])
    assert np.array_equal(touchdown_state(start, exact), exact)


def test_env_reports_interpolated_touchdown_state() -> None:
    env = make()
    env.reset(options=state_option(x=0.01, z=0.01, vx=0.1, vz=-0.4))
    previous = env.state
    _, _, terminated, _, info = env.step(HOVER)
    current = env.state
    assert terminated is True
    alpha = previous[1] / (previous[1] - current[1])
    assert 0.0 < alpha < 1.0
    assert info["touchdown_state"] == pytest.approx(previous + alpha * (current - previous))
    assert info["touchdown_state"][1] == pytest.approx(0.0, abs=1e-12)
    assert previous[0] < info["touchdown_state"][0] < current[0]


def test_success_is_judged_on_interpolated_not_final_state() -> None:
    env = make()
    env.reset(options=state_option(x=0.0, z=0.005, vx=0.0, vz=-0.3))
    previous = env.state
    info = env.step(np.array([1.0, 0.0]))[4]
    assert env.state[1] < previous[1]
    assert info["outcome"] == "hard_touchdown"
    soft = make()
    soft.reset(options=state_option(z=0.0005, vz=-0.09))
    assert soft.step(HOVER)[4]["outcome"] == "success"


@settings(max_examples=30, deadline=None)
@given(
    st.integers(0, 2**32),
    st.lists(st.tuples(st.floats(-3.0, 3.0), st.floats(-3.0, 3.0)), min_size=1, max_size=120),
)
def test_random_actions_never_break_the_environment(
    seed: int, actions: list[tuple[float, float]]
) -> None:
    env = make()
    observation, _ = env.reset(options={"episode_seed": seed})
    assert np.all(np.isfinite(observation))
    last_time = 0.0
    for action in actions:
        observation, reward, terminated, truncated, info = env.step(np.array(action))
        assert np.all(np.isfinite(observation))
        assert np.isfinite(reward)
        assert env.action_space.contains(info["action_applied"])
        assert info["time"] > last_time
        last_time = info["time"]
        assert not (terminated and truncated)
        assert (info["outcome"] is not None) == (terminated or truncated)
        assert (info["terminal_state"] is not None) == (terminated or truncated)
        if info["outcome"] in ("success", "hard_touchdown"):
            assert info["touchdown_state"][1] == pytest.approx(0.0, abs=1e-9)
        else:
            assert info["touchdown_state"] is None
        if terminated or truncated:
            break


def one_step_reward(
    config: EnvConfig, options: dict[str, Any], action: np.ndarray = HOVER, **kwargs: Any
) -> tuple[float, dict[str, Any]]:
    env = make(config, **kwargs)
    env.reset(options=options)
    _, reward, _, _, info = env.step(action)
    return reward, info


def with_reward(**changes: float) -> EnvConfig:
    return EnvConfig(reward=dataclasses.replace(EnvConfig().reward, **changes))


def expected_shaping(env: DescentEnv, applied: np.ndarray) -> float:
    state, reward = env.state, env.config.reward
    v_ref = -max(0.05, 0.3 * max(state[1], 0.0))
    hover = env.scenario.vehicle.hover_throttle
    cost = (
        reward.w_x * abs(state[0])
        + reward.w_v * np.hypot(state[2], state[3] - v_ref)
        + reward.w_theta * abs(state[4])
        + reward.w_u * ((applied[0] - hover) ** 2 + applied[1] ** 2)
        + reward.w_c * (abs(state[4]) > 0.5)
    )
    return float(-0.05 * cost)


def test_running_step_reward_matches_shaping_formula() -> None:
    env = make()
    env.reset(options=state_option(x=0.4, z=1.5, vx=0.1, vz=-0.2, theta=0.3))
    action = np.array([0.8, 0.3])
    _, reward, terminated, truncated, _ = env.step(action)
    assert (terminated, truncated) == (False, False)
    assert reward == pytest.approx(expected_shaping(env, action), rel=1e-12)
    assert reward < 0.0


def test_hover_on_the_reference_profile_has_near_zero_shaping() -> None:
    env = make()
    env.reset(options=state_option(x=0.0, z=1.0, vz=-0.3))
    _, reward, terminated, _, _ = env.step(HOVER)
    assert terminated is False
    assert abs(reward) < 1e-3
    assert reward == pytest.approx(expected_shaping(env, HOVER), rel=1e-12)


def test_shaping_is_scaled_by_dt_so_totals_do_not_depend_on_it() -> None:
    totals = []
    for dt in (0.05, 0.025):
        config = EnvConfig(timing=TimingConfig(dt=dt, substeps=4, t_max=1.0))
        env = make(config)
        env.reset(options=state_option(x=0.5))
        total, done = 0.0, False
        while not done:
            _, reward, terminated, truncated, _ = env.step(HOVER)
            total += reward
            done = terminated or truncated
        totals.append(total)
    assert totals[0] == pytest.approx(totals[1], rel=1e-9)
    assert totals[0] == pytest.approx(-(0.5 + 300.0) - 10.0, rel=1e-6)


def test_soft_constraint_penalty_applies_only_above_tilt_limit() -> None:
    above = state_option(theta=0.55)
    below = state_option(theta=0.45)
    for options, violated in ((above, 1.0), (below, 0.0)):
        penalised, info = one_step_reward(with_reward(w_c=3.0), options)
        free, _ = one_step_reward(with_reward(w_c=0.0), options)
        assert info["soft_constraint_violation"] is bool(violated)
        assert penalised - free == pytest.approx(-3.0 * 0.05 * violated, abs=1e-12)


def test_control_effort_is_measured_from_the_vehicle_hover_throttle() -> None:
    env = make(with_reward(w_u=5.0), vehicle=VehicleParams(max_thrust=3.0))
    for action in (np.array([1 / 3, 0.0]), HOVER, np.array([0.9, -0.4])):
        env.reset(options=state_option(x=0.3, z=500.0))
        _, reward, *_ = env.step(action)
        assert reward == pytest.approx(expected_shaping(env, action), rel=1e-12)


def test_success_bonus_is_added_on_soft_landing() -> None:
    options = state_option(z=0.002, vz=-0.05)
    base, info = one_step_reward(with_reward(success_bonus=0.0), options)
    bonus, _ = one_step_reward(with_reward(success_bonus=10.0), options)
    assert info["outcome"] == "success"
    assert bonus - base == pytest.approx(10.0)
    penalty, _ = one_step_reward(with_reward(failure_penalty=99.0), options)
    assert penalty == pytest.approx(bonus)


@pytest.mark.parametrize(
    ("fields", "outcome"),
    [
        pytest.param({"z": 0.002, "vz": -0.5}, "hard_touchdown", id="hard-touchdown"),
        pytest.param({"theta": 0.9}, "tilt_limit", id="tilt-limit"),
        pytest.param({"x": 2.6}, "out_of_bounds", id="out-of-bounds"),
    ],
)
def test_failure_penalty_is_subtracted_on_failure(fields: dict[str, float], outcome: str) -> None:
    options = state_option(**fields)
    base, info = one_step_reward(with_reward(failure_penalty=0.0), options)
    penalised, _ = one_step_reward(with_reward(failure_penalty=10.0), options)
    bonus, _ = one_step_reward(with_reward(success_bonus=77.0, failure_penalty=0.0), options)
    assert info["outcome"] == outcome
    assert penalised - base == pytest.approx(-10.0)
    assert bonus == pytest.approx(base)


def test_timeout_counts_as_failure_for_reward() -> None:
    config = EnvConfig(timing=TimingConfig(dt=0.05, substeps=1, t_max=0.05))
    penalised, info = one_step_reward(config, state_option())
    assert info["outcome"] == "timeout"
    zero = EnvConfig(
        timing=config.timing, reward=dataclasses.replace(config.reward, failure_penalty=0.0)
    )
    assert one_step_reward(zero, state_option())[0] - penalised == pytest.approx(10.0)


def test_touchdown_quality_term_scores_miss_distance_and_speed() -> None:
    options = state_option(x=0.02, z=0.002, vx=0.0, vz=-0.05)
    with_term, info = one_step_reward(with_reward(touchdown_weight=2.0), options)
    without, _ = one_step_reward(with_reward(touchdown_weight=0.0), options)
    touchdown = info["touchdown_state"]
    expected = (abs(touchdown[0]) / 0.05 + np.hypot(touchdown[2], touchdown[3]) / 0.1) / 2.0
    assert with_term - without == pytest.approx(-2.0 * expected)
    assert expected > 0.0


def test_touchdown_quality_term_is_capped() -> None:
    options = state_option(x=1.0, z=0.002, vx=0.0, vz=-5.0)
    with_term, _ = one_step_reward(with_reward(touchdown_weight=1.0), options)
    without, _ = one_step_reward(with_reward(touchdown_weight=0.0), options)
    assert with_term - without == pytest.approx(-10.0)


def test_better_touchdowns_score_higher() -> None:
    gentle, _ = one_step_reward(EnvConfig(), state_option(z=0.002, vz=-0.05))
    hard, _ = one_step_reward(EnvConfig(), state_option(z=0.002, vz=-0.6))
    assert gentle > hard


def test_no_touchdown_term_without_ground_contact() -> None:
    options = state_option(theta=0.9)
    with_term, _ = one_step_reward(with_reward(touchdown_weight=5.0), options)
    without, _ = one_step_reward(with_reward(touchdown_weight=0.0), options)
    assert with_term == without


def test_environment_is_registered_with_gymnasium() -> None:
    assert ENV_ID == "AeroRLMPC/Descent-v0"
    assert ENV_ID in gym.registry
    assert gym.registry[ENV_ID].entry_point == "aero_rlmpc.envs.descent_env:make_env"


def test_register_envs_is_idempotent() -> None:
    before = gym.registry[ENV_ID]
    register_envs()
    register_envs()
    assert gym.registry[ENV_ID] is before


def test_gymnasium_make_builds_a_working_environment() -> None:
    env = gym.make(ENV_ID)
    observation, info = env.reset(seed=0)
    assert observation.shape == (7,)
    assert np.all(np.isfinite(observation))
    assert info["split"] == "train"
    assert isinstance(env.unwrapped, DescentEnv)
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert observation.shape == (7,)
    assert np.isfinite(reward)
    assert (terminated, truncated) == (False, False)
    env.close()


def test_gymnasium_make_forwards_split() -> None:
    env = gym.make(ENV_ID, split="calm_nominal")
    _, info = env.reset(seed=0)
    assert info["split"] == "calm_nominal"
    assert env.unwrapped.scenario.atmosphere == AtmosphereParams()


def test_gymnasium_make_runs_a_full_episode() -> None:
    env = gym.make(ENV_ID, split="validation")
    env.reset(seed=1)
    done = False
    steps = 0
    while not done:
        _, _, terminated, truncated, info = env.step(np.array([0.5, 0.0]))
        done = terminated or truncated
        steps += 1
    assert info["outcome"] in {
        "success",
        "hard_touchdown",
        "tilt_limit",
        "out_of_bounds",
        "timeout",
    }
    assert steps <= 400


@pytest.mark.filterwarnings(
    r"ignore:.*Box observation space (minimum|maximum) value is.*:UserWarning"
)
def test_registered_environment_passes_env_checker_with_spec() -> None:
    check_env(gym.make(ENV_ID).unwrapped)
