from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from aero_rlmpc.atmosphere import (
    AtmosphereParams,
    RelativeRange,
    WindConfig,
    WindLevel,
    WindModel,
    load_atmosphere_presets,
    load_wind_config,
)
from aero_rlmpc.dynamics import (
    VehicleParams,
    VehicleRandomizationConfig,
    VehicleSampling,
    load_vehicle_randomization,
)
from aero_rlmpc.envs import (
    ENV_ID,
    SPLIT_ATMOSPHERE_PRESET,
    DescentEnv,
    EnvConfig,
    make_env,
)
from aero_rlmpc.utils import episode_rngs

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / "configs" / "env"
PRESETS = load_atmosphere_presets(CONFIG_DIR / "atmosphere.yaml")[1]
WIND = load_wind_config(CONFIG_DIR / "wind.yaml")
VEHICLE = load_vehicle_randomization(CONFIG_DIR / "vehicle_randomization.yaml")
HIGH = {"initial_state": [0.0, 1000.0, 0.0, 0.0, 0.0, 0.0]}
HOVER = np.array([0.5, 0.0])
SEEDS = range(60)

CALM = WindLevel("calm", RelativeRange(), 0.0, RelativeRange())
HEAVY = VehicleSampling(*(RelativeRange(0.0, 0.5),) * 4)


def direct(split: str = "train", **kwargs: Any) -> DescentEnv:
    return DescentEnv(None, split, atmosphere_sampling=PRESETS, **kwargs)


class Counter:
    def __init__(self) -> None:
        self.calls = 0
        self.advances: list[float] = []

    def __call__(self, z: float) -> tuple[float, float]:
        self.calls += 1
        return (0.1, -0.05)

    def advance(self, dt: float) -> None:
        self.advances.append(dt)


def test_repository_yaml_covers_every_split() -> None:
    assert set(SPLIT_ATMOSPHERE_PRESET) <= set(WIND.splits)
    assert set(SPLIT_ATMOSPHERE_PRESET) <= set(VEHICLE.splits)
    for split in SPLIT_ATMOSPHERE_PRESET:
        assert WIND.choices(split)
        VEHICLE.sampling_for(split)


@pytest.mark.parametrize("split", sorted(SPLIT_ATMOSPHERE_PRESET))
def test_every_split_resolves_wind_and_vehicle_presets(split: str) -> None:
    env = make_env(split)
    names = {level.name for level in WIND.choices(split)}
    sampling = VEHICLE.sampling_for(split)
    seen = set()
    for seed in SEEDS:
        _, info = env.reset(options={"episode_seed": seed})
        assert info["wind_level"] in names
        seen.add(info["wind_level"])
        assert env.scenario.wind_level == info["wind_level"]
        for name in ("mass", "inertia", "drag_coefficient", "angular_damping"):
            delta = getattr(env.scenario.vehicle, name) / getattr(VehicleParams(), name) - 1.0
            assert getattr(sampling, name).contains(delta) or abs(delta) < 1e-12
    assert seen == names


def test_train_splits_mix_light_and_moderate_only() -> None:
    env = make_env("train")
    levels = {env.reset(options={"episode_seed": seed})[1]["wind_level"] for seed in range(80)}
    assert levels == {"light", "moderate"}


def test_ood_wind_split_is_severe_with_held_out_magnitudes() -> None:
    env = make_env("ood_wind")
    speeds, amplitudes = [], []
    for seed in SEEDS:
        _, info = env.reset(options={"episode_seed": seed})
        model = env.wind_model
        assert isinstance(model, WindModel)
        assert info["wind_level"] == "severe"
        assert 0.2 <= abs(model.shear.mean_speed) <= 0.35
        assert 0.15 <= abs(model.gust.amplitude) <= 0.30
        assert model.turbulence.sigma == 0.10
        speeds.append(model.shear.mean_speed)
        amplitudes.append(model.gust.amplitude)
    assert min(speeds) < 0.0 < max(speeds)
    assert min(amplitudes) < 0.0 < max(amplitudes)


def test_ood_wind_keeps_in_range_vehicle_and_train_atmosphere() -> None:
    env = make_env("ood_wind")
    for seed in SEEDS:
        env.reset(options={"episode_seed": seed})
        vehicle = env.scenario.vehicle
        assert abs(vehicle.mass - 1.0) <= 0.2 + 1e-12
        assert abs(env.scenario.atmosphere.surface_density - 1.0) <= 0.2 + 1e-12


def test_ood_combined_is_severe_with_out_of_range_vehicle() -> None:
    env = make_env("ood_combined")
    for seed in SEEDS:
        _, info = env.reset(options={"episode_seed": seed})
        assert info["wind_level"] == "severe"
        for name in ("mass", "inertia", "drag_coefficient", "angular_damping"):
            delta = getattr(env.scenario.vehicle, name) / getattr(VehicleParams(), name) - 1.0
            assert 0.2 - 1e-12 <= abs(delta) <= 0.4 + 1e-12


def test_calm_nominal_has_zero_wind_and_nominal_vehicle() -> None:
    env = make_env("calm_nominal")
    for seed in range(10):
        _, info = env.reset(options={"episode_seed": seed, **HIGH})
        assert info["wind_level"] == "calm"
        assert env.scenario.vehicle == VehicleParams()
        assert env.scenario.atmosphere == AtmosphereParams()
        assert info["wind"].tolist() == [0.0, 0.0]
        for _ in range(40):
            _, _, _, _, info = env.step(HOVER)
            assert info["wind"].tolist() == [0.0, 0.0]


def test_calm_nominal_matches_a_disturbance_free_environment() -> None:
    windy, plain = make_env("calm_nominal"), direct("calm_nominal")
    actions = np.random.default_rng(0).uniform([0.3, -0.3], [0.7, 0.3], size=(30, 2))
    for env in (windy, plain):
        env.reset(options={"episode_seed": 5, **HIGH})
    for action in actions:
        assert np.array_equal(windy.step(action)[0], plain.step(action)[0])
        assert np.array_equal(windy.state, plain.state)


def test_info_reports_wind_at_reset_and_after_each_step() -> None:
    env = make_env("ood_wind")
    _, info = env.reset(options={"episode_seed": 3, **HIGH})
    model = env.wind_model
    assert isinstance(model, WindModel)
    assert info["wind"].shape == (2,)
    assert np.array_equal(info["wind"], model(1000.0))
    assert model.time == 0.0
    for step in range(1, 6):
        _, _, _, _, info = env.step(HOVER)
        assert model.time == pytest.approx(step * env.config.timing.dt)
        assert np.array_equal(info["wind"], model(env.state[1]))
    info["wind"][:] = 99.0
    assert env.step(HOVER)[4]["wind"][0] != 99.0


def test_wind_changes_trajectory_relative_to_calm() -> None:
    severe, calm = make_env("ood_wind"), make_env("calm_nominal")
    options = {"episode_seed": 8, **HIGH}
    severe.reset(options=options)
    calm.reset(options=options)
    for _ in range(40):
        severe.step(HOVER)
        calm.step(HOVER)
    assert abs(severe.state[2] - calm.state[2]) > 1e-3


def test_advance_is_called_exactly_once_per_step_after_integration() -> None:
    probe = Counter()
    env = direct(wind_factory=lambda scenario, rngs: probe)
    env.reset(options={"episode_seed": 1, **HIGH})
    assert probe.calls == 1
    assert probe.advances == []
    for step in range(1, 8):
        env.step(HOVER)
        assert probe.advances == [env.config.timing.dt] * step
    assert probe.calls == 1 + 7 * (4 * 4 + 1)


def test_advance_is_called_once_per_step_for_config_wind() -> None:
    env = make_env("train")
    env.reset(options={"episode_seed": 1, **HIGH})
    model = env.wind_model
    assert isinstance(model, WindModel)
    start = model.turbulence.value
    env.step(HOVER)
    assert model.time == pytest.approx(0.05)
    assert not np.array_equal(model.turbulence.value, start)


def test_plain_callable_wind_is_static_and_reported() -> None:
    env = direct(wind_factory=lambda scenario, rngs: lambda z: (0.2, -0.1))
    _, info = env.reset(options={"episode_seed": 1, **HIGH})
    assert info["wind"].tolist() == [0.2, -0.1]
    assert info["wind_level"] is None
    for _ in range(3):
        _, _, _, _, info = env.step(HOVER)
        assert info["wind"].tolist() == [0.2, -0.1]


def test_no_wind_reports_zero_vector() -> None:
    env = direct()
    _, info = env.reset(seed=0)
    assert info["wind"].tolist() == [0.0, 0.0]
    assert info["wind_level"] is None
    assert env.wind_model is None
    assert env.step(HOVER)[4]["wind"].tolist() == [0.0, 0.0]


def rollout_record(split: str, seed: int, actions: np.ndarray) -> dict[str, Any]:
    env = make_env(split)
    env.reset(options={"episode_seed": seed, **HIGH})
    model = env.wind_model
    assert isinstance(model, WindModel)
    held, turbulence, wind = [model.held], [model.turbulence.value], []
    for action in actions:
        info = env.step(action)[4]
        held.append(model.held)
        turbulence.append(model.turbulence.value)
        wind.append((info["wind"], model.shear(env.state[1])))
    return {
        "scenario": env.scenario,
        "level": env.scenario.wind_level,
        "shear": model.shear,
        "gust": model.gust,
        "held": np.array(held),
        "turbulence": np.array(turbulence),
        "wind": wind,
    }


@pytest.mark.parametrize("split", ["train", "ood_wind", "ood_combined", "ood_atmos"])
def test_common_random_numbers_hold_for_any_action_sequence(split: str) -> None:
    rng = np.random.default_rng(1)
    first_actions = np.tile(HOVER, (60, 1))
    second_actions = rng.uniform([0.0, -1.0], [1.0, 1.0], size=(60, 2))
    for seed in (0, 7, 123456):
        first = rollout_record(split, seed, first_actions)
        second = rollout_record(split, seed, second_actions)
        assert first["scenario"] == second["scenario"]
        assert first["level"] == second["level"]
        assert first["shear"] == second["shear"]
        assert first["gust"] == second["gust"]
        assert np.array_equal(first["turbulence"], second["turbulence"])
        assert np.array_equal(first["held"], second["held"])
        for (wind_a, shear_a), (wind_b, shear_b) in zip(first["wind"], second["wind"], strict=True):
            assert wind_a[1] == wind_b[1]
            assert wind_a[0] - shear_a == pytest.approx(wind_b[0] - shear_b, abs=1e-12)


def test_common_random_numbers_scenario_includes_vehicle_and_level() -> None:
    first, second = make_env("ood_combined"), make_env("ood_combined")
    first.reset(options={"episode_seed": 11})
    second.reset(options={"episode_seed": 11})
    assert first.scenario == second.scenario
    assert first.scenario.vehicle != VehicleParams()
    assert first.scenario.wind_level == "severe"
    second.reset(options={"episode_seed": 12})
    assert first.scenario != second.scenario


def test_scenario_wind_level_matches_the_sampled_wind_model() -> None:
    env = make_env("train")
    for seed in SEEDS:
        env.reset(options={"episode_seed": seed})
        model = env.wind_model
        assert isinstance(model, WindModel)
        level = WIND.levels[env.scenario.wind_level or ""]
        assert model.turbulence.sigma == level.sigma
        assert level.mean_speed.contains(model.shear.mean_speed)


def test_wind_streams_do_not_disturb_other_streams() -> None:
    first, second = make_env("train"), make_env("calm_nominal")
    first.reset(options={"episode_seed": 21})
    second.reset(options={"episode_seed": 21})
    assert first.scenario.initial_state == second.scenario.initial_state
    rngs = episode_rngs(21)
    rngs["wind"].random(100)
    third = make_env("train")
    third.reset(options={"episode_seed": 21})
    assert third.scenario == first.scenario


def test_reset_with_split_option_switches_wind_and_vehicle_presets() -> None:
    env = make_env("train")
    _, info = env.reset(options={"episode_seed": 2, "split": "calm_nominal"})
    assert info["wind_level"] == "calm"
    assert env.scenario.vehicle == VehicleParams()
    _, info = env.reset(options={"episode_seed": 2, "split": "ood_wind"})
    assert info["wind_level"] == "severe"


def test_unknown_split_still_reports_unknown_split() -> None:
    with pytest.raises(ValueError, match="unknown split"):
        make_env("train").reset(options={"split": "bogus"})


def test_first_class_constructor_arguments_match_make_env() -> None:
    explicit = DescentEnv(
        None,
        "ood_wind",
        atmosphere_sampling=PRESETS,
        vehicle=VehicleParams(),
        wind_config=WIND,
        vehicle_randomization=VEHICLE,
    )
    made = make_env("ood_wind")
    actions = np.random.default_rng(2).uniform([0.2, -0.5], [0.8, 0.5], size=(25, 2))
    for env in (explicit, made):
        env.reset(options={"episode_seed": 4, **HIGH})
    for action in actions:
        assert np.array_equal(explicit.step(action)[0], made.step(action)[0])


def test_wind_config_and_wind_factory_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        direct(wind_config=WIND, wind_factory=lambda scenario, rngs: None)


def test_vehicle_randomization_and_sampler_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        direct(vehicle_randomization=VEHICLE, vehicle_sampler=lambda rng, nominal: nominal)


def test_constructor_type_checks() -> None:
    with pytest.raises(TypeError, match="WindConfig"):
        direct(wind_config={})
    with pytest.raises(TypeError, match="VehicleRandomizationConfig"):
        direct(vehicle_randomization={})


def test_constructor_requires_every_split_to_have_wind_and_vehicle_entries() -> None:
    partial_wind = WindConfig({"calm": CALM}, {"train": ("calm",)})
    with pytest.raises(ValueError, match="wind config has no entry for splits"):
        direct(wind_config=partial_wind)
    partial_vehicle = VehicleRandomizationConfig({"p": HEAVY}, {"train": "p"})
    with pytest.raises(ValueError, match="vehicle randomization config has no entry"):
        direct(vehicle_randomization=partial_vehicle)


def test_constructor_rejects_randomization_unsafe_for_the_nominal_vehicle() -> None:
    unsafe = VehicleRandomizationConfig(
        {"p": HEAVY}, {split: "p" for split in SPLIT_ATMOSPHERE_PRESET}
    )
    with pytest.raises(ValueError, match="hover throttle"):
        direct(vehicle=VehicleParams(max_thrust=1.5), vehicle_randomization=unsafe)
    direct(vehicle=VehicleParams(max_thrust=1.6), vehicle_randomization=unsafe)


def test_make_env_prefers_explicit_overrides_over_files() -> None:
    custom = WindConfig({"calm": CALM}, {split: ("calm",) for split in SPLIT_ATMOSPHERE_PRESET})
    env = make_env("ood_wind", wind_config=custom)
    assert env.reset(seed=0)[1]["wind_level"] == "calm"
    sampler_env = make_env("ood_combined", vehicle_sampler=lambda rng, nominal: nominal)
    sampler_env.reset(seed=0)
    assert sampler_env.scenario.vehicle == VehicleParams()
    randomization = make_env("ood_combined", vehicle_randomization=VEHICLE)
    randomization.reset(seed=0)
    assert randomization.scenario.vehicle != VehicleParams()


def test_from_files_rejects_path_and_object_for_the_same_setting() -> None:
    with pytest.raises(ValueError, match="wind_config"):
        DescentEnv.from_files(
            CONFIG_DIR / "default.yaml",
            CONFIG_DIR / "atmosphere.yaml",
            wind_path=CONFIG_DIR / "wind.yaml",
            wind_config=WIND,
        )


def test_from_files_without_disturbance_paths_matches_m3_behaviour() -> None:
    env = DescentEnv.from_files(CONFIG_DIR / "default.yaml", CONFIG_DIR / "atmosphere.yaml")
    _, info = env.reset(seed=0)
    assert info["wind"].tolist() == [0.0, 0.0]
    assert env.scenario.vehicle == VehicleParams()


@pytest.mark.filterwarnings(
    r"ignore:.*Box observation space (minimum|maximum) value is.*:UserWarning"
)
@pytest.mark.parametrize("split", ["train", "ood_wind", "ood_combined", "calm_nominal"])
def test_env_checker_passes_for_make_env_splits(split: str) -> None:
    check_env(make_env(split), skip_render_check=True)


@pytest.mark.filterwarnings(
    r"ignore:.*Box observation space (minimum|maximum) value is.*:UserWarning"
)
def test_registered_environment_includes_disturbances() -> None:
    env = gym.make(ENV_ID, split="ood_wind")
    _, info = env.reset(seed=0)
    assert info["wind_level"] == "severe"
    assert env.unwrapped.wind_model is not None
    check_env(env.unwrapped, skip_render_check=True)


def test_full_episode_with_disturbances_terminates_with_finite_values() -> None:
    env = make_env("ood_combined")
    env.reset(options={"episode_seed": 3})
    for _ in range(400):
        observation, reward, terminated, truncated, info = env.step(HOVER)
        assert np.all(np.isfinite(observation))
        assert np.isfinite(reward)
        assert np.all(np.isfinite(info["wind"]))
        if terminated or truncated:
            break
    assert terminated or truncated


def test_actuator_lag_and_wind_compose() -> None:
    config = dataclasses.replace(
        EnvConfig(), actuator=dataclasses.replace(EnvConfig().actuator, lag_time_constant=0.3)
    )
    env = DescentEnv(
        config,
        "train",
        atmosphere_sampling=PRESETS,
        wind_config=WIND,
        vehicle_randomization=VEHICLE,
    )
    env.reset(options={"episode_seed": 1, **HIGH})
    info = env.step(np.array([1.0, 0.0]))[4]
    assert info["action_applied"][0] < 1.0
    assert info["wind"].shape == (2,)
