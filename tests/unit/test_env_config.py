from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aero_rlmpc.envs import (
    ActuatorConfig,
    EnvConfig,
    InitialStateBox,
    LandingConfig,
    LimitsConfig,
    ReferenceProfile,
    RewardConfig,
    SensorConfig,
    TimingConfig,
    env_config_from_config,
    load_env_config,
)
from aero_rlmpc.utils import ConfigError, load_config

CONFIG: dict[str, Any] = {
    "timing": {"dt": 0.05, "substeps": 4, "t_max": 20.0},
    "initial_state": {
        "x": [-0.5, 0.5],
        "z": [1.8, 2.2],
        "vx": [-0.1, 0.1],
        "vz": [-0.6, -0.4],
        "theta": [-0.1, 0.1],
        "omega": [0.0, 0.0],
    },
    "landing": {"pad_half_width": 0.05, "soft_speed": 0.1, "tilt": 0.15, "rate": 0.3},
    "limits": {"tilt_failure": 0.8, "x_bound": 2.5, "soft_tilt": 0.5},
    "reference": {"v_min": 0.05, "kappa": 0.3},
    "sensors": {"noise_fraction": 0.01, "state_scale": [1.0] * 6},
    "reward": {
        "w_x": 1.0,
        "w_v": 1.0,
        "w_theta": 0.5,
        "w_u": 0.05,
        "w_c": 1.0,
        "success_bonus": 10.0,
        "failure_penalty": 10.0,
        "touchdown_weight": 1.0,
    },
    "actuator": {"lag_time_constant": 0.0},
}


def test_defaults_match_specification() -> None:
    config = EnvConfig()
    assert (config.timing.dt, config.timing.substeps, config.timing.t_max) == (0.05, 4, 20.0)
    assert config.initial_state.x == (-0.5, 0.5)
    assert config.initial_state.z == (1.8, 2.2)
    assert config.initial_state.vx == (-0.1, 0.1)
    assert config.initial_state.vz == (-0.6, -0.4)
    assert config.initial_state.theta == (-0.1, 0.1)
    assert config.initial_state.omega == (0.0, 0.0)
    assert config.landing == LandingConfig(0.05, 0.1, 0.15, 0.3)
    assert config.limits == LimitsConfig(0.8, 2.5, 0.5)
    assert config.reference == ReferenceProfile(0.05, 0.3)
    assert config.reward == RewardConfig(1.0, 1.0, 0.5, 0.05, 1.0, 10.0, 10.0, 1.0)
    assert config.actuator == ActuatorConfig(0.0)
    assert not config.actuator.enabled


def test_actuator_lag_is_enabled_only_when_positive() -> None:
    assert ActuatorConfig(0.5).enabled
    assert not ActuatorConfig(0.0).enabled
    assert ActuatorConfig(1).lag_time_constant == 1.0


def test_default_yaml_equals_dataclass_defaults(repo_root: Path) -> None:
    assert load_env_config(repo_root / "configs" / "env" / "default.yaml") == EnvConfig()


def test_default_yaml_has_provisional_header(repo_root: Path) -> None:
    first_line = (
        (repo_root / "configs" / "env" / "default.yaml").read_text(encoding="utf-8").splitlines()[0]
    )
    assert first_line == (
        "# Provisional normalized values; not validated physical data. "
        "See docs/SPECIFICATION.md §4.4 and §5.6."
    )


def test_default_yaml_loads_through_generic_loader(repo_root: Path) -> None:
    assert (
        env_config_from_config(load_config(repo_root / "configs" / "env" / "default.yaml")["env"])
        == EnvConfig()
    )


def test_initial_state_box_arrays() -> None:
    box = InitialStateBox()
    assert box.low.tolist() == [-0.5, 1.8, -0.1, -0.6, -0.1, 0.0]
    assert box.high.tolist() == [0.5, 2.2, 0.1, -0.4, 0.1, 0.0]


def test_noise_std_is_fraction_times_scale() -> None:
    sensors = SensorConfig(noise_fraction=0.02, state_scale=(1, 2, 3, 4, 5, 6))
    assert sensors.noise_std.tolist() == pytest.approx([0.02, 0.04, 0.06, 0.08, 0.1, 0.12])
    assert SensorConfig().noise_std.tolist() == [0.01] * 6


@pytest.mark.parametrize(
    ("altitude", "expected"),
    [(2.0, -0.6), (1.0, -0.3), (0.1, -0.05), (0.0, -0.05), (-0.5, -0.05)],
)
def test_reference_velocity(altitude: float, expected: float) -> None:
    velocity = ReferenceProfile().velocity(altitude)
    assert velocity[0] == 0.0
    assert velocity[1] == pytest.approx(expected)


def test_timing_coerces_numpy_integer() -> None:
    timing = TimingConfig(substeps=np.int64(2))
    assert timing.substeps == 2
    assert type(timing.substeps) is int


def test_configs_are_frozen() -> None:
    with pytest.raises(AttributeError):
        EnvConfig().timing = TimingConfig()  # type: ignore[misc]
    with pytest.raises(AttributeError):
        TimingConfig().dt = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: TimingConfig(dt=0.0), id="dt-zero"),
        pytest.param(lambda: TimingConfig(dt=-0.1), id="dt-negative"),
        pytest.param(lambda: TimingConfig(t_max=0.0), id="t-max-zero"),
        pytest.param(lambda: TimingConfig(dt=1.0, t_max=0.5), id="t-max-below-dt"),
        pytest.param(lambda: TimingConfig(substeps=0), id="substeps-zero"),
        pytest.param(lambda: TimingConfig(dt=math.nan), id="dt-nan"),
        pytest.param(lambda: InitialStateBox(x=(0.5, -0.5)), id="box-reversed"),
        pytest.param(lambda: InitialStateBox(z=(0.0, 1.0)), id="box-on-ground"),
        pytest.param(lambda: InitialStateBox(vx=(0.0,)), id="box-wrong-length"),  # type: ignore[arg-type]
        pytest.param(lambda: InitialStateBox(vz=(0.0, math.inf)), id="box-infinite"),
        pytest.param(lambda: InitialStateBox(x=0.5), id="box-scalar"),
        pytest.param(lambda: LandingConfig(pad_half_width=0.0), id="pad-zero"),
        pytest.param(lambda: LandingConfig(soft_speed=-1.0), id="speed-negative"),
        pytest.param(lambda: LandingConfig(tilt=math.nan), id="tilt-nan"),
        pytest.param(lambda: LimitsConfig(soft_tilt=0.9), id="soft-above-failure"),
        pytest.param(lambda: LimitsConfig(x_bound=0.0), id="x-bound-zero"),
        pytest.param(lambda: ReferenceProfile(v_min=0.0), id="v-min-zero"),
        pytest.param(lambda: ReferenceProfile(kappa=-0.1), id="kappa-negative"),
        pytest.param(lambda: SensorConfig(noise_fraction=-0.01), id="noise-negative"),
        pytest.param(lambda: SensorConfig(state_scale=(1.0,) * 5), id="scale-short"),
        pytest.param(
            lambda: SensorConfig(state_scale=(1.0, 1.0, 1.0, 1.0, 1.0, 0.0)), id="scale-0"
        ),
        pytest.param(lambda: ActuatorConfig(lag_time_constant=-0.1), id="lag-negative"),
        pytest.param(lambda: ActuatorConfig(lag_time_constant=math.inf), id="lag-infinite"),
        pytest.param(lambda: RewardConfig(w_x=-1.0), id="weight-negative"),
        pytest.param(lambda: RewardConfig(success_bonus=math.inf), id="bonus-infinite"),
        pytest.param(lambda: EnvConfig(landing=LandingConfig(tilt=0.6)), id="landing-above-soft"),
        pytest.param(
            lambda: EnvConfig(landing=LandingConfig(pad_half_width=3.0)), id="pad-beyond-bound"
        ),
        pytest.param(
            lambda: EnvConfig(initial_state=InitialStateBox(x=(-3.0, 3.0))), id="x0-beyond-bound"
        ),
        pytest.param(
            lambda: EnvConfig(initial_state=InitialStateBox(theta=(-0.9, 0.9))),
            id="theta0-beyond-failure",
        ),
    ],
)
def test_dataclass_validation_rejects(build: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        build()


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: TimingConfig(substeps=1.5), id="substeps-float"),  # type: ignore[arg-type]
        pytest.param(lambda: TimingConfig(substeps=True), id="substeps-bool"),  # type: ignore[arg-type]
        pytest.param(lambda: TimingConfig(dt="0.05"), id="dt-string"),  # type: ignore[arg-type]
        pytest.param(lambda: SensorConfig(state_scale="abcdef"), id="scale-string"),  # type: ignore[arg-type]
        pytest.param(lambda: SensorConfig(state_scale=1.0), id="scale-scalar"),  # type: ignore[arg-type]
        pytest.param(lambda: RewardConfig(w_x=None), id="weight-none"),  # type: ignore[arg-type]
        pytest.param(lambda: ActuatorConfig(lag_time_constant="1"), id="lag-string"),  # type: ignore[arg-type]
        pytest.param(lambda: EnvConfig(timing={}), id="section-wrong-type"),  # type: ignore[arg-type]
    ],
)
def test_dataclass_validation_rejects_wrong_types(build: Callable[[], object]) -> None:
    with pytest.raises(TypeError):
        build()


def mutated(mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    config = copy.deepcopy(CONFIG)
    mutate(config)
    return config


def test_from_config_values_and_int_coercion() -> None:
    config = env_config_from_config(
        mutated(lambda c: c["timing"].update(dt=1, t_max=30) or c["landing"].update(rate=1))
    )
    assert config.timing == TimingConfig(dt=1.0, substeps=4, t_max=30.0)
    assert config.landing.rate == 1.0
    assert isinstance(config.landing.rate, float)


def _delete(section: str, key: str | None = None) -> Callable[[dict[str, Any]], None]:
    def mutate(config: dict[str, Any]) -> None:
        if key is None:
            del config[section]
        else:
            del config[section][key]

    return mutate


def _assign(*path_and_value: object) -> Callable[[dict[str, Any]], None]:
    *path, value = path_and_value

    def mutate(config: dict[str, Any]) -> None:
        node = config
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return mutate


BAD_CONFIGS = [
    pytest.param(_delete("timing"), id="missing-section"),
    pytest.param(_assign("extra", {}), id="unknown-section"),
    pytest.param(_assign("timing", [1, 2]), id="section-not-mapping"),
    pytest.param(_delete("timing", "dt"), id="missing-key"),
    pytest.param(_assign("timing", "extra", 1.0), id="unknown-key"),
    pytest.param(_assign("timing", "dt", True), id="bool-number"),
    pytest.param(_assign("timing", "dt", "0.05"), id="string-number"),
    pytest.param(_assign("timing", "dt", None), id="null-number"),
    pytest.param(_assign("timing", "dt", -0.05), id="negative-dt"),
    pytest.param(_assign("timing", "substeps", 2.5), id="float-substeps"),
    pytest.param(_assign("timing", "substeps", True), id="bool-substeps"),
    pytest.param(_assign("timing", "substeps", 0), id="zero-substeps"),
    pytest.param(_assign("initial_state", "x", 0.5), id="box-scalar"),
    pytest.param(_assign("initial_state", "x", [0.5]), id="box-short"),
    pytest.param(_assign("initial_state", "x", [0.5, -0.5]), id="box-reversed"),
    pytest.param(_assign("initial_state", "x", ["a", 1.0]), id="box-string"),
    pytest.param(_delete("initial_state", "omega"), id="box-missing-field"),
    pytest.param(_assign("initial_state", "z", [-1.0, 1.0]), id="box-below-ground"),
    pytest.param(_assign("initial_state", "theta", [-0.9, 0.9]), id="box-exceeds-tilt-failure"),
    pytest.param(_assign("landing", "tilt", 0.6), id="landing-above-soft"),
    pytest.param(_assign("limits", "soft_tilt", 1.0), id="soft-above-failure"),
    pytest.param(_assign("reference", "kappa", 0.0), id="zero-kappa"),
    pytest.param(_assign("sensors", "state_scale", 1.0), id="scale-scalar"),
    pytest.param(_assign("sensors", "state_scale", [1.0] * 5), id="scale-short"),
    pytest.param(_assign("sensors", "state_scale", [1.0] * 5 + ["a"]), id="scale-string-entry"),
    pytest.param(_assign("sensors", "noise_fraction", -0.1), id="negative-noise"),
    pytest.param(_delete("sensors", "state_scale"), id="sensors-missing-scale"),
    pytest.param(_delete("actuator"), id="missing-actuator"),
    pytest.param(_delete("actuator", "lag_time_constant"), id="missing-lag"),
    pytest.param(_assign("actuator", "extra", 1.0), id="unknown-actuator-key"),
    pytest.param(_assign("actuator", "lag_time_constant", -0.5), id="negative-lag"),
    pytest.param(_assign("actuator", "lag_time_constant", "0.5"), id="string-lag"),
    pytest.param(_assign("reward", "w_x", -1.0), id="negative-weight"),
    pytest.param(_assign("reward", "failure_penalty", float("inf")), id="infinite-penalty"),
]


@pytest.mark.parametrize("mutate", BAD_CONFIGS)
def test_from_config_rejects_malformed(mutate: Callable[[dict[str, Any]], None]) -> None:
    with pytest.raises(ConfigError, match="broken"):
        env_config_from_config(mutated(mutate), "broken")


def test_from_config_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError, match="env"):
        env_config_from_config([1.0])  # type: ignore[arg-type]


def test_from_config_reads_actuator_lag() -> None:
    config = env_config_from_config(mutated(_assign("actuator", "lag_time_constant", 0.4)))
    assert config.actuator == ActuatorConfig(0.4)
    assert config.actuator.enabled


def test_load_from_yaml(tmp_yaml: Callable[..., Path], repo_root: Path) -> None:
    text = (
        (repo_root / "configs" / "env" / "default.yaml")
        .read_text(encoding="utf-8")
        .replace("dt: 0.05", "dt: 0.1")
    )
    config = load_env_config(tmp_yaml(text))
    assert config.timing.dt == 0.1
    assert config.timing.t_max == 20.0


@pytest.mark.parametrize("text", ["foo: 1", "env: 3", "env: {}", ""])
def test_load_rejects_malformed(tmp_yaml: Callable[..., Path], text: str) -> None:
    with pytest.raises(ConfigError):
        load_env_config(tmp_yaml(text))


def test_load_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_env_config(tmp_path / "absent.yaml")
