from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from aero_rlmpc.controllers import MPCController, load_mpc_controller
from aero_rlmpc.dynamics import load_vehicle_params
from aero_rlmpc.envs import (
    ConfigOverrides,
    load_env_config,
    make_env,
    overlay_config_dir,
    overrides_from_config,
)
from aero_rlmpc.evaluation import EvaluationSpec, evaluate, records_to_frame
from aero_rlmpc.utils import ConfigError, load_yaml

TIMING_COLUMNS = (
    "step_time_mean",
    "step_time_p95",
    "solve_time_mean",
    "solve_time_p95",
)
IDENTITY = ConfigOverrides(
    horizon=5, actuator_lag=0.0, max_thrust=2.0, drag_scale=1.0, density_scale=1.0
)


def test_default_overrides_are_empty_and_write_nothing(tmp_path: Path, fast_configs: Path) -> None:
    overrides = ConfigOverrides()
    assert overrides.is_default
    assert overrides.to_mapping() == {}
    target = tmp_path / "overlay"
    assert overlay_config_dir(fast_configs, target, overrides) == fast_configs
    assert not target.exists()


def test_to_mapping_lists_only_the_overridden_values() -> None:
    overrides = ConfigOverrides(horizon=10, density_scale=1.5)
    assert not overrides.is_default
    assert overrides.to_mapping() == {"horizon": 10, "density_scale": 1.5}


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"horizon": 0}, ValueError, "horizon"),
        ({"horizon": 2.5}, TypeError, "horizon"),
        ({"horizon": True}, TypeError, "horizon"),
        ({"actuator_lag": -0.1}, ValueError, "actuator_lag"),
        ({"actuator_lag": float("nan")}, ValueError, "actuator_lag"),
        ({"max_thrust": 0.0}, ValueError, "max_thrust"),
        ({"drag_scale": -1.0}, ValueError, "drag_scale"),
        ({"density_scale": "2"}, TypeError, "density_scale"),
    ],
)
def test_overrides_are_validated(
    kwargs: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        ConfigOverrides(**kwargs)


def test_overrides_from_config_is_strict() -> None:
    assert overrides_from_config({}) == ConfigOverrides()
    built = overrides_from_config({"horizon": 20, "actuator_lag": 0.1, "max_thrust": 1.5})
    assert built == ConfigOverrides(horizon=20, actuator_lag=0.1, max_thrust=1.5)
    for section, match in (
        ([], "mapping"),
        ({"unknown": 1}, "unknown keys"),
        ({"horizon": 2.5}, "integer"),
        ({"horizon": True}, "integer"),
        ({"max_thrust": "2"}, "number"),
        ({"drag_scale": 0}, "positive"),
    ):
        with pytest.raises(ConfigError, match=match):
            overrides_from_config(section)  # type: ignore[arg-type]


def test_overlay_applies_each_override_to_its_file(tmp_path: Path, fast_configs: Path) -> None:
    overrides = ConfigOverrides(
        horizon=10, actuator_lag=0.1, max_thrust=1.5, drag_scale=1.5, density_scale=0.8
    )
    root = overlay_config_dir(fast_configs, tmp_path / "overlay", overrides)
    assert root == tmp_path / "overlay"
    assert load_mpc_controller(root).config.horizon == 10
    assert load_env_config(root / "env" / "default.yaml").actuator.lag_time_constant == 0.1
    vehicle = load_vehicle_params(root / "env" / "vehicle.yaml")
    assert vehicle.max_thrust == 1.5
    assert vehicle.drag_coefficient == pytest.approx(0.45)
    atmosphere = load_yaml(root / "env" / "atmosphere.yaml")["atmosphere"]
    assert atmosphere["nominal"]["surface_density"] == pytest.approx(0.8)
    base = load_yaml(fast_configs / "env" / "vehicle.yaml")["vehicle"]
    assert base["max_thrust"] == 2.0
    assert load_mpc_controller(fast_configs).config.horizon == 5


def test_overlay_leaves_untouched_files_identical(tmp_path: Path, fast_configs: Path) -> None:
    root = overlay_config_dir(fast_configs, tmp_path / "overlay", ConfigOverrides(max_thrust=1.5))
    for name in ("controllers/mpc.yaml", "env/default.yaml", "env/wind.yaml", "env/splits.yaml"):
        assert (root / name).read_bytes() == (fast_configs / name).read_bytes()


def test_overlay_can_be_rebuilt_in_place(tmp_path: Path, fast_configs: Path) -> None:
    target = tmp_path / "overlay"
    overlay_config_dir(fast_configs, target, ConfigOverrides(max_thrust=1.5))
    again = overlay_config_dir(fast_configs, target, ConfigOverrides(max_thrust=2.5))
    assert load_vehicle_params(again / "env" / "vehicle.yaml").max_thrust == 2.5


def test_overlay_rejects_bad_arguments(tmp_path: Path, fast_configs: Path) -> None:
    with pytest.raises(TypeError, match="ConfigOverrides"):
        overlay_config_dir(fast_configs, tmp_path / "x", {"horizon": 5})  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="not found"):
        overlay_config_dir(tmp_path / "missing", tmp_path / "x", ConfigOverrides(horizon=5))
    with pytest.raises(ValueError, match="differ"):
        overlay_config_dir(fast_configs, fast_configs, ConfigOverrides(horizon=5))


def test_environment_uses_the_overridden_plant(tmp_path: Path, fast_configs: Path) -> None:
    overrides = ConfigOverrides(max_thrust=1.5, drag_scale=1.5, density_scale=0.8, actuator_lag=0.1)
    root = overlay_config_dir(fast_configs, tmp_path / "overlay", overrides)
    env = make_env("calm_nominal", root)
    env.reset(options={"episode_seed": 500_000})
    assert env.scenario.vehicle.max_thrust == 1.5
    assert env.scenario.vehicle.drag_coefficient == pytest.approx(0.45)
    assert env.scenario.atmosphere.surface_density == pytest.approx(0.8)
    assert env.config.actuator.lag_time_constant == 0.1
    reference = make_env("calm_nominal", fast_configs)
    reference.reset(options={"episode_seed": 500_000})
    assert reference.scenario.vehicle.max_thrust == 2.0
    assert reference.scenario.atmosphere.surface_density == 1.0


def test_controllers_loaded_from_the_base_keep_nominal_knowledge(
    tmp_path: Path, fast_configs: Path
) -> None:
    overrides = ConfigOverrides(max_thrust=1.5, drag_scale=2.0, density_scale=2.0)
    overlay_config_dir(fast_configs, tmp_path / "overlay", overrides)
    mpc = load_mpc_controller(fast_configs)
    assert isinstance(mpc, MPCController)
    assert mpc.vehicle.max_thrust == 2.0
    assert mpc.vehicle.drag_coefficient == 0.3
    assert mpc.atmosphere.surface_density == 1.0


def test_identity_overrides_reproduce_the_shipped_results(
    tmp_path: Path, fast_configs: Path
) -> None:
    root = overlay_config_dir(fast_configs, tmp_path / "overlay", IDENTITY)
    assert root != fast_configs
    for split in ("calm_nominal", "id_test"):
        seeds = (50_000, 50_001) if split == "id_test" else (500_000, 500_001)
        spec = EvaluationSpec("mpc", split, seeds)
        base = records_to_frame(
            evaluate(lambda: load_mpc_controller(fast_configs), spec, fast_configs)
        ).drop(columns=list(TIMING_COLUMNS))
        overlaid = records_to_frame(evaluate(lambda: load_mpc_controller(root), spec, root)).drop(
            columns=list(TIMING_COLUMNS)
        )
        assert base.equals(overlaid)
