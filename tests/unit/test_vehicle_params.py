from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aero_rlmpc.dynamics import VehicleParams, load_vehicle_params, vehicle_params_from_config
from aero_rlmpc.utils import ConfigError

CONFIG: dict[str, Any] = {
    "mass": 1.0,
    "inertia": 1.0,
    "drag_coefficient": 0.3,
    "angular_damping": 0.2,
    "gravity": 1.0,
    "max_thrust": 2.0,
    "max_torque": 0.5,
}


def test_defaults_match_specification() -> None:
    params = VehicleParams()
    assert params.mass == 1.0
    assert params.inertia == 1.0
    assert params.drag_coefficient == 0.3
    assert params.angular_damping == 0.2
    assert params.gravity == 1.0
    assert params.max_thrust == 2.0
    assert params.max_torque == 0.5


def test_hover_throttle_nominal_is_one_half() -> None:
    assert VehicleParams().hover_throttle == 0.5


def test_hover_throttle_scales_with_mass_and_thrust() -> None:
    params = VehicleParams(mass=1.2, gravity=1.0, max_thrust=3.0)
    assert params.hover_throttle == pytest.approx(0.4)


@pytest.mark.parametrize("mass", [2.0, 3.0])
def test_rejects_vehicle_that_cannot_decelerate(mass: float) -> None:
    with pytest.raises(ValueError, match="decelerate"):
        VehicleParams(mass=mass)


def test_accepts_just_below_unit_hover_throttle() -> None:
    assert VehicleParams(mass=1.99).hover_throttle < 1.0


@pytest.mark.parametrize(
    "field", ["mass", "inertia", "drag_coefficient", "angular_damping", "gravity", "max_thrust"]
)
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_rejects_non_finite(field: str, bad: float) -> None:
    with pytest.raises(ValueError):
        VehicleParams(**{field: bad})


@pytest.mark.parametrize("field", ["mass", "inertia", "gravity", "max_thrust", "max_torque"])
@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_rejects_non_positive(field: str, bad: float) -> None:
    with pytest.raises(ValueError, match=field):
        VehicleParams(**{field: bad})


@pytest.mark.parametrize("field", ["drag_coefficient", "angular_damping"])
def test_rejects_negative_but_allows_zero(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        VehicleParams(**{field: -0.1})
    assert getattr(VehicleParams(**{field: 0.0}), field) == 0.0


@pytest.mark.parametrize("bad", [True, "1.0", None, [1.0]])
def test_rejects_non_numbers(bad: object) -> None:
    with pytest.raises(TypeError):
        VehicleParams(mass=bad)  # type: ignore[arg-type]


def test_coerces_integers_to_float() -> None:
    params = VehicleParams(mass=1, max_thrust=np.int64(4))
    assert isinstance(params.mass, float)
    assert params.max_thrust == 4.0


def test_params_are_frozen() -> None:
    with pytest.raises(AttributeError):
        VehicleParams().mass = 2.0  # type: ignore[misc]


def mutated(mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    config = copy.deepcopy(CONFIG)
    mutate(config)
    return config


def test_from_config_values_and_int_coercion() -> None:
    params = vehicle_params_from_config(mutated(lambda c: c.update(mass=1, max_thrust=4)))
    assert params == VehicleParams(mass=1.0, max_thrust=4.0)


def _delete(key: str) -> Callable[[dict[str, Any]], None]:
    return lambda config: config.pop(key)


def _assign(key: str, value: object) -> Callable[[dict[str, Any]], None]:
    return lambda config: config.update({key: value})


BAD_CONFIGS = [
    pytest.param(_delete("mass"), id="missing-key"),
    pytest.param(_assign("extra", 1.0), id="unknown-key"),
    pytest.param(_assign("mass", True), id="bool-number"),
    pytest.param(_assign("mass", "1.0"), id="string-number"),
    pytest.param(_assign("mass", None), id="null-number"),
    pytest.param(_assign("mass", 0.0), id="non-positive"),
    pytest.param(_assign("drag_coefficient", -0.1), id="negative-drag"),
    pytest.param(_assign("angular_damping", float("nan")), id="nan"),
    pytest.param(_assign("max_thrust", 1.0), id="hover-throttle-one"),
]


@pytest.mark.parametrize("mutate", BAD_CONFIGS)
def test_from_config_rejects_malformed(mutate: Callable[[dict[str, Any]], None]) -> None:
    with pytest.raises(ConfigError, match="broken"):
        vehicle_params_from_config(mutated(mutate), "broken")


def test_from_config_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError, match="vehicle"):
        vehicle_params_from_config([1.0])  # type: ignore[arg-type]


def test_load_from_yaml(tmp_yaml: Callable[..., Path]) -> None:
    path = tmp_yaml(
        """
        vehicle:
          mass: 1.5
          inertia: 2.0
          drag_coefficient: 0.1
          angular_damping: 0.0
          gravity: 1.0
          max_thrust: 3.0
          max_torque: 0.25
        """
    )
    assert load_vehicle_params(path) == VehicleParams(1.5, 2.0, 0.1, 0.0, 1.0, 3.0, 0.25)


@pytest.mark.parametrize(
    "text",
    [
        "other: 1",
        "vehicle: 3",
        "vehicle: {mass: 1.0}",
        "vehicle: {mass: -1.0, inertia: 1.0, drag_coefficient: 0.3, angular_damping: 0.2,"
        " gravity: 1.0, max_thrust: 2.0, max_torque: 0.5}",
    ],
)
def test_load_rejects_malformed(tmp_yaml: Callable[..., Path], text: str) -> None:
    with pytest.raises(ConfigError):
        load_vehicle_params(tmp_yaml(text))


def test_real_config_equals_defaults(repo_root: Path) -> None:
    assert load_vehicle_params(repo_root / "configs" / "env" / "vehicle.yaml") == VehicleParams()
