from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aero_rlmpc.atmosphere import AtmosphereParams
from aero_rlmpc.controllers import (
    BaselineController,
    BaselineGains,
    Controller,
    baseline_gains_from_config,
    load_baseline_gains,
)
from aero_rlmpc.dynamics import OMEGA, VX, VehicleParams, action_to_controls, dynamics
from aero_rlmpc.envs import EnvConfig, LimitsConfig, ReferenceProfile
from aero_rlmpc.utils import ConfigError

CONFIG: dict[str, Any] = {
    "gains": {
        "kp_x": 0.4,
        "kd_x": 1.0,
        "max_tilt_command": 0.3,
        "kp_v": 2.0,
        "ki_v": 0.5,
        "integral_limit": 0.5,
        "kp_theta": 8.0,
        "kd_theta": 4.0,
    },
    "provenance": {"method": "grid_search", "n_episodes": 50},
}
GAIN_NAMES = tuple(CONFIG["gains"])
V_REF_AT_ONE = -0.3


def observation(
    x: float = 0.0,
    z: float = 1.0,
    vx: float = 0.0,
    vz: float = V_REF_AT_ONE,
    theta: float = 0.0,
    omega: float = 0.0,
    time_to_go: float = 0.5,
) -> np.ndarray:
    return np.array([x, z, vx, vz, theta, omega, time_to_go])


@pytest.fixture
def controller() -> BaselineController:
    return BaselineController.from_config(BaselineGains(), EnvConfig())


def test_is_a_controller(controller: BaselineController) -> None:
    assert isinstance(controller, Controller)
    assert controller.gains == BaselineGains()


def test_hover_at_reference_uses_gravity_feedforward(controller: BaselineController) -> None:
    action, info = controller.act(observation())
    assert action[0] == pytest.approx(VehicleParams().hover_throttle)
    assert action[1] == 0.0
    assert info["theta_des"] == 0.0
    assert info["velocity_error"] == pytest.approx(0.0)
    assert info["integral"] == pytest.approx(0.0)


def test_feedforward_follows_vehicle_parameters() -> None:
    vehicle = VehicleParams(mass=1.2, max_thrust=3.0)
    controller = BaselineController.from_config(BaselineGains(), EnvConfig(), vehicle)
    action, _ = controller.act(observation())
    assert action[0] == pytest.approx(vehicle.hover_throttle)


def test_diagnostics_keys(controller: BaselineController) -> None:
    _, info = controller.act(observation())
    assert set(info) == {
        "theta_des",
        "velocity_error",
        "integral",
        "tilt_command_saturated",
        "throttle_saturated",
        "torque_saturated",
    }
    assert not info["tilt_command_saturated"]
    assert not info["throttle_saturated"]
    assert not info["torque_saturated"]


def test_action_is_a_float_vector_inside_the_box(controller: BaselineController) -> None:
    action, _ = controller.act(observation(x=0.4, vz=-0.9, theta=0.2, omega=0.3))
    assert action.shape == (2,)
    assert action.dtype == np.float64
    assert 0.0 <= action[0] <= 1.0
    assert -1.0 <= action[1] <= 1.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_lateral_sign_convention_matches_the_dynamics(
    controller: BaselineController, sign: float
) -> None:
    x = 0.3 * sign
    _, info = controller.act(observation(x=x))
    assert math.copysign(1.0, info["theta_des"]) == -sign
    state = np.array([x, 1.0, 0.0, V_REF_AT_ONE, info["theta_des"], 0.0])
    controls = action_to_controls([0.5, 0.0], VehicleParams())
    acceleration = dynamics(state, controls, VehicleParams(), AtmosphereParams())[VX]
    assert acceleration * x < 0.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_torque_drives_tilt_toward_the_desired_tilt(
    controller: BaselineController, sign: float
) -> None:
    action, info = controller.act(observation(x=0.3 * sign))
    assert action[1] * info["theta_des"] > 0.0
    state = np.zeros(6)
    controls = action_to_controls(action, VehicleParams())
    angular_acceleration = dynamics(state, controls, VehicleParams(), AtmosphereParams())[OMEGA]
    assert angular_acceleration * info["theta_des"] > 0.0


def test_velocity_derivative_term_opposes_lateral_speed(controller: BaselineController) -> None:
    _, info = controller.act(observation(vx=0.2))
    assert info["theta_des"] < 0.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_tilt_command_saturates(controller: BaselineController, sign: float) -> None:
    _, info = controller.act(observation(x=10.0 * sign))
    assert info["theta_des"] == -sign * BaselineGains().max_tilt_command
    assert info["tilt_command_saturated"]


def test_throttle_saturates_high_when_descending_too_fast(
    controller: BaselineController,
) -> None:
    action, info = controller.act(observation(vz=-5.0))
    assert action[0] == 1.0
    assert info["throttle_saturated"]
    assert info["velocity_error"] < 0.0


def test_throttle_saturates_low_when_climbing_too_fast(controller: BaselineController) -> None:
    action, info = controller.act(observation(vz=5.0))
    assert action[0] == 0.0
    assert info["throttle_saturated"]


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_torque_saturates(controller: BaselineController, sign: float) -> None:
    action, info = controller.act(observation(theta=0.5 * sign, omega=0.5 * sign))
    assert action[1] == -sign
    assert info["torque_saturated"]


def test_throttle_command_responds_with_the_right_sign(controller: BaselineController) -> None:
    faster, _ = controller.act(observation(vz=V_REF_AT_ONE - 0.1))
    controller.reset()
    slower, _ = controller.act(observation(vz=V_REF_AT_ONE + 0.1))
    assert faster[0] > VehicleParams().hover_throttle > slower[0]


def test_integral_accumulates_error_times_dt(controller: BaselineController) -> None:
    controller.act(observation(vz=V_REF_AT_ONE + 0.2))
    assert controller.integral == pytest.approx(0.2 * EnvConfig().timing.dt)
    controller.act(observation(vz=V_REF_AT_ONE + 0.2))
    assert controller.integral == pytest.approx(0.4 * EnvConfig().timing.dt)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_anti_windup_clamps_the_integral(controller: BaselineController, sign: float) -> None:
    limit = BaselineGains().integral_limit
    for _ in range(200):
        _, info = controller.act(observation(vz=V_REF_AT_ONE + 3.0 * sign))
    assert info["integral"] == sign * limit
    assert controller.integral == sign * limit
    controller.act(observation(vz=V_REF_AT_ONE + 3.0 * sign))
    assert controller.integral == sign * limit


def test_integral_unwinds_after_saturation(controller: BaselineController) -> None:
    for _ in range(200):
        controller.act(observation(vz=V_REF_AT_ONE + 3.0))
    controller.act(observation(vz=V_REF_AT_ONE - 3.0))
    assert controller.integral < BaselineGains().integral_limit


def test_reset_clears_the_integrator(controller: BaselineController) -> None:
    for _ in range(10):
        controller.act(observation(vz=V_REF_AT_ONE + 0.5))
    assert controller.integral != 0.0
    controller.reset()
    assert controller.integral == 0.0
    controller.act(observation(vz=V_REF_AT_ONE + 0.5))
    controller.reset(seed=7)
    assert controller.integral == 0.0


def test_cos_floor_prevents_blow_up_at_large_tilt(controller: BaselineController) -> None:
    action, info = controller.act(observation(theta=2.0))
    assert action[0] == pytest.approx(0.5 / math.cos(EnvConfig().limits.tilt_failure))
    assert np.all(np.isfinite(action))
    assert not info["throttle_saturated"]


def test_throttle_compensates_tilt_up_to_the_floor(controller: BaselineController) -> None:
    action, _ = controller.act(observation(theta=0.4))
    assert action[0] == pytest.approx(0.5 / math.cos(0.4))


def test_vertical_loop_uses_the_reference_profile() -> None:
    reference = ReferenceProfile(v_min=0.05, kappa=0.3)
    controller = BaselineController(BaselineGains(), VehicleParams(), reference, 0.05, 0.8)
    near_ground, info = controller.act(observation(z=0.0, vz=-0.05))
    assert info["velocity_error"] == pytest.approx(0.0)
    assert near_ground[0] == pytest.approx(0.5)
    below_ground, info = controller.act(observation(z=-0.1, vz=-0.05))
    assert info["velocity_error"] == pytest.approx(0.0)
    assert below_ground[0] == pytest.approx(0.5, abs=1e-3)


def test_time_to_go_is_ignored(controller: BaselineController) -> None:
    first, _ = controller.act(observation(time_to_go=0.0))
    controller.reset()
    second, _ = controller.act(observation(time_to_go=1.0))
    np.testing.assert_array_equal(first, second)


def test_act_is_deterministic() -> None:
    rng = np.random.default_rng(0)
    sequence = [
        observation(*rng.uniform(-0.5, 0.5, 6) + np.array([0.0, 1.0, 0.0, -0.3, 0.0, 0.0]))
        for _ in range(20)
    ]
    outputs = []
    for _ in range(2):
        controller = BaselineController.from_config(BaselineGains(), EnvConfig())
        outputs.append([controller.act(item)[0] for item in sequence])
    np.testing.assert_array_equal(outputs[0], outputs[1])
    controller.reset()
    np.testing.assert_array_equal([controller.act(item)[0] for item in sequence], outputs[0])


def test_act_rejects_malformed_observation(controller: BaselineController) -> None:
    with pytest.raises(ValueError, match="shape"):
        controller.act(np.zeros(6))
    with pytest.raises(ValueError, match="finite"):
        controller.act(observation(x=float("nan")))


def test_from_config_takes_dt_and_floor_from_the_environment() -> None:
    config = EnvConfig(limits=LimitsConfig(tilt_failure=1.0, x_bound=2.5, soft_tilt=0.5))
    controller = BaselineController.from_config(BaselineGains(), config)
    action, _ = controller.act(observation(theta=1.3))
    assert action[0] == pytest.approx(0.5 / math.cos(1.0))
    controller.act(observation(vz=V_REF_AT_ONE + 0.2))
    assert controller.integral == pytest.approx(0.2 * config.timing.dt)


def test_from_config_rejects_tilt_command_above_soft_limit() -> None:
    gains = BaselineGains(max_tilt_command=0.6)
    with pytest.raises(ValueError, match="soft tilt limit"):
        BaselineController.from_config(gains, EnvConfig())


def test_from_config_rejects_wrong_types() -> None:
    with pytest.raises(TypeError, match="gains"):
        BaselineController.from_config({}, EnvConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="env_config"):
        BaselineController.from_config(BaselineGains(), {})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("gains", None, TypeError),
        ("vehicle", None, TypeError),
        ("reference", None, TypeError),
        ("dt", 0.0, ValueError),
        ("dt", float("nan"), ValueError),
        ("tilt_floor", 0.0, ValueError),
        ("tilt_floor", math.pi / 2.0, ValueError),
    ],
)
def test_constructor_validation(name: str, value: object, error: type[Exception]) -> None:
    arguments: dict[str, Any] = {
        "gains": BaselineGains(),
        "vehicle": VehicleParams(),
        "reference": ReferenceProfile(),
        "dt": 0.05,
        "tilt_floor": 0.8,
    }
    arguments[name] = value
    with pytest.raises(error):
        BaselineController(**arguments)


def test_gain_defaults_are_valid_and_frozen() -> None:
    gains = BaselineGains()
    with pytest.raises(dataclasses.FrozenInstanceError):
        gains.kp_x = 1.0  # type: ignore[misc]


@pytest.mark.parametrize("name", GAIN_NAMES)
@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_gains_reject_negative_or_non_finite(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        BaselineGains(**{name: value})


@pytest.mark.parametrize("value", [0.0, math.pi / 2.0, 2.0])
def test_gains_require_tilt_command_inside_open_interval(value: float) -> None:
    with pytest.raises(ValueError, match="max_tilt_command"):
        BaselineGains(max_tilt_command=value)


@pytest.mark.parametrize("value", ["1", None, True])
def test_gains_reject_non_numbers(value: object) -> None:
    with pytest.raises(TypeError, match="kp_x"):
        BaselineGains(kp_x=value)  # type: ignore[arg-type]


def test_zero_gains_are_allowed() -> None:
    gains = BaselineGains(kp_x=0.0, kd_x=0.0, kp_v=0.0, ki_v=0.0, integral_limit=0.0)
    controller = BaselineController.from_config(gains, EnvConfig())
    action, _ = controller.act(observation(x=1.0, vz=-1.0))
    assert action[0] == pytest.approx(0.5)


def test_loader_builds_gains_from_mapping() -> None:
    gains = baseline_gains_from_config(CONFIG)
    assert gains == BaselineGains()


def test_loader_provenance_is_optional() -> None:
    config = copy.deepcopy(CONFIG)
    del config["provenance"]
    assert baseline_gains_from_config(config) == BaselineGains()


def test_loader_ignores_provenance_content() -> None:
    config = copy.deepcopy(CONFIG)
    config["provenance"] = {"anything": [1, {"nested": "value"}], "date": "2026-12-02"}
    assert baseline_gains_from_config(config) == BaselineGains()


def mutate(path: tuple[str, ...], value: object) -> dict[str, Any]:
    config = copy.deepcopy(CONFIG)
    node = config
    for key in path[:-1]:
        node = node[key]
    if value is KeyError:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return config


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (mutate(("gains",), KeyError), "missing keys"),
        (mutate(("extra",), 1), "unknown keys"),
        (mutate(("gains",), [1.0]), "gains"),
        (mutate(("provenance",), "text"), "provenance"),
        (mutate(("gains", "kp_x"), KeyError), "missing keys"),
        (mutate(("gains", "extra"), 1.0), "unknown keys"),
        (mutate(("gains", "kp_x"), "0.4"), "gains.kp_x"),
        (mutate(("gains", "kp_x"), True), "gains.kp_x"),
        (mutate(("gains", "kp_x"), -1.0), "kp_x"),
        (mutate(("gains", "max_tilt_command"), 2.0), "max_tilt_command"),
        (mutate(("gains", "kd_theta"), float("inf")), "kd_theta"),
    ],
)
def test_loader_rejects_malformed_config(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        baseline_gains_from_config(config)


def test_loader_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError, match="baseline"):
        baseline_gains_from_config([1, 2])  # type: ignore[arg-type]


def test_load_baseline_gains_reads_yaml(tmp_yaml: Callable[..., Path]) -> None:
    path = tmp_yaml(
        """
        baseline:
          gains:
            kp_x: 0.5
            kd_x: 1.1
            max_tilt_command: 0.25
            kp_v: 1.5
            ki_v: 0.3
            integral_limit: 0.4
            kp_theta: 9.0
            kd_theta: 3.5
          provenance:
            method: manual
        """
    )
    assert load_baseline_gains(path) == BaselineGains(0.5, 1.1, 0.25, 1.5, 0.3, 0.4, 9.0, 3.5)


@pytest.mark.parametrize("text", ["other: {}\n", "baseline: 3\n", "baseline: {}\n"])
def test_load_baseline_gains_rejects_bad_files(tmp_yaml: Callable[..., Path], text: str) -> None:
    with pytest.raises(ConfigError):
        load_baseline_gains(tmp_yaml(text))


def test_shipped_gains_load_and_fit_the_default_environment(repo_root: Path) -> None:
    gains = load_baseline_gains(repo_root / "configs" / "controllers" / "baseline.yaml")
    controller = BaselineController.from_config(gains, EnvConfig())
    assert controller.gains == gains
    assert gains.max_tilt_command <= EnvConfig().limits.soft_tilt


def test_shipped_file_starts_with_the_provisional_comment(repo_root: Path) -> None:
    path = repo_root / "configs" / "controllers" / "baseline.yaml"
    with open(path, encoding="utf-8") as handle:
        first_line = handle.readline().rstrip("\n")
    assert first_line == (
        "# Provisional normalized toy gains; tuned in simulation only. "
        "See docs/SPECIFICATION.md §6.1."
    )
