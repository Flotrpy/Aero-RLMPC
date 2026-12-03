from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np
import pytest

from aero_rlmpc.atmosphere import AnomalyLayer, AtmosphereParams
from aero_rlmpc.controllers import (
    BaselineController,
    BaselineGains,
    Controller,
    MPCConfig,
    MPCController,
    MPCSolution,
    QPSolution,
    load_mpc_controller,
)
from aero_rlmpc.controllers.mpc import (
    ACTION_TOLERANCE,
    FALLBACK_BASELINE,
    FALLBACK_NONE,
    FALLBACK_SHIFTED_PLAN,
    STATUS_INVALID_ACTION,
    STATUS_SOLVER_ERROR,
)
from aero_rlmpc.dynamics import VehicleParams, linearize_discrete
from aero_rlmpc.envs import EnvConfig, LimitsConfig, make_env

HORIZON = 5
HOVER = np.array([VehicleParams().hover_throttle, 0.0])
CONFIG = MPCConfig(horizon=HORIZON)


def observation(
    x: float = 0.3,
    z: float = 1.2,
    vx: float = 0.05,
    vz: float = -0.4,
    theta: float = 0.05,
    omega: float = 0.0,
    time_to_go: float = 0.5,
) -> np.ndarray:
    return np.array([x, z, vx, vz, theta, omega, time_to_go])


SEQUENCE = [
    observation(),
    observation(x=0.25, z=1.15, vz=-0.38, theta=0.03),
    observation(x=0.2, z=1.1, vz=-0.36, theta=0.0),
    observation(x=0.16, z=1.05, vz=-0.34, theta=-0.02),
    observation(x=0.12, z=1.0, vz=-0.32, theta=-0.02),
    observation(x=0.1, z=0.95, vz=-0.3, theta=-0.01),
]


@pytest.fixture
def controller() -> MPCController:
    return MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())


def solved(
    horizon: int = HORIZON,
    actions: np.ndarray | None = None,
    status: str = cp.OPTIMAL,
    states: np.ndarray | None = None,
) -> QPSolution:
    return QPSolution(
        status,
        np.zeros((horizon + 1, 6)) if states is None else states,
        np.full((horizon, 2), 0.5) if actions is None else actions,
        1.0,
        np.zeros(horizon + 1),
        np.zeros(horizon + 1),
    )


def force(monkeypatch: pytest.MonkeyPatch, controller: MPCController, outcome: object) -> None:
    def replacement(*args: object, **kwargs: object) -> QPSolution:
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome  # type: ignore[return-value]

    monkeypatch.setattr(controller.problem, "solve", replacement)


def test_is_a_controller(controller: MPCController) -> None:
    assert isinstance(controller, Controller)
    assert controller.config == CONFIG


def test_act_returns_a_boxed_action_and_diagnostics(controller: MPCController) -> None:
    action, info = controller.act(observation())
    assert action.shape == (2,)
    assert action.dtype == np.float64
    assert 0.0 <= action[0] <= 1.0
    assert -1.0 <= action[1] <= 1.0
    assert set(info) == {
        "solve_time",
        "status",
        "fallback",
        "fallback_used",
        "objective",
        "predicted_next_state",
        "tilt_slack",
        "altitude_slack",
    }
    assert info["status"] == cp.OPTIMAL
    assert info["fallback"] == FALLBACK_NONE
    assert info["fallback_used"] is False
    assert info["solve_time"] > 0.0
    assert math.isfinite(info["objective"])
    assert info["predicted_next_state"].shape == (6,)
    assert info["tilt_slack"] == pytest.approx(0.0, abs=1e-6)
    assert info["altitude_slack"] == pytest.approx(0.0, abs=1e-6)


def test_solve_returns_the_full_solution(controller: MPCController) -> None:
    solution = controller.solve(observation())
    assert isinstance(solution, MPCSolution)
    assert solution.states.shape == (HORIZON + 1, 6)
    assert solution.actions.shape == (HORIZON, 2)
    np.testing.assert_allclose(solution.action, solution.actions[0], atol=1e-12)
    np.testing.assert_allclose(solution.states[0], observation()[:6], atol=1e-6)
    assert not solution.fallback_used
    assert controller.plan_length == HORIZON - 1


def test_predicted_next_state_is_the_nominal_one_step_prediction(
    controller: MPCController,
) -> None:
    obs = observation()
    solution = controller.solve(obs)
    model = linearize_discrete(obs[:6], HOVER, VehicleParams(), AtmosphereParams(), 0.05)
    np.testing.assert_allclose(
        solution.predicted_next_state, model.predict(obs[:6], solution.action), atol=1e-6
    )
    np.testing.assert_array_equal(solution.predicted_next_state, solution.states[1])


def test_previous_action_follows_the_applied_action(controller: MPCController) -> None:
    np.testing.assert_array_equal(controller.previous_action, HOVER)
    action, _ = controller.act(observation())
    np.testing.assert_array_equal(controller.previous_action, action)
    controller.previous_action[0] = 9.0
    np.testing.assert_array_equal(controller.previous_action, action)


def test_set_previous_action_replaces_the_linearization_point(controller: MPCController) -> None:
    applied = np.array([0.7, -0.25])
    controller.act(SEQUENCE[0])
    controller.set_previous_action(applied)
    np.testing.assert_array_equal(controller.previous_action, applied)
    controller.set_previous_action([2.0, -3.0])
    np.testing.assert_array_equal(controller.previous_action, [1.0, -1.0])
    controller.set_previous_action(applied)
    follower = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())
    follower.act(SEQUENCE[0])
    follower.set_previous_action(applied)
    plain = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())
    plain.act(SEQUENCE[0])
    steered = controller.act(SEQUENCE[1])[0]
    np.testing.assert_array_equal(steered, follower.act(SEQUENCE[1])[0])
    assert not np.array_equal(steered, plain.act(SEQUENCE[1])[0])


@pytest.mark.parametrize("action", [[0.5], [0.5, np.nan], [[0.5, 0.0]], [np.inf, 0.0]])
def test_set_previous_action_rejects_malformed_actions(
    controller: MPCController, action: list[object]
) -> None:
    before = controller.previous_action
    with pytest.raises(ValueError, match="action"):
        controller.set_previous_action(action)  # type: ignore[arg-type]
    np.testing.assert_array_equal(controller.previous_action, before)


def test_feeding_back_the_solved_action_leaves_standalone_behaviour_unchanged() -> None:
    free = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())
    fed = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())
    for sample in SEQUENCE:
        expected, _ = free.act(sample)
        action, _ = fed.act(sample)
        fed.set_previous_action(action)
        np.testing.assert_array_equal(action, expected)
        np.testing.assert_array_equal(fed.previous_action, free.previous_action)


def test_time_to_go_is_ignored() -> None:
    first = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())
    second = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())
    np.testing.assert_array_equal(
        first.act(observation(time_to_go=0.0))[0], second.act(observation(time_to_go=1.0))[0]
    )


def test_uses_only_the_nominal_model() -> None:
    env = make_env("ood_combined")
    obs, _ = env.reset(options={"episode_seed": 400000})
    assert env.scenario.vehicle != VehicleParams()
    assert env.scenario.atmosphere.layers
    nominal = MPCController.from_config(CONFIG, env.config, BaselineGains())
    reference = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())
    for _ in range(3):
        action, _ = nominal.act(obs)
        np.testing.assert_array_equal(action, reference.act(obs)[0])
        obs, *_ = env.step(action)
    assert nominal.vehicle == VehicleParams()
    assert nominal.atmosphere == AtmosphereParams()
    assert nominal.atmosphere.layers == ()


def test_custom_nominal_model_is_respected() -> None:
    vehicle = VehicleParams(max_thrust=3.0)
    atmosphere = AtmosphereParams(layers=(AnomalyLayer(0.2, 1.0, 0.2),))
    custom = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains(), vehicle, atmosphere)
    default = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())
    assert custom.vehicle == vehicle
    assert custom.atmosphere == atmosphere
    np.testing.assert_array_equal(custom.problem.hover_action, [vehicle.hover_throttle, 0.0])
    assert not np.allclose(custom.act(observation())[0], default.act(observation())[0])


def test_soft_tilt_limit_comes_from_the_environment() -> None:
    env_config = EnvConfig(limits=LimitsConfig(tilt_failure=0.8, x_bound=2.5, soft_tilt=0.4))
    controller = MPCController.from_config(CONFIG, env_config, BaselineGains())
    assert controller.problem.tilt_limit == 0.4


def test_from_config_validates_consistency_and_types() -> None:
    with pytest.raises(ValueError, match="soft tilt limit"):
        MPCController.from_config(CONFIG, EnvConfig(), BaselineGains(max_tilt_command=0.6))
    with pytest.raises(TypeError, match="mpc_config"):
        MPCController.from_config({}, EnvConfig(), BaselineGains())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="env_config"):
        MPCController.from_config(CONFIG, {}, BaselineGains())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="gains"):
        MPCController.from_config(CONFIG, EnvConfig(), {})  # type: ignore[arg-type]


def test_constructor_requires_a_baseline_controller() -> None:
    with pytest.raises(TypeError, match="baseline"):
        MPCController(
            CONFIG,
            VehicleParams(),
            AtmosphereParams(),
            EnvConfig().reference,
            0.05,
            0.5,
            None,  # type: ignore[arg-type]
        )


def test_act_is_deterministic() -> None:
    outputs = []
    for _ in range(2):
        controller = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())
        outputs.append([controller.act(item)[0] for item in SEQUENCE])
    np.testing.assert_array_equal(outputs[0], outputs[1])
    controller.reset()
    np.testing.assert_array_equal([controller.act(item)[0] for item in SEQUENCE], outputs[0])


def test_act_rejects_malformed_observation(controller: MPCController) -> None:
    with pytest.raises(ValueError, match="shape"):
        controller.act(np.zeros(6))
    with pytest.raises(ValueError, match="finite"):
        controller.solve(observation(x=float("nan")))


def test_reset_clears_the_plan_previous_action_and_baseline(controller: MPCController) -> None:
    fresh = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())
    expected, _ = fresh.act(observation())
    for item in SEQUENCE:
        controller.act(item)
    assert controller.plan_length > 0
    assert controller.baseline.integral != 0.0
    controller.reset(seed=3)
    assert controller.plan_length == 0
    np.testing.assert_array_equal(controller.previous_action, HOVER)
    assert controller.baseline.integral == 0.0
    np.testing.assert_array_equal(controller.act(observation())[0], expected)


def test_solver_error_uses_the_shifted_plan_then_the_baseline(
    monkeypatch: pytest.MonkeyPatch, controller: MPCController
) -> None:
    standalone = BaselineController.from_config(BaselineGains(), EnvConfig())
    first = controller.solve(SEQUENCE[0])
    standalone.act(SEQUENCE[0])
    planned = first.actions[1:]
    force(monkeypatch, controller, cp.SolverError("boom"))
    for index in range(1, HORIZON):
        solution = controller.solve(SEQUENCE[index])
        expected_baseline, _ = standalone.act(SEQUENCE[index])
        assert solution.fallback == FALLBACK_SHIFTED_PLAN
        assert solution.status == STATUS_SOLVER_ERROR
        assert solution.fallback_used
        np.testing.assert_allclose(solution.action, planned[index - 1], atol=1e-12)
        np.testing.assert_array_equal(controller.previous_action, solution.action)
        assert controller.plan_length == HORIZON - 1 - index
        assert np.all(np.isnan(solution.states)) and np.all(np.isnan(solution.actions))
        assert math.isnan(solution.objective)
        assert math.isnan(solution.tilt_slack) and math.isnan(solution.altitude_slack)
        assert solution.solve_time > 0.0
        assert solution.states.shape == (HORIZON + 1, 6)
        assert expected_baseline.shape == (2,)
    solution = controller.solve(SEQUENCE[HORIZON])
    expected_baseline, _ = standalone.act(SEQUENCE[HORIZON])
    assert solution.fallback == FALLBACK_BASELINE
    np.testing.assert_array_equal(solution.action, expected_baseline)
    assert controller.baseline.integral == standalone.integral


def test_baseline_fallback_without_any_plan(
    monkeypatch: pytest.MonkeyPatch, controller: MPCController
) -> None:
    standalone = BaselineController.from_config(BaselineGains(), EnvConfig())
    force(monkeypatch, controller, ArithmeticError("overflow"))
    action, info = controller.act(SEQUENCE[0])
    np.testing.assert_array_equal(action, standalone.act(SEQUENCE[0])[0])
    assert info["fallback"] == FALLBACK_BASELINE
    assert info["fallback_used"] is True
    assert info["status"] == STATUS_SOLVER_ERROR
    obs = SEQUENCE[0]
    model = linearize_discrete(obs[:6], HOVER, VehicleParams(), AtmosphereParams(), 0.05)
    np.testing.assert_allclose(info["predicted_next_state"], model.predict(obs[:6], action))


def test_value_errors_from_the_solver_are_treated_as_failures(
    monkeypatch: pytest.MonkeyPatch, controller: MPCController
) -> None:
    force(monkeypatch, controller, ValueError("bad parameter"))
    assert controller.solve(SEQUENCE[0]).status == STATUS_SOLVER_ERROR


@pytest.mark.parametrize("status", [cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE, "user_limit"])
def test_non_optimal_status_triggers_the_fallback(
    monkeypatch: pytest.MonkeyPatch, controller: MPCController, status: str
) -> None:
    controller.solve(SEQUENCE[0])
    force(monkeypatch, controller, solved(status=status))
    solution = controller.solve(SEQUENCE[1])
    assert solution.status == status
    assert solution.fallback == FALLBACK_SHIFTED_PLAN


def test_optimal_inaccurate_is_accepted(
    monkeypatch: pytest.MonkeyPatch, controller: MPCController
) -> None:
    force(monkeypatch, controller, solved(status=cp.OPTIMAL_INACCURATE))
    solution = controller.solve(SEQUENCE[0])
    assert solution.status == cp.OPTIMAL_INACCURATE
    assert solution.fallback == FALLBACK_NONE
    np.testing.assert_array_equal(solution.action, [0.5, 0.5])


@pytest.mark.parametrize(
    "bad",
    [
        np.array([float("nan"), 0.0]),
        np.array([float("inf"), 0.0]),
        np.array([1.0 + 10 * ACTION_TOLERANCE, 0.0]),
        np.array([-10 * ACTION_TOLERANCE, 0.0]),
        np.array([0.5, 1.0 + 10 * ACTION_TOLERANCE]),
        np.array([0.5, -1.0 - 10 * ACTION_TOLERANCE]),
    ],
)
def test_invalid_first_action_triggers_the_fallback(
    monkeypatch: pytest.MonkeyPatch, controller: MPCController, bad: np.ndarray
) -> None:
    actions = np.full((HORIZON, 2), 0.2)
    actions[0] = bad
    force(monkeypatch, controller, solved(actions=actions))
    solution = controller.solve(SEQUENCE[0])
    assert solution.status == STATUS_INVALID_ACTION
    assert solution.fallback == FALLBACK_BASELINE
    assert np.all(np.isfinite(solution.action))
    assert controller.plan_length == 0


def test_invalid_later_action_or_state_also_triggers_the_fallback(
    monkeypatch: pytest.MonkeyPatch, controller: MPCController
) -> None:
    actions = np.full((HORIZON, 2), 0.2)
    actions[-1, 0] = 2.0
    force(monkeypatch, controller, solved(actions=actions))
    assert controller.solve(SEQUENCE[0]).status == STATUS_INVALID_ACTION
    states = np.zeros((HORIZON + 1, 6))
    states[2, 1] = float("nan")
    force(monkeypatch, controller, solved(states=states))
    assert controller.solve(SEQUENCE[1]).status == STATUS_INVALID_ACTION


def test_actions_within_the_tolerance_are_accepted_and_clipped(
    monkeypatch: pytest.MonkeyPatch, controller: MPCController
) -> None:
    actions = np.full((HORIZON, 2), 0.2)
    actions[0] = [1.0 + 0.5 * ACTION_TOLERANCE, -1.0 - 0.5 * ACTION_TOLERANCE]
    actions[1] = [-0.5 * ACTION_TOLERANCE, 1.0 + 0.5 * ACTION_TOLERANCE]
    force(monkeypatch, controller, solved(actions=actions))
    solution = controller.solve(SEQUENCE[0])
    assert solution.fallback == FALLBACK_NONE
    np.testing.assert_array_equal(solution.action, [1.0, -1.0])
    force(monkeypatch, controller, cp.SolverError("boom"))
    np.testing.assert_array_equal(controller.solve(SEQUENCE[1]).action, [0.0, 1.0])


def test_a_successful_solve_refreshes_the_plan_after_a_fallback(
    monkeypatch: pytest.MonkeyPatch, controller: MPCController
) -> None:
    controller.solve(SEQUENCE[0])
    with monkeypatch.context() as patch:
        force(patch, controller, cp.SolverError("boom"))
        assert controller.solve(SEQUENCE[1]).fallback == FALLBACK_SHIFTED_PLAN
        assert controller.plan_length == HORIZON - 2
    solution = controller.solve(SEQUENCE[2])
    assert solution.fallback == FALLBACK_NONE
    assert controller.plan_length == HORIZON - 1


def test_default_nominal_model_matches_a_hand_built_controller() -> None:
    explicit = MPCController(
        CONFIG,
        VehicleParams(),
        AtmosphereParams(),
        EnvConfig().reference,
        0.05,
        EnvConfig().limits.soft_tilt,
        BaselineController.from_config(BaselineGains(), EnvConfig()),
    )
    implicit = MPCController.from_config(CONFIG, EnvConfig(), BaselineGains())
    np.testing.assert_array_equal(explicit.act(observation())[0], implicit.act(observation())[0])


def test_load_mpc_controller_reads_the_shipped_configs(repo_root: Path) -> None:
    controller = load_mpc_controller()
    explicit = load_mpc_controller(repo_root / "configs")
    assert controller.config.horizon == 20
    assert controller.vehicle == VehicleParams()
    assert controller.atmosphere == AtmosphereParams()
    action, info = controller.act(observation())
    assert info["fallback"] == FALLBACK_NONE
    np.testing.assert_array_equal(action, explicit.act(observation())[0])


def test_load_mpc_controller_follows_the_config_directory(repo_root: Path, tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    for name in ("controllers/mpc.yaml", "controllers/baseline.yaml"):
        target = config_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            (repo_root / "configs" / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    for name in ("default.yaml", "vehicle.yaml", "atmosphere.yaml"):
        target = config_dir / "env" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        text = (repo_root / "configs" / "env" / name).read_text(encoding="utf-8")
        if name == "vehicle.yaml":
            text = text.replace("max_thrust: 2.0", "max_thrust: 2.5")
        target.write_text(text, encoding="utf-8")
    controller = load_mpc_controller(config_dir)
    assert controller.vehicle == dataclasses.replace(VehicleParams(), max_thrust=2.5)


def test_solution_dataclass_reports_fallback_usage() -> None:
    base: dict[str, Any] = {
        "action": np.zeros(2),
        "status": cp.OPTIMAL,
        "fallback": FALLBACK_NONE,
        "states": np.zeros((2, 6)),
        "actions": np.zeros((1, 2)),
        "objective": 0.0,
        "solve_time": 0.0,
        "predicted_next_state": np.zeros(6),
        "tilt_slack": 0.0,
        "altitude_slack": 0.0,
    }
    assert not MPCSolution(**base).fallback_used
    assert MPCSolution(**{**base, "fallback": FALLBACK_BASELINE}).fallback_used
