from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.linalg import expm

from aero_rlmpc.atmosphere import AnomalyLayer, AtmosphereParams
from aero_rlmpc.dynamics import (
    ACTION_DIM,
    OMEGA,
    STATE_DIM,
    THETA,
    VZ,
    DiscreteAffineModel,
    VehicleParams,
    X,
    action_to_controls,
    continuous_jacobians,
    dynamics,
    linearize_discrete,
    rk4_step,
    simulate_step,
)

FAST = settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])

PARAMS = VehicleParams()
NO_DRAG = VehicleParams(drag_coefficient=0.0)
NOMINAL = AtmosphereParams()
LAYERED = AtmosphereParams(
    surface_density=1.2,
    scale_height=0.9,
    layers=(AnomalyLayer(0.3, 1.0, 0.2), AnomalyLayer(-0.2, 0.4, 0.15)),
)
DT = 0.05
STATE = np.array([0.1, 1.0, 0.2, -0.4, 0.15, 0.05])
ACTION = np.array([0.6, 0.2])


def make_model(**overrides: object) -> DiscreteAffineModel:
    fields: dict[str, object] = {
        "A": np.eye(STATE_DIM),
        "B": np.ones((STATE_DIM, ACTION_DIM)),
        "c": np.zeros(STATE_DIM),
        "dt": DT,
    }
    fields.update(overrides)
    return DiscreteAffineModel(**fields)  # type: ignore[arg-type]


def test_model_arrays_are_read_only_copies() -> None:
    a = np.eye(STATE_DIM)
    b = np.ones((STATE_DIM, ACTION_DIM))
    c = np.zeros(STATE_DIM)
    model = DiscreteAffineModel(A=a, B=b, c=c, dt=DT)
    a[0, 0] = 5.0
    b[0, 0] = 5.0
    c[0] = 5.0
    assert model.A[0, 0] == 1.0
    assert model.B[0, 0] == 1.0
    assert model.c[0] == 0.0
    for array in (model.A, model.B, model.c):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[...] = 0.0


def test_model_is_frozen() -> None:
    with pytest.raises(AttributeError):
        make_model().dt = 1.0  # type: ignore[misc]


def test_model_predict_is_affine() -> None:
    a = np.arange(36.0).reshape(6, 6) / 10.0
    b = np.arange(12.0).reshape(6, 2) / 5.0
    c = np.linspace(-1.0, 1.0, 6)
    model = DiscreteAffineModel(A=a, B=b, c=c, dt=DT)
    state = np.array([1.0, -2.0, 0.5, 0.0, 3.0, -1.0])
    action = np.array([0.4, -0.7])
    assert np.allclose(model.predict(state, action), a @ state + b @ action + c)
    assert np.allclose(model.predict(np.zeros(6), np.zeros(2)), c)


@pytest.mark.parametrize(
    "overrides",
    [
        {"A": np.eye(5)},
        {"B": np.ones((2, 6))},
        {"c": np.zeros((6, 1))},
        {"A": np.full((6, 6), np.nan)},
        {"B": np.full((6, 2), np.inf)},
        {"c": np.full(6, np.nan)},
        {"dt": 0.0},
        {"dt": -0.05},
        {"dt": math.nan},
    ],
)
def test_model_rejects_invalid_fields(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        make_model(**overrides)


def test_model_rejects_non_numeric_dt() -> None:
    with pytest.raises(TypeError):
        make_model(dt="0.05")


@pytest.mark.parametrize(
    ("state", "action"),
    [
        (np.zeros(5), np.zeros(2)),
        (np.zeros(6), np.zeros(3)),
        (np.zeros(6), np.array([np.nan, 0.0])),
        (np.full(6, np.inf), np.zeros(2)),
    ],
)
def test_predict_rejects_invalid_inputs(
    state: NDArray[np.float64], action: NDArray[np.float64]
) -> None:
    with pytest.raises(ValueError):
        make_model().predict(state, action)


def test_predict_at_linearization_point_matches_simulation_to_third_order() -> None:
    errors = []
    for dt in (0.2, 0.1, 0.05):
        model = linearize_discrete(STATE, ACTION, PARAMS, LAYERED, dt)
        truth = simulate_step(STATE, ACTION, PARAMS, LAYERED, dt, substeps=64)
        errors.append(float(np.linalg.norm(model.predict(STATE, ACTION) - truth)))
    for coarse, fine in itertools.pairwise(errors):
        assert coarse / fine > 2.0**2.5
    assert errors[-1] < 1e-6
    assert all(error < 10.0 * dt**2 for error, dt in zip(errors, (0.2, 0.1, 0.05), strict=True))


def test_nominal_step_error_is_small() -> None:
    model = linearize_discrete(STATE, ACTION, PARAMS, LAYERED, DT)
    truth = simulate_step(STATE, ACTION, PARAMS, LAYERED, DT)
    assert np.allclose(model.predict(STATE, ACTION), truth, atol=1e-6)


def test_hover_equilibrium_is_reproduced() -> None:
    state = np.array([0.2, 1.0, 0.0, 0.0, 0.0, 0.0])
    action = np.array([PARAMS.hover_throttle, 0.0])
    model = linearize_discrete(state, action, PARAMS, LAYERED, DT)
    assert np.allclose(model.predict(state, action), state, atol=1e-14)


def test_hover_affine_term_cancels_gravity_of_the_input_term() -> None:
    state = np.array([0.2, 1.0, 0.0, 0.0, 0.0, 0.0])
    action = np.array([PARAMS.hover_throttle, 0.0])
    model = linearize_discrete(state, action, PARAMS, NOMINAL, DT)
    g = PARAMS.gravity
    assert np.allclose(model.c, [0.0, -0.5 * g * DT**2, 0.0, -g * DT, 0.0, 0.0], atol=1e-14)


def test_hover_model_is_unperturbed_by_density_profile() -> None:
    state = np.array([0.0, 0.8, 0.0, 0.0, 0.0, 0.0])
    action = np.array([PARAMS.hover_throttle, 0.0])
    for atmosphere in (NOMINAL, LAYERED):
        model = linearize_discrete(state, action, PARAMS, atmosphere, DT)
        assert np.allclose(model.A, linearize_discrete(state, action, PARAMS, NOMINAL, DT).A)


def test_discrete_a_is_matrix_exponential_for_linear_dynamics() -> None:
    state = np.array([0.3, 1.2, 0.1, -0.2, 0.0, 0.0])
    action = np.array([0.5, 0.0])
    model = linearize_discrete(state, action, NO_DRAG, NOMINAL, DT)
    a_c, _ = continuous_jacobians(state, action_to_controls(action, NO_DRAG), NO_DRAG, NOMINAL)
    assert np.allclose(model.A, expm(a_c * DT), atol=1e-14)


def test_discrete_model_matches_fine_rk4_of_the_linear_system() -> None:
    state = np.array([0.3, 1.2, 0.1, -0.2, 0.0, 0.1])
    action = np.array([0.5, 0.1])
    model = linearize_discrete(state, action, NO_DRAG, NOMINAL, DT)
    controls = action_to_controls(action, NO_DRAG)
    a_c, b_phys = continuous_jacobians(state, controls, NO_DRAG, NOMINAL)
    b_c = b_phys * np.array([NO_DRAG.max_thrust, NO_DRAG.max_torque])
    offset = dynamics(state, controls, NO_DRAG, NOMINAL) - a_c @ state - b_c @ action
    rng = np.random.default_rng(1)
    for _ in range(5):
        start = state + 0.2 * rng.standard_normal(STATE_DIM)
        trial = np.clip(action + 0.2 * rng.standard_normal(ACTION_DIM), 0.0, 1.0)
        y = start
        for _ in range(200):
            y = rk4_step(lambda s, u=trial: a_c @ s + b_c @ u + offset, y, DT / 200)
        assert np.allclose(model.predict(start, trial), y, atol=1e-13)


def test_local_accuracy_improves_quadratically_with_perturbation_size() -> None:
    errors = []
    direction = np.array([0.5, -0.3, 0.8, 0.4, -0.6, 0.2])
    for scale in (0.04, 0.02, 0.01):
        model = linearize_discrete(STATE, ACTION, PARAMS, LAYERED, DT)
        start = STATE + scale * direction
        errors.append(
            float(
                np.linalg.norm(
                    model.predict(start, ACTION) - simulate_step(start, ACTION, PARAMS, LAYERED, DT)
                )
            )
        )
    for coarse, fine in itertools.pairwise(errors):
        assert 3.0 < coarse / fine < 5.0


def test_input_matrix_is_with_respect_to_normalized_action() -> None:
    state = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    action = np.array([0.5, 0.0])
    base = linearize_discrete(state, action, NO_DRAG, NOMINAL, 1e-3)
    scaled_params = VehicleParams(drag_coefficient=0.0, max_thrust=3.0, max_torque=0.25)
    scaled = linearize_discrete(state, action, scaled_params, NOMINAL, 1e-3)
    assert scaled.B[VZ, 0] / base.B[VZ, 0] == pytest.approx(3.0 / 2.0, rel=1e-3)
    assert scaled.B[OMEGA, 1] / base.B[OMEGA, 1] == pytest.approx(0.25 / 0.5, rel=1e-3)
    assert base.B[VZ, 0] == pytest.approx(NO_DRAG.max_thrust / NO_DRAG.mass * 1e-3, rel=1e-3)
    assert base.B[OMEGA, 1] == pytest.approx(NO_DRAG.max_torque / NO_DRAG.inertia * 1e-3, rel=1e-3)


def test_input_matrix_matches_response_to_normalized_action_changes() -> None:
    dt = 1e-3
    model = linearize_discrete(STATE, ACTION, PARAMS, LAYERED, dt)
    delta = 1e-3
    for index in range(ACTION_DIM):
        step = np.zeros(ACTION_DIM)
        step[index] = delta
        plus = simulate_step(STATE, ACTION + step, PARAMS, LAYERED, dt)
        minus = simulate_step(STATE, ACTION - step, PARAMS, LAYERED, dt)
        assert np.allclose(model.B[:, index], (plus - minus) / (2.0 * delta), rtol=5e-3, atol=1e-10)


def test_action_is_clipped_before_linearizing() -> None:
    saturated = linearize_discrete(STATE, [1.7, -3.0], PARAMS, LAYERED, DT)
    boxed = linearize_discrete(STATE, [1.0, -1.0], PARAMS, LAYERED, DT)
    assert np.array_equal(saturated.A, boxed.A)
    assert np.array_equal(saturated.B, boxed.B)
    assert np.array_equal(saturated.c, boxed.c)


def test_wind_is_used_for_the_linearization() -> None:
    wind = np.array([0.15, -0.1])
    windy = linearize_discrete(STATE, ACTION, PARAMS, LAYERED, DT, wind)
    calm = linearize_discrete(STATE, ACTION, PARAMS, LAYERED, DT)
    assert not np.allclose(windy.A, calm.A)
    truth = simulate_step(STATE, ACTION, PARAMS, LAYERED, DT, wind_fn=lambda z: wind)
    assert np.allclose(windy.predict(STATE, ACTION), truth, atol=1e-6)


def test_defaults_to_zero_wind() -> None:
    explicit = linearize_discrete(STATE, ACTION, PARAMS, LAYERED, DT, (0.0, 0.0))
    default = linearize_discrete(STATE, ACTION, PARAMS, LAYERED, DT)
    assert np.array_equal(explicit.A, default.A)
    assert default.dt == DT


def test_linearization_is_deterministic_and_pure() -> None:
    state = STATE.copy()
    action = ACTION.copy()
    first = linearize_discrete(state, action, PARAMS, LAYERED, DT)
    second = linearize_discrete(state, action, PARAMS, LAYERED, DT)
    assert np.array_equal(first.A, second.A)
    assert np.array_equal(first.B, second.B)
    assert np.array_equal(first.c, second.c)
    assert np.array_equal(state, STATE)
    assert np.array_equal(action, ACTION)


@pytest.mark.parametrize("bad", [0.0, -0.05, math.nan, math.inf])
def test_linearize_rejects_invalid_dt(bad: float) -> None:
    with pytest.raises(ValueError, match="dt"):
        linearize_discrete(STATE, ACTION, PARAMS, NOMINAL, bad)


def test_linearize_rejects_non_numeric_dt() -> None:
    with pytest.raises(TypeError):
        linearize_discrete(STATE, ACTION, PARAMS, NOMINAL, "0.05")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("state", "action"),
    [
        (np.zeros(5), [0.5, 0.0]),
        (np.full(6, np.nan), [0.5, 0.0]),
        (np.zeros(6), [0.5]),
        (np.zeros(6), [math.inf, 0.0]),
    ],
)
def test_linearize_rejects_invalid_inputs(state: NDArray[np.float64], action: list[float]) -> None:
    with pytest.raises(ValueError):
        linearize_discrete(state, action, PARAMS, NOMINAL, DT)


@FAST
@given(
    st.lists(st.floats(-3.0, 3.0), min_size=STATE_DIM, max_size=STATE_DIM),
    st.floats(-2.0, 2.0),
    st.floats(-2.0, 2.0),
)
def test_linearization_is_finite(state: list[float], u_t: float, u_tau: float) -> None:
    model = linearize_discrete(state, [u_t, u_tau], PARAMS, LAYERED, DT)
    assert np.all(np.isfinite(model.A))
    assert np.all(np.isfinite(model.B))
    assert np.all(np.isfinite(model.c))
    assert np.all(np.isfinite(model.predict(state, [u_t, u_tau])))
    assert model.A[X, X] == 1.0
    assert model.A[THETA, THETA] == 1.0
