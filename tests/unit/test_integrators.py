from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.atmosphere import AnomalyLayer, AtmosphereParams
from aero_rlmpc.dynamics import (
    OMEGA,
    STATE_DIM,
    THETA,
    VX,
    VZ,
    VehicleParams,
    X,
    Z,
    rk4_step,
    simulate_step,
)

FAST = settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])

PARAMS = VehicleParams()
NOMINAL = AtmosphereParams()
LAYERED = AtmosphereParams(
    surface_density=1.2,
    scale_height=0.9,
    layers=(AnomalyLayer(0.3, 1.0, 0.2), AnomalyLayer(-0.2, 0.4, 0.15)),
)
FREE_FALL = VehicleParams(drag_coefficient=0.0, angular_damping=0.0)
DT = 0.05


def state_of(**fields: float) -> NDArray[np.float64]:
    state = np.zeros(STATE_DIM)
    for name, value in fields.items():
        state[{"x": X, "z": Z, "vx": VX, "vz": VZ, "theta": THETA, "omega": OMEGA}[name]] = value
    return state


def test_rk4_matches_taylor_polynomial_for_linear_ode() -> None:
    lam, h = -1.3, 0.2
    z = lam * h
    result = rk4_step(lambda y: lam * y, [2.0], h)
    assert result[0] == pytest.approx(2.0 * (1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24), rel=1e-14)


@pytest.mark.parametrize("lam", [-2.0, 0.5, 1.0])
def test_rk4_approximates_exponential_within_truncation(lam: float) -> None:
    h = 0.01
    result = rk4_step(lambda y: lam * y, [1.0], h)
    assert abs(result[0] - math.exp(lam * h)) < (abs(lam) * h) ** 5 / 100


def test_rk4_integrates_linear_system_over_many_steps() -> None:
    rotation = np.array([[0.0, 1.0], [-1.0, 0.0]])
    y = np.array([1.0, 0.0])
    for _ in range(200):
        y = rk4_step(lambda s: rotation @ s, y, 0.01)
    assert np.allclose(y, [math.cos(2.0), -math.sin(2.0)], atol=1e-10)


def test_rk4_does_not_mutate_state() -> None:
    state = np.array([1.0, 2.0])
    rk4_step(lambda y: -y, state, 0.1)
    assert np.array_equal(state, [1.0, 2.0])


def test_rk4_is_exact_for_polynomial_in_time() -> None:
    def f(y: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([1.0, y[0], y[1], y[2]])

    result = rk4_step(f, [0.0, 0.0, 0.0, 0.0], 0.7)
    assert np.allclose(result, [0.7, 0.7**2 / 2, 0.7**3 / 6, 0.7**4 / 24], rtol=1e-14)


def test_empirical_order_is_four_on_full_model() -> None:
    state = [0.2, 1.5, 0.3, -0.5, 0.25, 0.1]
    action = [0.7, 0.3]

    def wind_fn(z: float) -> tuple[float, float]:
        return 0.1 * math.sin(2.0 * z), 0.05 * z

    def run(substeps: int) -> NDArray[np.float64]:
        return simulate_step(state, action, PARAMS, LAYERED, 0.8, substeps, wind_fn)

    reference = run(512)
    errors = [float(np.linalg.norm(run(n) - reference)) for n in (4, 8, 16)]
    for coarse, fine in itertools.pairwise(errors):
        order = math.log2(coarse / fine)
        assert 3.7 < order < 4.3


def test_free_fall_matches_analytic_trajectory() -> None:
    initial = state_of(x=0.3, z=2.0, vx=0.1, vz=-0.5, theta=0.2, omega=0.4)
    state = initial
    for _ in range(20):
        state = simulate_step(state, [0.0, 0.0], FREE_FALL, LAYERED, DT)
    t = 20 * DT
    expected = np.array(
        [
            0.3 + 0.1 * t,
            2.0 - 0.5 * t - 0.5 * t**2,
            0.1,
            -0.5 - t,
            0.2 + 0.4 * t,
            0.4,
        ]
    )
    assert np.allclose(state, expected, atol=1e-12, rtol=0.0)


def test_free_fall_with_scaled_gravity() -> None:
    params = VehicleParams(drag_coefficient=0.0, gravity=1.7)
    state = simulate_step(state_of(z=1.0), [0.0, 0.0], params, NOMINAL, 0.4, substeps=3)
    assert state[Z] == pytest.approx(1.0 - 0.5 * 1.7 * 0.4**2, abs=1e-14)
    assert state[VZ] == pytest.approx(-1.7 * 0.4, abs=1e-14)


def test_mechanical_energy_is_conserved_without_forces() -> None:
    def energy(s: NDArray[np.float64]) -> float:
        kinetic = 0.5 * PARAMS.mass * (s[VX] ** 2 + s[VZ] ** 2)
        rotational = 0.5 * PARAMS.inertia * s[OMEGA] ** 2
        return float(kinetic + PARAMS.mass * PARAMS.gravity * s[Z] + rotational)

    state = state_of(x=0.1, z=2.0, vx=0.3, vz=0.4, theta=0.1, omega=0.7)
    initial = energy(state)
    for _ in range(40):
        state = simulate_step(state, [0.0, 0.0], FREE_FALL, LAYERED, DT)
        assert energy(state) == pytest.approx(initial, abs=1e-12)


def test_hover_is_held_at_equilibrium() -> None:
    state = state_of(z=1.0)
    hover = [PARAMS.hover_throttle, 0.0]
    for atmosphere in (NOMINAL, LAYERED):
        result = state
        for _ in range(100):
            result = simulate_step(result, hover, PARAMS, atmosphere, DT)
        assert np.allclose(result, state, atol=1e-13)


def test_drag_dissipates_kinetic_energy() -> None:
    hover = [PARAMS.hover_throttle, 0.0]
    state = state_of(z=1.0, vx=0.8)
    result = simulate_step(state, hover, PARAMS, NOMINAL, 0.5)
    assert 0.0 < result[VX] < 0.8


def test_action_is_clipped_before_integration() -> None:
    state = state_of(z=1.0, theta=0.1)
    clipped = simulate_step(state, [1.0, 1.0], PARAMS, NOMINAL, DT)
    saturated = simulate_step(state, [4.0, 9.0], PARAMS, NOMINAL, DT)
    assert np.array_equal(clipped, saturated)


def test_action_is_held_constant_over_the_period() -> None:
    state = state_of(z=1.0)
    one = simulate_step(state, [1.0, 0.5], PARAMS, NOMINAL, DT, substeps=1)
    many = simulate_step(state, [1.0, 0.5], PARAMS, NOMINAL, DT, substeps=8)
    assert np.allclose(one, many, atol=1e-9)


def test_zero_wind_function_equals_no_wind() -> None:
    state = state_of(z=1.0, vx=0.3, vz=-0.4, theta=0.1)
    plain = simulate_step(state, [0.6, 0.1], PARAMS, LAYERED, DT)
    zero = simulate_step(state, [0.6, 0.1], PARAMS, LAYERED, DT, wind_fn=lambda z: (0.0, 0.0))
    assert np.array_equal(plain, zero)


def test_constant_wind_function_differs_from_no_wind() -> None:
    state = state_of(z=1.0, vx=0.3)
    plain = simulate_step(state, [0.6, 0.0], PARAMS, NOMINAL, DT)
    windy = simulate_step(state, [0.6, 0.0], PARAMS, NOMINAL, DT, wind_fn=lambda z: (0.3, 0.0))
    assert windy[VX] > plain[VX]


def test_wind_function_is_evaluated_at_every_stage_with_current_altitude() -> None:
    calls: list[float] = []

    def wind_fn(z: float) -> tuple[float, float]:
        calls.append(z)
        return 0.0, 0.0

    simulate_step(state_of(z=1.0, vz=-0.5), [0.5, 0.0], PARAMS, NOMINAL, DT, 3, wind_fn)
    assert len(calls) == 12
    assert calls[0] == 1.0
    assert all(isinstance(z, float) for z in calls)
    assert len(set(calls)) > 3


def test_altitude_dependent_wind_differs_from_constant_wind() -> None:
    state = state_of(z=1.0, vz=-1.0)
    shear = simulate_step(state, [0.5, 0.0], PARAMS, NOMINAL, 0.5, wind_fn=lambda z: (z, 0.0))
    constant = simulate_step(state, [0.5, 0.0], PARAMS, NOMINAL, 0.5, wind_fn=lambda z: (1.0, 0.0))
    assert shear[VX] != pytest.approx(constant[VX], abs=1e-6)


@pytest.mark.parametrize("bad", [0.0, -0.05, math.nan, math.inf])
def test_rejects_invalid_dt(bad: float) -> None:
    with pytest.raises(ValueError, match="dt"):
        simulate_step(state_of(), [0.5, 0.0], PARAMS, NOMINAL, bad)


@pytest.mark.parametrize("bad", [True, "0.05", None])
def test_rejects_non_numeric_dt(bad: object) -> None:
    with pytest.raises(TypeError):
        simulate_step(state_of(), [0.5, 0.0], PARAMS, NOMINAL, bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0, -1])
def test_rejects_non_positive_substeps(bad: int) -> None:
    with pytest.raises(ValueError, match="substeps"):
        simulate_step(state_of(), [0.5, 0.0], PARAMS, NOMINAL, DT, substeps=bad)


@pytest.mark.parametrize("bad", [1.5, True, "4", None])
def test_rejects_non_integer_substeps(bad: Any) -> None:
    with pytest.raises(TypeError, match="substeps"):
        simulate_step(state_of(), [0.5, 0.0], PARAMS, NOMINAL, DT, substeps=bad)


def test_accepts_numpy_integer_substeps() -> None:
    expected = simulate_step(state_of(z=1.0), [0.5, 0.0], PARAMS, NOMINAL, DT, substeps=4)
    result = simulate_step(state_of(z=1.0), [0.5, 0.0], PARAMS, NOMINAL, DT, substeps=np.int64(4))
    assert np.array_equal(result, expected)


@pytest.mark.parametrize(
    ("state", "action"),
    [
        (np.zeros(5), [0.5, 0.0]),
        (np.full(6, np.nan), [0.5, 0.0]),
        (np.zeros(6), [0.5]),
        (np.zeros(6), [np.nan, 0.0]),
    ],
)
def test_rejects_invalid_state_or_action(state: ArrayLike, action: ArrayLike) -> None:
    with pytest.raises(ValueError):
        simulate_step(state, action, PARAMS, NOMINAL, DT)


def test_rejects_invalid_wind_function_output() -> None:
    with pytest.raises(ValueError):
        simulate_step(state_of(), [0.5, 0.0], PARAMS, NOMINAL, DT, wind_fn=lambda z: (math.nan, 0))


def test_simulation_is_deterministic_and_pure() -> None:
    state = state_of(x=0.1, z=1.5, vx=0.2, vz=-0.4, theta=0.1, omega=0.05)
    snapshot = state.copy()
    first = simulate_step(state, [0.7, -0.2], PARAMS, LAYERED, DT)
    second = simulate_step(state, [0.7, -0.2], PARAMS, LAYERED, DT)
    assert np.array_equal(first, second)
    assert np.array_equal(state, snapshot)
    assert first is not state


@FAST
@given(
    st.lists(st.floats(-3.0, 3.0), min_size=STATE_DIM, max_size=STATE_DIM),
    st.floats(-2.0, 2.0),
    st.floats(-2.0, 2.0),
)
def test_step_stays_finite_for_valid_inputs(state: list[float], u_t: float, u_tau: float) -> None:
    result = simulate_step(state, [u_t, u_tau], PARAMS, LAYERED, DT)
    assert result.shape == (STATE_DIM,)
    assert np.all(np.isfinite(result))
