from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from aero_rlmpc.atmosphere import AnomalyLayer, AtmosphereParams, density
from aero_rlmpc.dynamics import (
    ACTION_DIM,
    OMEGA,
    STATE_DIM,
    THETA,
    VX,
    VZ,
    VehicleParams,
    X,
    Z,
    action_to_controls,
    clip_action,
    continuous_jacobians,
    dynamics,
)

FAST = settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])

PARAMS = VehicleParams()
NOMINAL = AtmosphereParams()
LAYERED = AtmosphereParams(
    surface_density=1.2,
    scale_height=0.9,
    layers=(AnomalyLayer(0.3, 1.0, 0.2), AnomalyLayer(-0.2, 0.4, 0.15)),
)
ATMOSPHERES = [NOMINAL, LAYERED, AtmosphereParams(surface_density=0.7, scale_height=1.3)]
NO_DRAG = VehicleParams(drag_coefficient=0.0)

finite = st.floats(min_value=-3.0, max_value=3.0)


def state_of(**fields: float) -> NDArray[np.float64]:
    state = np.zeros(STATE_DIM)
    for name, value in fields.items():
        state[{"x": X, "z": Z, "vx": VX, "vz": VZ, "theta": THETA, "omega": OMEGA}[name]] = value
    return state


def test_state_layout() -> None:
    assert (X, Z, VX, VZ, THETA, OMEGA) == (0, 1, 2, 3, 4, 5)
    assert STATE_DIM == 6
    assert ACTION_DIM == 2


def test_action_to_controls_maps_box_corners() -> None:
    assert np.array_equal(action_to_controls([0.0, 0.0], PARAMS), [0.0, 0.0])
    assert np.array_equal(action_to_controls([1.0, 1.0], PARAMS), [2.0, 0.5])
    assert np.array_equal(action_to_controls([0.5, -1.0], PARAMS), [1.0, -0.5])


def test_action_to_controls_scales_with_limits() -> None:
    params = VehicleParams(max_thrust=3.0, max_torque=0.2)
    assert np.allclose(action_to_controls([0.5, 0.5], params), [1.5, 0.1])


def test_action_to_controls_clips_to_box() -> None:
    assert np.array_equal(action_to_controls([1.7, -4.0], PARAMS), [2.0, -0.5])
    assert np.array_equal(action_to_controls([-0.3, 9.0], PARAMS), [0.0, 0.5])


def test_clip_action_returns_new_array() -> None:
    action = np.array([0.4, 0.2])
    clipped = clip_action(action)
    assert np.array_equal(clipped, action)
    assert clipped is not action


@pytest.mark.parametrize(
    "bad",
    [[0.5], [0.5, 0.0, 0.0], [[0.5, 0.0]], 0.5, [math.nan, 0.0], [0.5, math.inf], [0.5, -math.inf]],
)
def test_action_rejects_invalid(bad: object) -> None:
    with pytest.raises(ValueError):
        action_to_controls(bad, PARAMS)  # type: ignore[arg-type]


@FAST
@given(st.floats(-1e6, 1e6), st.floats(-1e6, 1e6))
def test_controls_always_within_physical_limits(u_t: float, u_tau: float) -> None:
    thrust, torque = action_to_controls([u_t, u_tau], PARAMS)
    assert 0.0 <= thrust <= PARAMS.max_thrust
    assert abs(torque) <= PARAMS.max_torque


@pytest.mark.parametrize("atmosphere", ATMOSPHERES)
@pytest.mark.parametrize("z", [0.0, 0.5, 2.0])
def test_hover_is_an_equilibrium(atmosphere: AtmosphereParams, z: float) -> None:
    controls = [PARAMS.mass * PARAMS.gravity, 0.0]
    assert np.allclose(dynamics(state_of(z=z), controls, PARAMS, atmosphere), 0.0, atol=1e-15)


def test_hover_throttle_action_is_an_equilibrium() -> None:
    controls = action_to_controls([PARAMS.hover_throttle, 0.0], PARAMS)
    assert np.allclose(dynamics(state_of(z=1.0), controls, PARAMS, NOMINAL), 0.0, atol=1e-15)


def test_free_fall_accelerates_at_gravity() -> None:
    params = VehicleParams(drag_coefficient=0.0, gravity=1.3)
    derivative = dynamics(state_of(z=1.0, vx=0.2, vz=-0.4), [0.0, 0.0], params, NOMINAL)
    assert derivative[VX] == 0.0
    assert derivative[VZ] == -1.3
    assert derivative[X] == 0.2
    assert derivative[Z] == -0.4


def test_thrust_follows_body_axis() -> None:
    controls = [2.0, 0.0]
    upright = dynamics(state_of(), controls, NO_DRAG, NOMINAL)
    assert np.allclose(upright[[VX, VZ]], [0.0, 1.0])
    sideways = dynamics(state_of(theta=math.pi / 2), controls, NO_DRAG, NOMINAL)
    assert np.allclose(sideways[[VX, VZ]], [2.0, -1.0])
    tilted = dynamics(state_of(theta=0.3), controls, NO_DRAG, NOMINAL)
    assert np.allclose(tilted[[VX, VZ]], [2.0 * math.sin(0.3), 2.0 * math.cos(0.3) - 1.0])


def test_thrust_acceleration_scales_inversely_with_mass() -> None:
    params = VehicleParams(mass=1.5, drag_coefficient=0.0)
    assert dynamics(state_of(), [3.0, 0.0], params, NOMINAL)[VZ] == pytest.approx(1.0)


def test_attitude_dynamics() -> None:
    params = VehicleParams(inertia=2.0, angular_damping=0.4)
    derivative = dynamics(state_of(omega=0.5), [0.0, 0.3], params, NOMINAL)
    assert derivative[THETA] == 0.5
    assert derivative[OMEGA] == pytest.approx(0.3 / 2.0 - 0.4 * 0.5)


def test_drag_is_quadratic_and_opposes_velocity() -> None:
    params = VehicleParams(drag_coefficient=0.3, gravity=1.0)
    controls = [params.mass * params.gravity, 0.0]
    for velocity in ([0.5, 0.0], [0.0, -0.5], [0.3, -0.4]):
        derivative = dynamics(state_of(vx=velocity[0], vz=velocity[1]), controls, params, NOMINAL)
        drag = derivative[[VX, VZ]]
        speed = math.hypot(*velocity)
        assert np.allclose(drag, -0.3 * speed * np.array(velocity), atol=1e-15)
        assert drag @ np.array(velocity) < 0.0
    slow = dynamics(state_of(vx=0.2), controls, params, NOMINAL)[VX]
    fast = dynamics(state_of(vx=0.4), controls, params, NOMINAL)[VX]
    assert fast == pytest.approx(4.0 * slow)


def test_drag_scales_with_density_at_altitude() -> None:
    controls = [1.0, 0.0]
    low = dynamics(state_of(z=0.0, vx=0.5), controls, PARAMS, NOMINAL)[VX]
    high = dynamics(state_of(z=1.0, vx=0.5), controls, PARAMS, NOMINAL)[VX]
    assert high / low == pytest.approx(float(density(1.0, NOMINAL)) / float(density(0.0, NOMINAL)))
    assert high / low == pytest.approx(math.exp(-1.0))


def test_drag_follows_anomaly_layer_density() -> None:
    controls = [1.0, 0.0]
    for z in (0.4, 1.0, 1.7):
        drag = dynamics(state_of(z=z, vx=0.5), controls, PARAMS, LAYERED)[VX]
        assert drag == pytest.approx(-PARAMS.drag_coefficient * float(density(z, LAYERED)) * 0.25)


def test_drag_scales_linearly_with_coefficient() -> None:
    controls = [1.0, 0.0]
    state = state_of(vx=0.5, vz=-0.2)
    base = dynamics(state, controls, VehicleParams(drag_coefficient=0.2), NOMINAL)[[VX, VZ]]
    double = dynamics(state, controls, VehicleParams(drag_coefficient=0.4), NOMINAL)[[VX, VZ]]
    none = dynamics(state, controls, NO_DRAG, NOMINAL)[[VX, VZ]]
    assert np.allclose(double - none, 2.0 * (base - none))


def test_moving_with_the_wind_produces_no_drag() -> None:
    wind = (0.15, -0.05)
    state = state_of(z=0.7, vx=wind[0], vz=wind[1])
    derivative = dynamics(state, [1.0, 0.0], PARAMS, LAYERED, wind)
    assert np.allclose(derivative[[VX, VZ]], [0.0, 0.0], atol=1e-15)


def test_wind_enters_only_through_relative_velocity() -> None:
    wind = np.array([0.2, -0.1])
    velocity = np.array([0.5, -0.3])
    with_wind = dynamics(
        state_of(z=0.6, vx=velocity[0], vz=velocity[1], theta=0.2, omega=0.1),
        [1.0, 0.1],
        PARAMS,
        LAYERED,
        wind,
    )
    relative = velocity - wind
    shifted = dynamics(
        state_of(z=0.6, vx=relative[0], vz=relative[1], theta=0.2, omega=0.1),
        [1.0, 0.1],
        PARAMS,
        LAYERED,
    )
    assert np.allclose(with_wind[[VX, VZ, THETA, OMEGA]], shifted[[VX, VZ, THETA, OMEGA]])
    assert with_wind[X] == velocity[0]
    assert with_wind[Z] == velocity[1]


def test_wind_defaults_to_zero() -> None:
    state = state_of(vx=0.3, vz=-0.2)
    assert np.array_equal(
        dynamics(state, [1.0, 0.0], PARAMS, NOMINAL),
        dynamics(state, [1.0, 0.0], PARAMS, NOMINAL, (0.0, 0.0)),
    )


def test_dynamics_does_not_mutate_inputs() -> None:
    state = state_of(z=1.0, vx=0.3)
    controls = np.array([1.0, 0.2])
    state_copy, controls_copy = state.copy(), controls.copy()
    dynamics(state, controls, PARAMS, NOMINAL)
    assert np.array_equal(state, state_copy)
    assert np.array_equal(controls, controls_copy)


@pytest.mark.parametrize(
    ("state", "controls", "wind"),
    [
        (np.zeros(5), [1.0, 0.0], (0.0, 0.0)),
        (np.zeros((6, 1)), [1.0, 0.0], (0.0, 0.0)),
        (np.zeros(6), [1.0], (0.0, 0.0)),
        (np.zeros(6), [1.0, 0.0], (0.0, 0.0, 0.0)),
        (np.array([0.0, math.nan, 0, 0, 0, 0]), [1.0, 0.0], (0.0, 0.0)),
        (np.array([0.0, 0, math.inf, 0, 0, 0]), [1.0, 0.0], (0.0, 0.0)),
        (np.zeros(6), [math.nan, 0.0], (0.0, 0.0)),
        (np.zeros(6), [1.0, 0.0], (math.inf, 0.0)),
    ],
)
def test_dynamics_rejects_invalid_inputs(
    state: NDArray[np.float64], controls: list[float], wind: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError):
        dynamics(state, controls, PARAMS, NOMINAL, wind)


@FAST
@given(
    st.lists(finite, min_size=STATE_DIM, max_size=STATE_DIM),
    st.floats(0.0, 1.0),
    st.floats(-1.0, 1.0),
    st.lists(st.floats(-0.5, 0.5), min_size=2, max_size=2),
)
def test_dynamics_is_finite_for_valid_inputs(
    state: list[float], u_t: float, u_tau: float, wind: list[float]
) -> None:
    controls = action_to_controls([u_t, u_tau], PARAMS)
    for atmosphere in ATMOSPHERES:
        derivative = dynamics(state, controls, PARAMS, atmosphere, wind)
        assert derivative.shape == (STATE_DIM,)
        assert np.all(np.isfinite(derivative))


def numerical_jacobians(
    state: NDArray[np.float64],
    controls: NDArray[np.float64],
    params: VehicleParams,
    atmosphere: AtmosphereParams,
    wind: NDArray[np.float64],
    step: float = 1e-6,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    a = np.zeros((STATE_DIM, STATE_DIM))
    for i in range(STATE_DIM):
        delta = np.zeros(STATE_DIM)
        delta[i] = step
        plus = dynamics(state + delta, controls, params, atmosphere, wind)
        minus = dynamics(state - delta, controls, params, atmosphere, wind)
        a[:, i] = (plus - minus) / (2.0 * step)
    b = np.zeros((STATE_DIM, ACTION_DIM))
    for i in range(ACTION_DIM):
        delta = np.zeros(ACTION_DIM)
        delta[i] = step
        plus = dynamics(state, controls + delta, params, atmosphere, wind)
        minus = dynamics(state, controls - delta, params, atmosphere, wind)
        b[:, i] = (plus - minus) / (2.0 * step)
    return a, b


def assert_matches_finite_differences(
    state: NDArray[np.float64],
    controls: NDArray[np.float64],
    params: VehicleParams,
    atmosphere: AtmosphereParams,
    wind: NDArray[np.float64],
) -> None:
    a, b = continuous_jacobians(state, controls, params, atmosphere, wind)
    a_fd, b_fd = numerical_jacobians(state, controls, params, atmosphere, wind)
    assert a.shape == (STATE_DIM, STATE_DIM)
    assert b.shape == (STATE_DIM, ACTION_DIM)
    assert np.allclose(a, a_fd, rtol=1e-5, atol=1e-7)
    assert np.allclose(b, b_fd, rtol=1e-5, atol=1e-7)


@st.composite
def anomaly_atmospheres(draw: st.DrawFn) -> AtmosphereParams:
    layers = tuple(
        AnomalyLayer(
            amplitude=draw(st.floats(-0.4, 0.4)),
            center=draw(st.floats(0.0, 3.0)),
            width=draw(st.floats(0.05, 0.5)),
        )
        for _ in range(draw(st.integers(0, 3)))
    )
    return AtmosphereParams(
        surface_density=draw(st.floats(0.6, 1.4)),
        scale_height=draw(st.floats(0.6, 1.4)),
        layers=layers,
    )


@FAST
@given(
    state=st.lists(finite, min_size=STATE_DIM, max_size=STATE_DIM),
    thrust=st.floats(0.0, 2.0),
    torque=st.floats(-0.5, 0.5),
    wind=st.lists(st.floats(-0.4, 0.4), min_size=2, max_size=2),
    atmosphere=anomaly_atmospheres(),
    drag=st.floats(0.0, 0.6),
)
def test_jacobians_match_central_differences(
    state: list[float],
    thrust: float,
    torque: float,
    wind: list[float],
    atmosphere: AtmosphereParams,
    drag: float,
) -> None:
    s = np.array(state)
    w = np.array(wind)
    assume(np.linalg.norm(s[[VX, VZ]] - w) > 1e-3)
    params = VehicleParams(drag_coefficient=drag)
    assert_matches_finite_differences(s, np.array([thrust, torque]), params, atmosphere, w)


def test_jacobians_match_on_anomaly_layer_flank() -> None:
    state = state_of(z=1.1, vx=0.4, vz=-0.6, theta=0.2, omega=0.1)
    assert_matches_finite_differences(
        state, np.array([1.2, 0.1]), PARAMS, LAYERED, np.array([0.1, -0.05])
    )


def test_jacobians_have_expected_structure() -> None:
    a, b = continuous_jacobians(state_of(z=0.5), [1.0, 0.0], NO_DRAG, NOMINAL)
    expected_a = np.zeros((STATE_DIM, STATE_DIM))
    expected_a[X, VX] = 1.0
    expected_a[Z, VZ] = 1.0
    expected_a[VX, THETA] = 1.0
    expected_a[THETA, OMEGA] = 1.0
    expected_a[OMEGA, OMEGA] = -NO_DRAG.angular_damping
    assert np.array_equal(a, expected_a)
    assert np.array_equal(b[[VX, VZ]], [[0.0, 0.0], [1.0, 0.0]])
    assert b[OMEGA, 1] == 1.0


def test_input_matrix_scales_with_mass_and_inertia() -> None:
    params = VehicleParams(mass=1.25, inertia=0.8)
    _, b = continuous_jacobians(state_of(theta=0.3), [1.0, 0.0], params, NOMINAL)
    assert b[VX, 0] == pytest.approx(math.sin(0.3) / 1.25)
    assert b[VZ, 0] == pytest.approx(math.cos(0.3) / 1.25)
    assert b[OMEGA, 1] == pytest.approx(1.0 / 0.8)


def test_jacobian_has_zero_drag_block_at_zero_relative_velocity() -> None:
    wind = (0.2, -0.1)
    state = state_of(z=0.7, vx=wind[0], vz=wind[1])
    a, _ = continuous_jacobians(state, [1.0, 0.0], PARAMS, LAYERED, wind)
    assert np.array_equal(a[np.ix_([VX, VZ], [VX, VZ])], np.zeros((2, 2)))
    assert np.array_equal(a[[VX, VZ], Z], [0.0, 0.0])
    assert np.all(np.isfinite(a))


def test_drag_block_is_negative_semidefinite() -> None:
    a, _ = continuous_jacobians(state_of(z=0.3, vx=0.4, vz=-0.7), [1.0, 0.0], PARAMS, NOMINAL)
    block = a[np.ix_([VX, VZ], [VX, VZ])]
    assert np.all(np.linalg.eigvalsh(0.5 * (block + block.T)) < 0.0)


def test_jacobian_density_term_vanishes_below_density_floor() -> None:
    floored = AtmosphereParams(min_density=0.5)
    state = state_of(z=2.0, vx=0.5, vz=-0.3)
    wind = np.array([0.0, 0.0])
    a, _ = continuous_jacobians(state, [1.0, 0.0], PARAMS, floored, wind)
    assert np.array_equal(a[[VX, VZ], Z], [0.0, 0.0])
    assert_matches_finite_differences(state, np.array([1.0, 0.0]), PARAMS, floored, wind)


@pytest.mark.parametrize(
    ("state", "controls", "wind"),
    [
        (np.zeros(5), [1.0, 0.0], (0.0, 0.0)),
        (np.full(6, np.nan), [1.0, 0.0], (0.0, 0.0)),
        (np.zeros(6), [1.0], (0.0, 0.0)),
        (np.zeros(6), [1.0, math.inf], (0.0, 0.0)),
        (np.zeros(6), [1.0, 0.0], (0.0,)),
    ],
)
def test_jacobians_reject_invalid_inputs(
    state: NDArray[np.float64], controls: list[float], wind: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError):
        continuous_jacobians(state, controls, PARAMS, NOMINAL, wind)
