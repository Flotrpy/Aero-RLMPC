from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from aero_rlmpc.atmosphere import AnomalyLayer, AtmosphereParams, density, density_gradient

FAST = settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])

NOMINAL = AtmosphereParams()


@st.composite
def layers_strategy(draw: st.DrawFn, max_layers: int = 3) -> tuple[AnomalyLayer, ...]:
    count = draw(st.integers(min_value=0, max_value=max_layers))
    return tuple(
        AnomalyLayer(
            amplitude=draw(st.floats(min_value=-0.4, max_value=0.4)),
            center=draw(st.floats(min_value=0.0, max_value=3.0)),
            width=draw(st.floats(min_value=0.05, max_value=0.5)),
        )
        for _ in range(count)
    )


@pytest.mark.parametrize("field", ["surface_density", "scale_height", "min_density"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 0.0, -1.0])
def test_params_reject_non_positive_or_non_finite(field: str, bad: float) -> None:
    with pytest.raises(ValueError):
        AtmosphereParams(**{field: bad})


@pytest.mark.parametrize("bad", [True, "1.0", None, [1.0]])
def test_params_reject_non_numbers(bad: object) -> None:
    with pytest.raises(TypeError):
        AtmosphereParams(surface_density=bad)  # type: ignore[arg-type]


def test_params_coerce_integers_to_float() -> None:
    params = AtmosphereParams(surface_density=2, scale_height=np.int64(3))
    assert isinstance(params.surface_density, float)
    assert isinstance(params.scale_height, float)
    assert params.scale_height == 3.0


def test_params_are_frozen() -> None:
    with pytest.raises(AttributeError):
        NOMINAL.scale_height = 2.0  # type: ignore[misc]


@pytest.mark.parametrize("field", ["amplitude", "center", "width"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_layer_rejects_non_finite(field: str, bad: float) -> None:
    kwargs = {"amplitude": 0.1, "center": 1.0, "width": 0.2, field: bad}
    with pytest.raises(ValueError):
        AnomalyLayer(**kwargs)


@pytest.mark.parametrize("width", [0.0, -0.1])
def test_layer_rejects_non_positive_width(width: float) -> None:
    with pytest.raises(ValueError):
        AnomalyLayer(amplitude=0.1, center=1.0, width=width)


def test_layer_rejects_non_numbers() -> None:
    with pytest.raises(TypeError):
        AnomalyLayer(amplitude=True, center=1.0, width=0.2)  # type: ignore[arg-type]


def test_params_reject_non_layer_items() -> None:
    with pytest.raises(TypeError):
        AtmosphereParams(layers=((0.1, 1.0, 0.2),))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        AtmosphereParams(layers=None)  # type: ignore[arg-type]


def test_params_convert_layer_list_to_tuple() -> None:
    layer = AnomalyLayer(0.1, 1.0, 0.2)
    params = AtmosphereParams(layers=[layer])  # type: ignore[arg-type]
    assert params.layers == (layer,)
    assert isinstance(params.layers, tuple)
    hash(params)


def test_surface_and_scale_height_values() -> None:
    params = AtmosphereParams(surface_density=1.7, scale_height=0.6)
    assert density(0.0, params) == pytest.approx(1.7)
    assert density(0.6, params) == pytest.approx(1.7 * math.exp(-1.0))


@given(st.floats(min_value=-5.0, max_value=50.0), layers_strategy())
@FAST
def test_density_strictly_positive(z: float, layers: tuple[AnomalyLayer, ...]) -> None:
    assert density(z, AtmosphereParams(layers=layers)) > 0.0


@given(
    st.floats(min_value=0.0, max_value=5.0),
    st.floats(min_value=1e-3, max_value=1.0),
)
@FAST
def test_density_strictly_decreasing_without_layers(z: float, dz: float) -> None:
    assert density(z + dz, NOMINAL) < density(z, NOMINAL)


def test_floor_applies_for_large_altitude() -> None:
    assert density(100.0, NOMINAL) == NOMINAL.min_density
    floored = AtmosphereParams(min_density=0.25)
    assert density(2.0, floored) == 0.25


def test_scalar_input_returns_python_float() -> None:
    assert type(density(0.5, NOMINAL)) is float
    assert type(density(1, NOMINAL)) is float
    assert type(density(np.float64(0.5), NOMINAL)) is float
    assert type(density(np.array(0.5), NOMINAL)) is float


@pytest.mark.parametrize("shape", [(5,), (2, 3), (2, 1, 4)])
def test_array_input_keeps_shape(shape: tuple[int, ...]) -> None:
    params = AtmosphereParams(layers=(AnomalyLayer(0.3, 1.0, 0.2),))
    z = np.linspace(0.0, 2.0, int(np.prod(shape))).reshape(shape)
    out = density(z, params)
    assert isinstance(out, np.ndarray)
    assert out.shape == shape
    assert out.dtype == np.float64
    flat = [density(float(value), params) for value in z.ravel()]
    np.testing.assert_allclose(out.ravel(), flat)


def test_integer_array_is_accepted() -> None:
    out = density(np.array([0, 1, 2]), NOMINAL)
    np.testing.assert_allclose(out, np.exp(-np.array([0.0, 1.0, 2.0])))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_altitude_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        density(bad, NOMINAL)
    with pytest.raises(ValueError):
        density(np.array([0.0, bad]), NOMINAL)


def test_negative_altitude_is_not_clamped() -> None:
    assert density(-0.5, NOMINAL) == pytest.approx(math.exp(0.5))


@given(
    st.floats(min_value=0.5, max_value=1.5),
    st.floats(min_value=0.5, max_value=2.0),
    st.floats(min_value=-0.4, max_value=0.4),
    st.floats(min_value=0.0, max_value=3.0),
    st.floats(min_value=0.05, max_value=0.5),
)
@FAST
def test_single_layer_analytic_value_at_center(
    rho_s: float, height: float, amplitude: float, center: float, width: float
) -> None:
    params = AtmosphereParams(
        surface_density=rho_s,
        scale_height=height,
        layers=(AnomalyLayer(amplitude, center, width),),
        min_density=1e-12,
    )
    expected = rho_s * math.exp(-center / height) * (1.0 + amplitude)
    assert density(center, params) == pytest.approx(expected, rel=1e-12)


@given(
    st.floats(min_value=0.0, max_value=4.0),
    layers_strategy(),
)
@FAST
def test_layer_bump_ratio_is_bounded(z: float, layers: tuple[AnomalyLayer, ...]) -> None:
    params = AtmosphereParams(layers=layers, min_density=1e-12)
    ratio = density(z, params) / density(z, AtmosphereParams(min_density=1e-12))
    lower = 1.0 + sum(min(layer.amplitude, 0.0) for layer in layers)
    upper = 1.0 + sum(max(layer.amplitude, 0.0) for layer in layers)
    assert lower - 1e-12 <= ratio <= upper + 1e-12


def test_deep_negative_layer_is_clipped_at_floor() -> None:
    params = AtmosphereParams(layers=(AnomalyLayer(-1.5, 1.0, 0.2),), min_density=0.05)
    assert density(1.0, params) == 0.05
    assert density(0.0, params) == pytest.approx(1.0, rel=1e-3)


def test_gradient_without_layers_is_negative_and_analytic() -> None:
    params = AtmosphereParams(surface_density=1.4, scale_height=0.8)
    for z in (0.0, 0.5, 2.0):
        expected = -1.4 / 0.8 * math.exp(-z / 0.8)
        assert density_gradient(z, params) == pytest.approx(expected, rel=1e-12)
        assert density_gradient(z, params) < 0.0


def test_gradient_is_zero_on_floor() -> None:
    assert density_gradient(100.0, NOMINAL) == 0.0
    clipped = AtmosphereParams(layers=(AnomalyLayer(-1.5, 1.0, 0.2),), min_density=0.05)
    assert density_gradient(1.0, clipped) == 0.0


def test_gradient_scalar_and_array_shapes() -> None:
    params = AtmosphereParams(layers=(AnomalyLayer(0.3, 1.0, 0.2),))
    assert type(density_gradient(0.5, params)) is float
    assert type(density_gradient(np.array(0.5), params)) is float
    z = np.linspace(0.0, 2.0, 6).reshape(2, 3)
    out = density_gradient(z, params)
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 3)
    flat = [density_gradient(float(value), params) for value in z.ravel()]
    np.testing.assert_allclose(out.ravel(), flat)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_gradient_rejects_non_finite_altitude(bad: float) -> None:
    with pytest.raises(ValueError):
        density_gradient(bad, NOMINAL)


@given(
    st.floats(min_value=0.0, max_value=3.0),
    st.floats(min_value=0.5, max_value=1.5),
    st.floats(min_value=0.5, max_value=2.0),
    layers_strategy(),
)
@FAST
def test_gradient_matches_central_finite_differences(
    z: float, rho_s: float, height: float, layers: tuple[AnomalyLayer, ...]
) -> None:
    params = AtmosphereParams(
        surface_density=rho_s, scale_height=height, layers=layers, min_density=1e-3
    )
    step = 1e-6
    lower, upper = z - step, z + step
    unclipped = AtmosphereParams(
        surface_density=rho_s, scale_height=height, layers=layers, min_density=1e-300
    )
    margins = [float(density(point, unclipped)) - params.min_density for point in (lower, z, upper)]
    assume(all(abs(margin) > 1e-6 for margin in margins))
    assume(all(margin > 0 for margin in margins) or all(margin < 0 for margin in margins))
    numeric = (float(density(upper, params)) - float(density(lower, params))) / (2.0 * step)
    assert density_gradient(z, params) == pytest.approx(numeric, rel=1e-5, abs=1e-8)
