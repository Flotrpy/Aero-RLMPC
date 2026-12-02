from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aero_rlmpc.atmosphere import AtmosphereParams, density

FAST = settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])

NOMINAL = AtmosphereParams()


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


def test_surface_and_scale_height_values() -> None:
    params = AtmosphereParams(surface_density=1.7, scale_height=0.6)
    assert density(0.0, params) == pytest.approx(1.7)
    assert density(0.6, params) == pytest.approx(1.7 * math.exp(-1.0))


@given(st.floats(min_value=-5.0, max_value=50.0))
@FAST
def test_density_strictly_positive(z: float) -> None:
    assert density(z, NOMINAL) > 0.0


@given(
    st.floats(min_value=0.0, max_value=5.0),
    st.floats(min_value=1e-3, max_value=1.0),
)
@FAST
def test_density_strictly_decreasing_above_floor(z: float, dz: float) -> None:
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
    z = np.linspace(0.0, 2.0, int(np.prod(shape))).reshape(shape)
    out = density(z, NOMINAL)
    assert isinstance(out, np.ndarray)
    assert out.shape == shape
    assert out.dtype == np.float64
    flat = [density(float(value), NOMINAL) for value in z.ravel()]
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
