from __future__ import annotations

import dataclasses
import math
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aero_rlmpc.atmosphere import PowerLawShear

FAST = settings(max_examples=30, deadline=None)
ALTITUDE = st.floats(0.0, 10.0)


def test_defaults_and_reference_value() -> None:
    shear = PowerLawShear(0.3, 0.2)
    assert shear.reference_altitude == 1.0
    assert shear.min_altitude == 0.05
    assert shear(1.0) == pytest.approx(0.3)


def test_matches_power_law() -> None:
    shear = PowerLawShear(0.2, 0.25, reference_altitude=2.0)
    for z in (0.1, 0.5, 1.0, 2.0, 4.0):
        assert shear(z) == pytest.approx(0.2 * (z / 2.0) ** 0.25)


def test_zero_exponent_is_uniform() -> None:
    shear = PowerLawShear(-0.1, 0.0)
    assert {shear(z) for z in (0.0, 0.3, 1.0, 5.0)} == {-0.1}


def test_zero_mean_speed_is_zero_everywhere() -> None:
    shear = PowerLawShear(0.0, 0.2)
    assert all(shear(z) == 0.0 for z in (0.0, 0.3, 1.0, 5.0))


def test_clamped_below_min_altitude() -> None:
    shear = PowerLawShear(0.3, 0.2, min_altitude=0.1)
    floor = shear(0.1)
    assert shear(0.0) == floor
    assert shear(-3.0) == floor
    assert shear(0.05) == floor
    assert shear(0.2) > floor


def test_accepts_integers() -> None:
    shear = PowerLawShear(1, 1, 2, 1)
    assert shear(2) == 1.0
    assert type(shear.mean_speed) is float


@FAST
@given(st.floats(0.0, 0.5), st.floats(0.0, 1.0), ALTITUDE, ALTITUDE)
def test_monotone_non_decreasing_in_altitude(
    mean_speed: float, exponent: float, first: float, second: float
) -> None:
    shear = PowerLawShear(mean_speed, exponent)
    low, high = sorted((first, second))
    assert shear(low) <= shear(high)


@FAST
@given(st.floats(-0.5, 0.5), st.floats(0.0, 1.0), ALTITUDE)
def test_sign_follows_mean_speed(mean_speed: float, exponent: float, z: float) -> None:
    value = PowerLawShear(mean_speed, exponent)(z)
    assert math.copysign(1.0, value) == math.copysign(1.0, mean_speed) or value == 0.0
    assert PowerLawShear(-mean_speed, exponent)(z) == -value


def test_is_frozen() -> None:
    shear = PowerLawShear(0.1, 0.2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        shear.mean_speed = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mean_speed": float("nan")},
        {"mean_speed": float("inf")},
        {"exponent": -0.1},
        {"exponent": float("nan")},
        {"reference_altitude": 0.0},
        {"reference_altitude": -1.0},
        {"min_altitude": 0.0},
        {"min_altitude": float("inf")},
    ],
)
def test_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    arguments: dict[str, Any] = {"mean_speed": 0.1, "exponent": 0.2, **kwargs}
    with pytest.raises(ValueError):
        PowerLawShear(**arguments)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mean_speed": "0.1"},
        {"mean_speed": True},
        {"exponent": None},
        {"reference_altitude": "1"},
        {"min_altitude": [0.05]},
    ],
)
def test_rejects_wrong_types(kwargs: dict[str, Any]) -> None:
    arguments: dict[str, Any] = {"mean_speed": 0.1, "exponent": 0.2, **kwargs}
    with pytest.raises(TypeError):
        PowerLawShear(**arguments)
