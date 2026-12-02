from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aero_rlmpc.atmosphere import NO_GUST, OneMinusCosineGust

FAST = settings(max_examples=30, deadline=None)
GUST = OneMinusCosineGust(amplitude=0.2, onset=3.0, half_duration=0.8)


def test_zero_before_onset_and_after_end() -> None:
    assert GUST(0.0) == 0.0
    assert GUST(2.999) == 0.0
    assert GUST(GUST.end + 1e-6) == 0.0
    assert GUST(100.0) == 0.0
    assert GUST(-5.0) == 0.0


def test_end_is_onset_plus_two_half_durations() -> None:
    assert GUST.end == pytest.approx(3.0 + 1.6)


def test_continuous_start_and_end_at_zero() -> None:
    assert GUST(GUST.onset) == 0.0
    assert GUST(GUST.end) == pytest.approx(0.0, abs=1e-15)
    assert GUST(GUST.onset + 1e-6) == pytest.approx(0.0, abs=1e-9)
    assert GUST(GUST.end - 1e-6) == pytest.approx(0.0, abs=1e-9)


def test_peak_equals_amplitude_at_midpoint() -> None:
    assert GUST(GUST.onset + GUST.half_duration) == pytest.approx(0.2, abs=1e-15)
    times = np.linspace(GUST.onset, GUST.end, 2001)
    values = np.array([GUST(t) for t in times])
    assert values.max() == pytest.approx(0.2, abs=1e-12)
    assert times[values.argmax()] == pytest.approx(GUST.onset + GUST.half_duration)


def test_matches_formula() -> None:
    for t in (3.1, 3.4, 3.8, 4.2, 4.5):
        expected = 0.1 * (1.0 - math.cos(math.pi * (t - 3.0) / 0.8))
        assert GUST(t) == pytest.approx(expected)


def test_symmetric_about_peak() -> None:
    peak = GUST.onset + GUST.half_duration
    for offset in (0.05, 0.2, 0.5, 0.79):
        assert GUST(peak - offset) == pytest.approx(GUST(peak + offset), abs=1e-14)


def test_sign_follows_amplitude() -> None:
    negative = OneMinusCosineGust(-0.2, 3.0, 0.8)
    for t in np.linspace(3.0, 4.6, 40):
        assert GUST(t) >= 0.0
        assert negative(t) == -GUST(t)
    assert negative(3.8) == pytest.approx(-0.2)


def test_zero_amplitude_is_identically_zero() -> None:
    flat = OneMinusCosineGust(0.0, 1.0, 0.5)
    assert all(flat(t) == 0.0 for t in np.linspace(0.0, 3.0, 61))
    assert all(NO_GUST(t) == 0.0 for t in np.linspace(0.0, 30.0, 61))
    assert NO_GUST.amplitude == 0.0


def test_zero_onset_starts_immediately() -> None:
    gust = OneMinusCosineGust(0.1, 0.0, 1.0)
    assert gust(0.0) == 0.0
    assert gust(1.0) == pytest.approx(0.1)
    assert gust(2.0) == pytest.approx(0.0, abs=1e-15)


@FAST
@given(
    st.floats(-1.0, 1.0),
    st.floats(0.0, 20.0),
    st.floats(0.1, 3.0),
    st.floats(-5.0, 30.0),
)
def test_bounded_by_amplitude_and_zero_outside_window(
    amplitude: float, onset: float, half_duration: float, t: float
) -> None:
    gust = OneMinusCosineGust(amplitude, onset, half_duration)
    value = gust(t)
    assert abs(value) <= abs(amplitude) + 1e-12
    if t < onset or t > gust.end:
        assert value == 0.0


def test_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        GUST.amplitude = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"amplitude": float("nan")},
        {"amplitude": float("inf")},
        {"onset": -0.1},
        {"onset": float("nan")},
        {"half_duration": 0.0},
        {"half_duration": -1.0},
        {"half_duration": float("inf")},
    ],
)
def test_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    arguments: dict[str, Any] = {"amplitude": 0.1, "onset": 1.0, "half_duration": 0.5, **kwargs}
    with pytest.raises(ValueError):
        OneMinusCosineGust(**arguments)


@pytest.mark.parametrize("kwargs", [{"amplitude": "0.1"}, {"onset": None}, {"half_duration": True}])
def test_rejects_wrong_types(kwargs: dict[str, Any]) -> None:
    arguments: dict[str, Any] = {"amplitude": 0.1, "onset": 1.0, "half_duration": 0.5, **kwargs}
    with pytest.raises(TypeError):
        OneMinusCosineGust(**arguments)
