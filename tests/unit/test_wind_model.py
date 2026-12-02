from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from aero_rlmpc.atmosphere import (
    NO_GUST,
    OneMinusCosineGust,
    OUTurbulence,
    PowerLawShear,
    WindModel,
)
from aero_rlmpc.utils import make_rng

DT = 0.05
GUST = OneMinusCosineGust(0.2, 0.2, 0.3)


def model(
    seed: int = 1,
    shear: PowerLawShear | None = None,
    sigma: float = 0.1,
    gust: OneMinusCosineGust = GUST,
) -> WindModel:
    return WindModel(
        PowerLawShear(0.1, 0.2) if shear is None else shear,
        OUTurbulence(sigma, 1.0),
        gust,
        make_rng(seed, "turbulence"),
    )


def test_initial_state_is_stationary_draw_at_time_zero() -> None:
    wind = model()
    expected = OUTurbulence(0.1, 1.0)
    expected.reset(make_rng(1, "turbulence"))
    assert wind.time == 0.0
    assert np.array_equal(wind.turbulence.value, expected.value)
    assert wind.held.tolist() == [expected.value[0] + GUST(0.0), expected.value[1]]


def test_call_returns_two_component_vector_with_shear_plus_held_terms() -> None:
    wind = model()
    result = wind(0.7)
    assert result.shape == (2,)
    held = wind.held
    assert result[0] == pytest.approx(PowerLawShear(0.1, 0.2)(0.7) + held[0])
    assert result[1] == held[1]


def test_zero_order_hold_within_a_control_period() -> None:
    wind = model()
    low, high = wind(0.3), wind(1.9)
    again = wind(0.3)
    assert np.array_equal(low, again)
    shear = wind.shear
    assert low[0] - high[0] == pytest.approx(shear(0.3) - shear(1.9))
    assert low[1] == high[1]


def test_call_does_not_consume_randomness_or_time() -> None:
    wind = model()
    for z in np.linspace(0.0, 2.0, 25):
        wind(z)
    reference = model()
    assert wind.time == 0.0
    assert np.array_equal(wind.turbulence.value, reference.turbulence.value)
    wind.advance(DT)
    reference.advance(DT)
    assert np.array_equal(wind(1.0), reference(1.0))


def test_advance_updates_time_and_turbulence() -> None:
    wind = model()
    before = wind.turbulence.value
    wind.advance(DT)
    wind.advance(DT)
    assert wind.time == pytest.approx(2 * DT)
    assert not np.array_equal(wind.turbulence.value, before)


def test_advance_updates_gust_with_time_but_holds_it_between_advances() -> None:
    wind = model(sigma=0.0)
    expected_x = []
    for _ in range(20):
        wind.advance(DT)
        expected_x.append(GUST(wind.time))
        assert wind(1.0)[0] - wind.shear(1.0) == pytest.approx(expected_x[-1])
        assert wind(1.0)[0] - wind.shear(1.0) == pytest.approx(expected_x[-1])
    assert max(expected_x) > 0.0


def test_gust_peak_appears_in_horizontal_component_only() -> None:
    wind = model(sigma=0.0, shear=PowerLawShear(0.0, 0.0))
    while wind.time < GUST.onset + GUST.half_duration - 1e-9:
        wind.advance(DT)
    assert wind(1.0)[0] == pytest.approx(0.2, abs=1e-9)
    assert wind(1.0)[1] == 0.0


def test_no_gust_no_turbulence_reduces_to_shear() -> None:
    wind = model(sigma=0.0, gust=NO_GUST)
    for _ in range(10):
        wind.advance(DT)
        assert wind(0.8).tolist() == [wind.shear(0.8), 0.0]


def test_zero_mean_and_zero_sigma_is_exactly_zero_everywhere() -> None:
    wind = model(sigma=0.0, shear=PowerLawShear(0.0, 0.2), gust=NO_GUST)
    for _ in range(10):
        wind.advance(DT)
        for z in (0.0, 0.5, 2.0):
            assert wind(z).tolist() == [0.0, 0.0]


def test_determinism_and_seed_sensitivity() -> None:
    def sequence(seed: int) -> np.ndarray:
        wind = model(seed)
        values = []
        for _ in range(30):
            values.append(wind(1.0))
            wind.advance(DT)
        return np.array(values)

    assert np.array_equal(sequence(3), sequence(3))
    assert not np.array_equal(sequence(3), sequence(4))


def test_turbulence_sequence_is_independent_of_altitude_history() -> None:
    first, second = model(), model()
    for step in range(30):
        first(0.1 + step)
        second(2.0 - 0.01 * step)
        first.advance(DT)
        second.advance(DT)
    assert np.array_equal(first.turbulence.value, second.turbulence.value)
    assert np.array_equal(first.held, second.held)


def test_held_is_a_copy() -> None:
    wind = model()
    before = wind.held
    wind.held[:] = 99.0
    assert np.array_equal(wind.held, before)


def test_properties_expose_components() -> None:
    shear, turbulence = PowerLawShear(0.1, 0.2), OUTurbulence(0.1, 1.0)
    wind = WindModel(shear, turbulence, GUST, make_rng(0, "turbulence"))
    assert wind.shear is shear
    assert wind.turbulence is turbulence
    assert wind.gust is GUST


@pytest.mark.parametrize("dt", [0.0, -0.05, float("nan")])
def test_advance_rejects_invalid_step_without_changing_time(dt: float) -> None:
    wind = model()
    held = wind.held
    with pytest.raises(ValueError):
        wind.advance(dt)
    assert wind.time == 0.0
    assert np.array_equal(wind.held, held)


@pytest.mark.parametrize(
    "index, value",
    [
        (0, lambda z: 0.1),
        (1, object()),
        (2, 0.2),
        (3, np.random.RandomState(0)),
    ],
)
def test_rejects_wrong_component_types(index: int, value: Any) -> None:
    arguments: list[Any] = [
        PowerLawShear(0.1, 0.2),
        OUTurbulence(0.1, 1.0),
        GUST,
        make_rng(0, "turbulence"),
    ]
    arguments[index] = value
    with pytest.raises(TypeError):
        WindModel(*arguments)
