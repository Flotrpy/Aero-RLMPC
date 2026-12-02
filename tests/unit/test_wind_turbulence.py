from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aero_rlmpc.atmosphere import OUTurbulence
from aero_rlmpc.utils import make_rng

FAST = settings(max_examples=30, deadline=None)
DT = 0.05


def trajectory(process: OUTurbulence, rng: np.random.Generator, steps: int) -> np.ndarray:
    process.reset(rng)
    samples = np.empty((steps + 1, 2))
    samples[0] = process.value
    for index in range(steps):
        process.advance(rng, DT)
        samples[index + 1] = process.value
    return samples


def test_properties_and_defaults() -> None:
    process = OUTurbulence(0.1, 1.0)
    assert (process.sigma, process.time_constant, process.vertical_ratio) == (0.1, 1.0, 0.5)
    assert process.value.tolist() == [0.0, 0.0]


def test_value_is_a_copy() -> None:
    process = OUTurbulence(0.1, 1.0)
    process.reset(make_rng(0, "turbulence"))
    before = process.value
    process.value[:] = 99.0
    assert np.array_equal(process.value, before)


def test_reset_draws_stationary_state_with_axis_scaling() -> None:
    process = OUTurbulence(0.2, 1.0, vertical_ratio=0.5)
    draws = np.empty((4000, 2))
    for index in range(len(draws)):
        process.reset(make_rng(index, "turbulence"))
        draws[index] = process.value
    assert draws.mean(axis=0) == pytest.approx([0.0, 0.0], abs=0.02)
    assert draws.std(axis=0) == pytest.approx([0.2, 0.1], rel=0.05)


def test_reset_is_standard_normal_times_std() -> None:
    process = OUTurbulence(0.3, 2.0, vertical_ratio=0.25)
    process.reset(make_rng(7, "turbulence"))
    expected = np.array([0.3, 0.075]) * make_rng(7, "turbulence").standard_normal(2)
    assert np.array_equal(process.value, expected)


def test_advance_matches_exact_discretization() -> None:
    process = OUTurbulence(0.4, 1.5, vertical_ratio=0.5)
    rng = make_rng(3, "turbulence")
    process.reset(rng)
    previous = process.value
    noise = make_rng(3, "turbulence")
    noise.standard_normal(2)
    xi = noise.standard_normal(2)
    process.advance(rng, 0.2)
    decay = math.exp(-0.2 / 1.5)
    expected = decay * previous + 0.4 * np.array([1.0, 0.5]) * math.sqrt(1 - decay**2) * xi
    assert process.value == pytest.approx(expected, rel=1e-12)


def test_stationary_variance_per_axis() -> None:
    sigma = 0.3
    samples = trajectory(OUTurbulence(sigma, 1.0, 0.5), make_rng(11, "turbulence"), 20_000)
    assert samples.var(axis=0) == pytest.approx([sigma**2, (0.5 * sigma) ** 2], rel=0.1)
    assert samples.mean(axis=0) == pytest.approx([0.0, 0.0], abs=0.03)


def test_lag_one_autocorrelation_matches_decay() -> None:
    tau = 1.0
    samples = trajectory(OUTurbulence(0.2, tau), make_rng(5, "turbulence"), 20_000)
    for axis in range(2):
        series = samples[:, axis] - samples[:, axis].mean()
        rho = float(series[1:] @ series[:-1] / (series @ series))
        assert rho == pytest.approx(math.exp(-DT / tau), abs=0.02)


def test_advance_preserves_stationary_distribution_for_any_step() -> None:
    process = OUTurbulence(0.2, 1.0)
    for dt in (0.01, 0.5, 5.0):
        draws = np.empty((4000, 2))
        for index in range(len(draws)):
            rng = make_rng(index, "turbulence")
            process.reset(rng)
            process.advance(rng, dt)
            draws[index] = process.value
        assert draws.std(axis=0) == pytest.approx([0.2, 0.1], rel=0.05)


def test_zero_sigma_gives_zeros_but_consumes_draws() -> None:
    quiet = OUTurbulence(0.0, 1.0)
    used, reference = make_rng(4, "turbulence"), make_rng(4, "turbulence")
    quiet.reset(used)
    quiet.advance(used, DT)
    quiet.advance(used, DT)
    reference.standard_normal(6)
    assert quiet.value.tolist() == [0.0, 0.0]
    assert used.random() == reference.random()


def test_zero_vertical_ratio_keeps_vertical_axis_still_but_consumes_draws() -> None:
    process = OUTurbulence(0.2, 1.0, vertical_ratio=0.0)
    used, reference = make_rng(4, "turbulence"), make_rng(4, "turbulence")
    process.reset(used)
    process.advance(used, DT)
    reference.standard_normal(4)
    assert process.value[1] == 0.0
    assert process.value[0] != 0.0
    assert used.random() == reference.random()


def test_stream_position_is_independent_of_configuration() -> None:
    positions = []
    for sigma, tau, ratio in ((0.0, 1.0, 0.5), (0.1, 0.5, 0.5), (0.3, 3.0, 0.0)):
        process = OUTurbulence(sigma, tau, ratio)
        rng = make_rng(9, "turbulence")
        process.reset(rng)
        for _ in range(10):
            process.advance(rng, DT)
        positions.append(rng.random())
    assert len(set(positions)) == 1


def test_deterministic_for_equal_seed_and_differs_across_seeds() -> None:
    first = trajectory(OUTurbulence(0.2, 1.0), make_rng(1, "turbulence"), 50)
    second = trajectory(OUTurbulence(0.2, 1.0), make_rng(1, "turbulence"), 50)
    other = trajectory(OUTurbulence(0.2, 1.0), make_rng(2, "turbulence"), 50)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_reset_restarts_the_process() -> None:
    process = OUTurbulence(0.2, 1.0)
    rng = make_rng(8, "turbulence")
    process.reset(rng)
    process.advance(rng, DT)
    process.reset(make_rng(8, "turbulence"))
    fresh = OUTurbulence(0.2, 1.0)
    fresh.reset(make_rng(8, "turbulence"))
    assert np.array_equal(process.value, fresh.value)


@FAST
@given(st.integers(0, 2**32), st.floats(0.0, 0.5), st.floats(0.05, 5.0), st.floats(0.001, 1.0))
def test_state_stays_finite(seed: int, sigma: float, tau: float, dt: float) -> None:
    process = OUTurbulence(sigma, tau)
    rng = make_rng(seed, "turbulence")
    process.reset(rng)
    for _ in range(30):
        process.advance(rng, dt)
        assert np.all(np.isfinite(process.value))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigma": -0.1},
        {"sigma": float("nan")},
        {"time_constant": 0.0},
        {"time_constant": -1.0},
        {"time_constant": float("inf")},
        {"vertical_ratio": -0.5},
    ],
)
def test_rejects_invalid_configuration(kwargs: dict[str, Any]) -> None:
    arguments: dict[str, Any] = {"sigma": 0.1, "time_constant": 1.0, **kwargs}
    with pytest.raises(ValueError):
        OUTurbulence(**arguments)


def test_rejects_wrong_types() -> None:
    with pytest.raises(TypeError):
        OUTurbulence("0.1", 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        OUTurbulence(0.1, True)


@pytest.mark.parametrize("dt", [0.0, -0.05, float("nan"), float("inf")])
def test_advance_rejects_invalid_step(dt: float) -> None:
    process = OUTurbulence(0.1, 1.0)
    rng = make_rng(0, "turbulence")
    process.reset(rng)
    before = process.value
    with pytest.raises(ValueError):
        process.advance(rng, dt)
    assert np.array_equal(process.value, before)


def test_advance_rejects_non_numeric_step() -> None:
    with pytest.raises(TypeError):
        OUTurbulence(0.1, 1.0).advance(make_rng(0, "turbulence"), "0.05")  # type: ignore[arg-type]
