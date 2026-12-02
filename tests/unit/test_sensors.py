from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aero_rlmpc.envs import SensorConfig, SensorModel
from aero_rlmpc.utils import make_rng

STATE = np.array([0.3, 1.5, -0.05, -0.4, 0.02, 0.1])


def test_zero_noise_returns_state_exactly() -> None:
    observation = SensorModel((0.0,) * 6).observe(STATE, make_rng(1, "sensor_noise"))
    assert np.array_equal(observation, STATE)


def test_zero_noise_still_consumes_six_draws() -> None:
    used, reference = make_rng(7, "sensor_noise"), make_rng(7, "sensor_noise")
    SensorModel((0.0,) * 6).observe(STATE, used)
    reference.standard_normal(6)
    assert used.random() == reference.random()


def test_stream_position_is_independent_of_noise_level() -> None:
    quiet, loud = make_rng(3, "sensor_noise"), make_rng(3, "sensor_noise")
    SensorModel((0.0,) * 6).observe(STATE, quiet)
    SensorModel((0.5,) * 6).observe(STATE, loud)
    assert quiet.random() == loud.random()


def test_observation_does_not_mutate_input() -> None:
    state = STATE.copy()
    SensorModel((0.1,) * 6).observe(state, make_rng(1, "sensor_noise"))
    assert np.array_equal(state, STATE)


def test_noise_statistics_match_standard_deviation() -> None:
    std = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3)
    model = SensorModel(std)
    rng = make_rng(11, "sensor_noise")
    errors = np.array([model.observe(STATE, rng) - STATE for _ in range(20000)])
    assert np.allclose(errors.mean(axis=0), 0.0, atol=5.0 * np.array(std) / math.sqrt(20000))
    assert np.allclose(errors.std(axis=0), std, rtol=0.05)


def test_noise_is_independent_across_components() -> None:
    model = SensorModel((1.0,) * 6)
    rng = make_rng(5, "sensor_noise")
    errors = np.array([model.observe(STATE, rng) - STATE for _ in range(20000)])
    correlation = np.corrcoef(errors.T)
    assert np.max(np.abs(correlation - np.eye(6))) < 0.05


def test_same_generator_state_gives_same_observation() -> None:
    model = SensorModel((0.1,) * 6)
    first = model.observe(STATE, make_rng(9, "sensor_noise"))
    second = model.observe(STATE, make_rng(9, "sensor_noise"))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, model.observe(STATE, make_rng(10, "sensor_noise")))


def test_successive_calls_advance_the_stream() -> None:
    model, rng = SensorModel((0.1,) * 6), make_rng(9, "sensor_noise")
    assert not np.array_equal(model.observe(STATE, rng), model.observe(STATE, rng))


def test_matches_scaled_standard_normal_draws() -> None:
    std = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    observation = SensorModel(tuple(std)).observe(STATE, make_rng(2, "sensor_noise"))
    expected = STATE + std * make_rng(2, "sensor_noise").standard_normal(6)
    assert np.array_equal(observation, expected)


def test_from_sensor_config() -> None:
    config = SensorConfig(noise_fraction=0.02, state_scale=(1, 2, 3, 4, 5, 6))
    assert SensorModel(config.noise_std).noise_std == tuple(config.noise_std)


def test_noise_std_is_normalized_to_floats_tuple() -> None:
    model = SensorModel(np.arange(6))  # type: ignore[arg-type]
    assert model.noise_std == (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)


@pytest.mark.parametrize(
    "bad",
    [(0.1,) * 5, (0.1,) * 7, 0.1, (-0.1, 0, 0, 0, 0, 0), (math.nan,) + (0.0,) * 5, (math.inf,) * 6],
)
def test_rejects_invalid_noise_std(bad: object) -> None:
    with pytest.raises(ValueError, match="noise_std"):
        SensorModel(bad)  # type: ignore[arg-type]


def test_rejects_invalid_state() -> None:
    with pytest.raises(ValueError, match="state"):
        SensorModel((0.1,) * 6).observe([1.0, 2.0], make_rng(1, "sensor_noise"))


@settings(max_examples=30, deadline=None)
@given(
    st.lists(st.floats(-10, 10), min_size=6, max_size=6),
    st.lists(st.floats(0, 1), min_size=6, max_size=6),
    st.integers(0, 2**32),
)
def test_observation_is_finite_and_deterministic(
    state: list[float], std: list[float], seed: int
) -> None:
    model = SensorModel(tuple(std))
    first = model.observe(state, make_rng(seed, "sensor_noise"))
    assert np.all(np.isfinite(first))
    assert np.array_equal(first, model.observe(state, make_rng(seed, "sensor_noise")))
