from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
from scipy import stats

from aero_rlmpc.evaluation.statistics import (
    Descriptive,
    describe,
    interquartile_mean,
    wilson_interval,
)


def test_iqm_hand_computed_with_fractional_weights() -> None:
    assert interquartile_mean([1, 2, 3, 4, 100]) == pytest.approx(3.0)
    assert interquartile_mean([7.0]) == pytest.approx(7.0)
    assert interquartile_mean([1.0, 5.0]) == pytest.approx(3.0)
    values = [10, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert interquartile_mean(values) == pytest.approx((0.5 * 3 + 4 + 5 + 6 + 7 + 0.5 * 8) / 5)


@pytest.mark.parametrize("n", [4, 8, 12, 40, 200])
def test_iqm_equals_trim_mean_when_n_is_a_multiple_of_four(n: int) -> None:
    values = np.random.default_rng(n).normal(size=n)
    assert interquartile_mean(values) == pytest.approx(float(stats.trim_mean(values, 0.25)))


def test_iqm_is_order_invariant_and_between_the_quartile_extremes() -> None:
    values = np.random.default_rng(3).exponential(size=37)
    shuffled = np.random.default_rng(4).permutation(values)
    assert interquartile_mean(values) == pytest.approx(interquartile_mean(shuffled))
    assert np.percentile(values, 25) <= interquartile_mean(values) <= np.percentile(values, 75)


def test_iqm_matches_numerical_integration_of_the_quantile_function() -> None:
    values = np.sort(np.random.default_rng(5).normal(size=7))
    grid = (np.arange(200_000) + 0.5) / 200_000
    quantile = values[np.minimum((grid * values.size).astype(int), values.size - 1)]
    expected = float(np.mean(quantile[(grid >= 0.25) & (grid <= 0.75)]))
    assert interquartile_mean(values) == pytest.approx(expected, abs=1e-4)


def test_describe_matches_numpy() -> None:
    values = np.random.default_rng(1).normal(size=25)
    result = describe(values)
    assert isinstance(result, Descriptive)
    assert result.n == 25
    assert result.mean == pytest.approx(float(np.mean(values)))
    assert result.sd == pytest.approx(float(np.std(values, ddof=1)))
    assert result.median == pytest.approx(float(np.median(values)))
    assert result.q1 == pytest.approx(float(np.percentile(values, 25)))
    assert result.q3 == pytest.approx(float(np.percentile(values, 75)))
    assert result.iqr == pytest.approx(result.q3 - result.q1)
    assert result.iqm == pytest.approx(interquartile_mean(values))


def test_describe_hand_computed() -> None:
    result = describe([1.0, 2.0, 3.0, 4.0])
    assert (result.mean, result.median, result.q1, result.q3, result.iqr) == (
        2.5,
        2.5,
        1.75,
        3.25,
        1.5,
    )
    assert result.sd == pytest.approx(math.sqrt(5 / 3))
    assert result.iqm == pytest.approx(2.5)


def test_describe_single_value_has_undefined_sd() -> None:
    result = describe([2.0])
    assert result.n == 1
    assert math.isnan(result.sd)
    assert result.mean == result.median == result.iqm == 2.0


def test_results_are_frozen_and_serializable() -> None:
    result = describe([1.0, 2.0, 4.0])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.mean = 0.0  # type: ignore[misc]
    document = result.to_dict()
    assert list(document) == ["n", "mean", "sd", "median", "q1", "q3", "iqr", "iqm"]
    assert json.loads(json.dumps(document))["n"] == 3


@pytest.mark.parametrize(
    ("values", "error", "match"),
    [
        ([], ValueError, "needs at least 1 values"),
        ([[1.0, 2.0]], ValueError, "one-dimensional"),
        (1.0, ValueError, "one-dimensional"),
        ([1.0, math.nan], ValueError, "must be finite"),
        ([1.0, math.inf], ValueError, "must be finite"),
    ],
)
def test_value_validation(values: object, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        describe(values)  # type: ignore[arg-type]
    with pytest.raises(error, match=match):
        interquartile_mean(values)  # type: ignore[arg-type]


def test_wilson_published_values() -> None:
    result = wilson_interval(81, 263)
    assert (result.low, result.high) == (
        pytest.approx(0.2553, abs=5e-5),
        pytest.approx(0.3662, abs=5e-5),
    )
    assert result.estimate == pytest.approx(81 / 263)
    assert (result.successes, result.n, result.confidence) == (81, 263, 0.95)
    zero = wilson_interval(0, 10)
    assert (zero.low, zero.high) == (0.0, pytest.approx(0.2775, abs=5e-5))
    full = wilson_interval(10, 10)
    assert (full.low, full.high) == (pytest.approx(0.7225, abs=5e-5), 1.0)


@pytest.mark.parametrize(("k", "n"), [(0, 1), (1, 1), (3, 7), (50, 200), (199, 200), (1, 1000)])
@pytest.mark.parametrize("confidence", [0.9, 0.95, 0.99])
def test_wilson_matches_scipy(k: int, n: int, confidence: float) -> None:
    expected = stats.binomtest(k, n).proportion_ci(confidence_level=confidence, method="wilson")
    result = wilson_interval(k, n, confidence)
    assert result.low == pytest.approx(expected.low, abs=1e-12)
    assert result.high == pytest.approx(expected.high, abs=1e-12)


def test_wilson_bounds_stay_inside_the_unit_interval() -> None:
    for k in range(0, 21):
        result = wilson_interval(k, 20)
        assert 0.0 <= result.low <= result.estimate <= result.high <= 1.0


@pytest.mark.parametrize(
    ("args", "error", "match"),
    [
        ((1, 0), ValueError, "n must be at least 1"),
        ((-1, 5), ValueError, "successes must be at least 0"),
        ((6, 5), ValueError, "must not exceed n"),
        ((1.5, 5), TypeError, "successes must be an integer"),
        ((1, True), TypeError, "n must be an integer"),
        ((1, 5, 1.0), ValueError, "confidence must lie in"),
        ((1, 5, 0.0), ValueError, "confidence must lie in"),
        ((1, 5, "0.9"), TypeError, "confidence must be a number"),
        ((1, 5, True), TypeError, "confidence must be a number"),
    ],
)
def test_wilson_validation(args: tuple[object, ...], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        wilson_interval(*args)  # type: ignore[arg-type]


def test_numpy_integers_are_accepted() -> None:
    assert wilson_interval(np.int64(3), np.int64(10)).estimate == pytest.approx(0.3)
