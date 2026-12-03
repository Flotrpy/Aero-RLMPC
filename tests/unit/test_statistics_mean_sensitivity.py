from __future__ import annotations

import itertools
import json
import math
from typing import Any

import numpy as np
import pytest
from scipy import stats

from aero_rlmpc.evaluation.statistics import (
    TRIM_PROPORTION,
    paired_t_test,
    trimmed_mean_test,
)

FIRST = [1.2, 0.4, 2.2, 3.1, 0.9, 1.7, 2.8, 0.1, 1.9, 2.5, 1.1, 0.6]
SECOND = [0.7, 0.9, 1.1, 2.0, 1.4, 1.0, 1.5, 0.3, 2.6, 1.8, 0.2, 0.9]


def brute_force_trimmed_p(d: list[float], proportion: float) -> float:
    observed = abs(stats.trim_mean(d, proportion))
    total = extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(d)):
        flipped = [s * v for s, v in zip(signs, d, strict=True)]
        total += 1
        extreme += abs(stats.trim_mean(flipped, proportion)) >= observed - 1e-12
    return extreme / total


def test_paired_t_test_matches_scipy() -> None:
    result = paired_t_test(FIRST, SECOND)
    reference = stats.ttest_rel(FIRST, SECOND)
    interval = reference.confidence_interval(0.95)
    assert result.statistic == pytest.approx(reference.statistic)
    assert result.p_value == pytest.approx(reference.pvalue)
    assert result.df == pytest.approx(len(FIRST) - 1)
    assert result.ci_low == pytest.approx(interval.low)
    assert result.ci_high == pytest.approx(interval.high)
    assert result.mean_difference == pytest.approx(np.mean(np.subtract(FIRST, SECOND)))
    assert result.profile.n == len(FIRST)
    assert result.confidence == 0.95


def test_paired_t_test_interval_widens_with_confidence() -> None:
    narrow = paired_t_test(FIRST, SECOND, confidence=0.8)
    wide = paired_t_test(FIRST, SECOND, confidence=0.99)
    assert wide.ci_low < narrow.ci_low < narrow.ci_high < wide.ci_high


def test_paired_t_test_is_signed_first_minus_second() -> None:
    forward, backward = paired_t_test(FIRST, SECOND), paired_t_test(SECOND, FIRST)
    assert forward.statistic == pytest.approx(-backward.statistic)
    assert forward.p_value == pytest.approx(backward.p_value)


def test_paired_t_test_constant_differences() -> None:
    zero = paired_t_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert math.isnan(zero.statistic)
    assert (zero.p_value, zero.ci_low, zero.ci_high) == (1.0, 0.0, 0.0)
    positive = paired_t_test([2.0, 3.0, 4.0], [1.0, 2.0, 3.0])
    assert positive.statistic == math.inf
    assert (positive.p_value, positive.ci_low, positive.ci_high) == (0.0, 1.0, 1.0)
    assert paired_t_test([0.0, 1.0], [1.0, 2.0]).statistic == -math.inf
    rounded = paired_t_test([0.1 + 0.2, 1.1, 2.3], [0.3, 1.1 - 1e-16, 2.3 + 1e-16])
    assert math.isnan(rounded.statistic)
    assert rounded.p_value == 1.0


@pytest.mark.parametrize(
    ("first", "second", "kwargs", "match"),
    [
        ([1.0], [2.0], {}, "at least 2"),
        ([1.0, 2.0], [1.0, 2.0, 3.0], {}, "differ in length"),
        ([1.0, math.nan], [1.0, 2.0], {}, "finite"),
        ([1.0, 2.0], [2.0, 1.0], {"confidence": 1.0}, "confidence"),
        ([1.0, 2.0], [2.0, 1.0], {"confidence": "0.9"}, "confidence"),
    ],
)
def test_paired_t_test_validation(
    first: Any, second: Any, kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        paired_t_test(first, second, **kwargs)


def test_trimmed_mean_matches_scipy_trim_mean() -> None:
    result = trimmed_mean_test(FIRST, SECOND, 0)
    differences = np.subtract(FIRST, SECOND)
    assert result.trimmed_mean_difference == pytest.approx(stats.trim_mean(differences, 0.2))
    assert result.proportion == TRIM_PROPORTION == 0.2
    assert result.n_trimmed_per_side == int(0.2 * len(FIRST)) == 2
    assert result.profile.n == len(FIRST)


@pytest.mark.parametrize("proportion", [0.0, 0.1, 0.2, 0.4])
def test_trimmed_mean_zero_proportion_is_the_mean(proportion: float) -> None:
    result = trimmed_mean_test(FIRST, SECOND, 1, proportion=proportion, n_bootstrap=50)
    assert result.trimmed_mean_difference == pytest.approx(
        stats.trim_mean(np.subtract(FIRST, SECOND), proportion)
    )
    if proportion == 0.0:
        assert result.trimmed_mean_difference == pytest.approx(np.mean(np.subtract(FIRST, SECOND)))


@pytest.mark.parametrize("n", [5, 8, 10])
def test_trimmed_exact_permutation_matches_brute_force(n: int) -> None:
    rng = np.random.default_rng(n)
    d = rng.normal(0.4, 1.0, n)
    result = trimmed_mean_test(d, np.zeros(n), 0, n_bootstrap=20)
    assert result.permutation_method == "exact"
    assert result.n_permutations == 2**n
    assert result.p_value == pytest.approx(brute_force_trimmed_p(list(d), 0.2))


def test_trimmed_monte_carlo_approximates_the_exact_p_value() -> None:
    rng = np.random.default_rng(4)
    d = rng.normal(0.6, 1.0, 12)
    exact = trimmed_mean_test(d, np.zeros(12), 0, n_bootstrap=20, exact_max_n=12)
    sampled = trimmed_mean_test(
        d, np.zeros(12), 0, n_bootstrap=20, exact_max_n=0, n_permutations=20_000
    )
    assert exact.permutation_method == "exact"
    assert sampled.permutation_method == "monte_carlo"
    assert sampled.n_permutations == 20_000
    assert sampled.p_value == pytest.approx(exact.p_value, abs=0.02)


def test_trimmed_all_zero_differences_give_p_one() -> None:
    result = trimmed_mean_test([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], 0, n_bootstrap=10)
    assert result.p_value == 1.0
    assert result.trimmed_mean_difference == 0.0


def test_trimmed_bootstrap_is_reproducible_and_brackets_the_estimate() -> None:
    first = trimmed_mean_test(FIRST, SECOND, 5, n_bootstrap=2000)
    again = trimmed_mean_test(FIRST, SECOND, 5, n_bootstrap=2000)
    other = trimmed_mean_test(FIRST, SECOND, 6, n_bootstrap=2000)
    assert (first.ci_low, first.ci_high) == (again.ci_low, again.ci_high)
    assert (first.ci_low, first.ci_high) != (other.ci_low, other.ci_high)
    assert first.ci_low <= first.trimmed_mean_difference <= first.ci_high
    assert first.n_bootstrap == 2000


def test_trimmed_mean_is_robust_to_an_outlier() -> None:
    d = np.array([0.5, 0.4, 0.6, 0.5, 0.45, 0.55, 0.5, 0.52, 0.48, 50.0])
    result = trimmed_mean_test(d, np.zeros(10), 0, n_bootstrap=200)
    assert abs(result.trimmed_mean_difference - 0.5) < 0.05
    assert float(np.mean(d)) > 5.0


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"proportion": 0.5}, ValueError, "proportion"),
        ({"proportion": -0.1}, ValueError, "proportion"),
        ({"proportion": "0.2"}, TypeError, "proportion"),
        ({"proportion": True}, TypeError, "proportion"),
        ({"n_bootstrap": 0}, ValueError, "n_bootstrap"),
        ({"n_permutations": 0}, ValueError, "n_permutations"),
        ({"exact_max_n": 21}, ValueError, "exact_max_n"),
        ({"confidence": 0.0}, ValueError, "confidence"),
    ],
)
def test_trimmed_mean_validation(
    kwargs: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        trimmed_mean_test(FIRST, SECOND, 0, **kwargs)


def test_trimmed_mean_checks_pairing() -> None:
    with pytest.raises(ValueError, match="differ in length"):
        trimmed_mean_test([1.0, 2.0], [1.0], 0)


def test_results_are_json_serializable() -> None:
    document = [
        paired_t_test(FIRST, SECOND).to_dict(),
        trimmed_mean_test(FIRST, SECOND, 0, n_bootstrap=20).to_dict(),
    ]
    assert json.loads(json.dumps(document))[0]["df"] == len(FIRST) - 1
