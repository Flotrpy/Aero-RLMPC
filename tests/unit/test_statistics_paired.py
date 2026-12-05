from __future__ import annotations

import itertools
import json
import math
from typing import Any

import numpy as np
import pytest
from scipy import stats

from aero_rlmpc.evaluation.statistics import (
    difference_profile,
    hodges_lehmann,
    location_shift_test,
    mcnemar_exact,
    mean_difference_test,
    median_difference_test,
    pair_touchdown_conditional,
    rank_biserial,
    wilcoxon_signed_rank,
)

TIED = [0.0, 0.0, 1.0, -1.0, 2.0, 2.0, -3.0, 0.5, 4.0, 0.0, 1.5, -0.5]


def brute_force_sign_flip_p(d: list[float]) -> float:
    observed = abs(sum(d))
    total = extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(d)):
        total += 1
        extreme += abs(sum(s * v for s, v in zip(signs, d, strict=True))) >= observed - 1e-12
    return extreme / total


def brute_force_signed_rank_cdf(n: int) -> np.ndarray:
    counts = np.zeros(n * (n + 1) // 2 + 1)
    for subset in itertools.product((0, 1), repeat=n):
        counts[sum(rank for rank, taken in zip(range(1, n + 1), subset, strict=True) if taken)] += 1
    return np.cumsum(counts) / 2**n


def test_mcnemar_hand_computed() -> None:
    first = [1, 1, 1, 0, 0, 1, 0, 1]
    second = [1, 0, 0, 1, 0, 0, 0, 1]
    result = mcnemar_exact(first, second)
    assert (result.n, result.both, result.neither) == (8, 2, 2)
    assert (result.first_only, result.second_only, result.discordant) == (3, 1, 4)
    assert result.p_value == pytest.approx(2 * (1 + 4) / 16)
    swapped = mcnemar_exact(second, first)
    assert (swapped.first_only, swapped.second_only) == (1, 3)
    assert swapped.p_value == result.p_value


def test_mcnemar_matches_scipy_binomial_test() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        first, second = rng.random(60) < 0.5, rng.random(60) < 0.4
        result = mcnemar_exact(first, second)
        if result.discordant:
            expected = stats.binomtest(
                min(result.first_only, result.second_only), result.discordant, 0.5
            ).pvalue
            assert result.p_value == pytest.approx(expected)


def test_mcnemar_edge_cases() -> None:
    assert mcnemar_exact([True, False], [True, False]).p_value == 1.0
    one_sided = mcnemar_exact([1] * 10, [0] * 10)
    assert (one_sided.first_only, one_sided.second_only) == (10, 0)
    assert one_sided.p_value == pytest.approx(2 / 1024)
    balanced = mcnemar_exact([1, 0, 1, 0], [0, 1, 0, 1])
    assert balanced.p_value == 1.0


@pytest.mark.parametrize(
    ("first", "second", "match"),
    [
        ([1, 0], [1], "differ in length"),
        ([], [], "non-empty"),
        ([[1, 0]], [[1, 0]], "non-empty one-dimensional"),
        ([0.5, 1.0], [1, 0], "booleans or 0/1"),
        (["a", "b"], [1, 0], "booleans or 0/1"),
        ([2, 0], [1, 0], "booleans or 0/1"),
    ],
)
def test_mcnemar_validation(first: Any, second: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        mcnemar_exact(first, second)


def test_mcnemar_accepts_float_encoded_flags() -> None:
    assert mcnemar_exact([1.0, 0.0, 1.0], [0.0, 0.0, 1.0]).first_only == 1


def test_difference_profile_reports_zeros_and_ties() -> None:
    profile = difference_profile([0, 0, 1, -1, 2, 0.5, -0.5, 3])
    assert (profile.n, profile.n_zero, profile.zero_fraction) == (8, 2, 0.25)
    assert profile.n_tied_abs == 4
    none = difference_profile([0.0, 0.0])
    assert (none.n_zero, none.zero_fraction, none.n_tied_abs) == (2, 1.0, 0)
    assert difference_profile([1.0, 2.0, 3.0]).n_tied_abs == 0
    assert difference_profile([-2.0, 2.0, 2.0]).n_tied_abs == 3


def test_difference_profile_reports_skewness_and_tail_weight() -> None:
    rng = np.random.default_rng(30)
    normal = rng.normal(size=4000)
    profile = difference_profile(normal)
    assert profile.skewness == pytest.approx(float(stats.skew(normal)))
    assert profile.excess_kurtosis == pytest.approx(float(stats.kurtosis(normal)))
    heavy = rng.standard_cauchy(size=500).clip(-50, 50)
    assert difference_profile(heavy).excess_kurtosis > 3.0
    skewed = difference_profile(rng.exponential(size=4000))
    assert skewed.skewness == pytest.approx(2.0, abs=0.3)
    assert difference_profile([1.0, 2.0, 6.0]).skewness > 0.0
    assert difference_profile([1.0, 2.0, -6.0]).skewness < 0.0


def test_difference_profile_shape_is_undefined_for_degenerate_samples() -> None:
    for values in ([1.0, 2.0], [3.0, 3.0, 3.0], [0.0]):
        profile = difference_profile(values)
        assert math.isnan(profile.skewness)
        assert math.isnan(profile.excess_kurtosis)


def test_pair_touchdown_conditional_reports_excluded_pairs_by_controller() -> None:
    nan = math.nan
    first = [1.0, nan, 3.0, nan, 5.0, 6.0]
    second = [2.0, 2.5, nan, nan, 4.0, 7.0]
    kept_first, kept_second, pairing = pair_touchdown_conditional(first, second)
    assert kept_first.tolist() == [1.0, 5.0, 6.0]
    assert kept_second.tolist() == [2.0, 4.0, 7.0]
    assert (pairing.n_pairs, pairing.n_both, pairing.n_excluded) == (6, 3, 3)
    assert pairing.excluded_fraction == pytest.approx(0.5)
    assert (pairing.first_missing_only, pairing.second_missing_only, pairing.neither) == (1, 1, 1)
    assert json.loads(json.dumps(pairing.to_dict()))["n_both"] == 3


def test_pair_touchdown_conditional_edge_cases() -> None:
    kept_first, _, pairing = pair_touchdown_conditional([1.0, 2.0], [3.0, 4.0])
    assert kept_first.tolist() == [1.0, 2.0]
    assert pairing.n_excluded == 0
    kept_first, kept_second, pairing = pair_touchdown_conditional([math.nan], [math.nan])
    assert kept_first.size == kept_second.size == 0
    assert pairing.excluded_fraction == 1.0
    with pytest.raises(ValueError, match="non-empty one-dimensional"):
        pair_touchdown_conditional([], [])
    with pytest.raises(ValueError, match="non-empty one-dimensional"):
        pair_touchdown_conditional([[1.0]], [[1.0]])
    with pytest.raises(ValueError, match="differ in length"):
        pair_touchdown_conditional([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="infinities"):
        pair_touchdown_conditional([math.inf], [1.0])
    with pytest.raises(ValueError, match="infinities"):
        pair_touchdown_conditional([1.0], [-math.inf])


def test_exact_permutation_hand_computed() -> None:
    result = mean_difference_test([1, 2, 3], [0, 0, 0], 0)
    assert result.permutation_method == "exact"
    assert result.n_permutations == 8
    assert result.p_value == pytest.approx(2 / 8)
    assert result.mean_difference == pytest.approx(2.0)
    mixed = mean_difference_test([1, 2, -3, 4], [0, 0, 0, 0], 0)
    assert mixed.p_value == pytest.approx(brute_force_sign_flip_p([1, 2, -3, 4]))
    assert mixed.p_value == pytest.approx(10 / 16)


@pytest.mark.parametrize("n", [1, 2, 5, 9, 10])
def test_exact_permutation_matches_brute_force_enumeration(n: int) -> None:
    rng = np.random.default_rng(n)
    for data in (
        rng.normal(size=n).tolist(),
        rng.integers(-3, 4, size=n).astype(float).tolist(),
        (rng.normal(size=n) + 1.0).round(1).tolist(),
    ):
        result = mean_difference_test(data, [0.0] * n, 0)
        assert result.p_value == pytest.approx(brute_force_sign_flip_p(data), abs=1e-12)


def test_all_zero_differences_give_p_one() -> None:
    result = mean_difference_test([1.0, 2.0], [1.0, 2.0], 0)
    assert result.p_value == 1.0
    assert result.profile.n_zero == 2
    assert result.mean_difference == 0.0


def test_difference_is_first_minus_second_and_zeros_stay_in_n() -> None:
    result = mean_difference_test([3.0, 2.0, 5.0], [1.0, 2.0, 1.0], 0)
    assert result.mean_difference == pytest.approx((2.0 + 0.0 + 4.0) / 3)
    assert (result.profile.n, result.profile.n_zero) == (3, 1)


def test_monte_carlo_permutation_approximates_the_exact_p_value() -> None:
    rng = np.random.default_rng(11)
    data = rng.normal(0.3, 1.0, size=20)
    exact = mean_difference_test(
        data, np.zeros(20), 0, exact_max_n=20, n_bootstrap=10, confidence=0.9
    )
    approximate = mean_difference_test(data, np.zeros(20), 1, n_permutations=40_000, n_bootstrap=10)
    assert exact.permutation_method == "exact"
    assert approximate.permutation_method == "monte_carlo"
    assert approximate.n_permutations == 40_000
    assert approximate.p_value == pytest.approx(exact.p_value, abs=0.015)


def test_monte_carlo_p_value_has_the_plus_one_correction() -> None:
    far = mean_difference_test(np.full(30, 5.0), np.zeros(30), 0, n_permutations=99, n_bootstrap=5)
    assert far.p_value == pytest.approx(1 / 100)
    assert far.permutation_method == "monte_carlo"
    null = mean_difference_test(np.zeros(30), np.zeros(30), 0, n_permutations=99, n_bootstrap=5)
    assert null.p_value == 1.0


def test_bootstrap_is_reproducible_and_seed_dependent() -> None:
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=40), rng.normal(size=40)
    first = mean_difference_test(x, y, 5, n_bootstrap=500, n_permutations=500)
    second = mean_difference_test(x, y, 5, n_bootstrap=500, n_permutations=500)
    generator = mean_difference_test(
        x, y, np.random.default_rng(5), n_bootstrap=500, n_permutations=500
    )
    other = mean_difference_test(x, y, 6, n_bootstrap=500, n_permutations=500)
    assert first == second == generator
    assert (first.ci_low, first.ci_high) != (other.ci_low, other.ci_high)


def test_bootstrap_interval_coverage_is_close_to_nominal() -> None:
    rng = np.random.default_rng(7)
    covered = 0
    repetitions = 300
    for _ in range(repetitions):
        data = rng.normal(0.3, 1.0, size=30)
        result = mean_difference_test(data, np.zeros(30), rng, n_bootstrap=400, n_permutations=10)
        covered += result.ci_low <= 0.3 <= result.ci_high
    assert 0.90 <= covered / repetitions <= 0.99


def test_bootstrap_interval_brackets_the_estimate_and_widens_with_confidence() -> None:
    rng = np.random.default_rng(8)
    x, y = rng.normal(size=50), rng.normal(size=50)
    narrow = mean_difference_test(x, y, 1, n_bootstrap=2000, confidence=0.8)
    wide = mean_difference_test(x, y, 1, n_bootstrap=2000, confidence=0.99)
    assert narrow.ci_low < narrow.mean_difference < narrow.ci_high
    assert wide.ci_high - wide.ci_low > narrow.ci_high - narrow.ci_low
    assert (narrow.confidence, narrow.n_bootstrap) == (0.8, 2000)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"rng": "seed"}, TypeError, "rng must be a Generator"),
        ({"rng": True}, TypeError, "rng must be a Generator"),
        ({"rng": 1.5}, TypeError, "rng must be a Generator"),
        ({"n_bootstrap": 0}, ValueError, "n_bootstrap must be at least 1"),
        ({"n_permutations": 0}, ValueError, "n_permutations must be at least 1"),
        ({"n_permutations": 1.5}, TypeError, "n_permutations must be an integer"),
        ({"exact_max_n": -1}, ValueError, "exact_max_n must be at least 0"),
        ({"exact_max_n": 21}, ValueError, "exact_max_n must not exceed 20"),
        ({"confidence": 1.0}, ValueError, "confidence must lie in"),
        ({"second": [1.0]}, ValueError, "differ in length"),
        ({"first": [1.0, math.nan, 3.0]}, ValueError, "must be finite"),
    ],
)
def test_mean_difference_validation(
    kwargs: dict[str, Any], error: type[Exception], match: str
) -> None:
    values: dict[str, Any] = {"first": [1.0, 2.0, 4.0], "second": [0.0, 0.0, 0.0], "rng": 0}
    values.update(kwargs)
    with pytest.raises(error, match=match):
        mean_difference_test(**values)


@pytest.mark.parametrize("zero_method", ["pratt", "wilcox", "zsplit"])
@pytest.mark.parametrize("data", [TIED, np.random.default_rng(3).normal(0.4, 1, size=30).tolist()])
def test_wilcoxon_matches_scipy(zero_method: str, data: list[float]) -> None:
    result = wilcoxon_signed_rank(data, zero_method)
    expected = stats.wilcoxon(data, zero_method=zero_method)
    assert result.zero_method == zero_method
    assert result.statistic == pytest.approx(float(expected.statistic))
    assert result.p_value == pytest.approx(float(expected.pvalue))


def test_wilcoxon_zero_methods_differ_on_data_with_zeros() -> None:
    pratt = wilcoxon_signed_rank(TIED, "pratt")
    wilcox = wilcoxon_signed_rank(TIED, "wilcox")
    assert pratt.p_value != wilcox.p_value


def test_wilcoxon_all_zero_differences() -> None:
    result = wilcoxon_signed_rank([0.0, 0.0, 0.0], "pratt")
    assert math.isnan(result.statistic)
    assert result.p_value == 1.0


def test_rank_biserial_hand_computed() -> None:
    assert rank_biserial([1, 2, -3]) == pytest.approx(0.0)
    assert rank_biserial([1, 2, 3]) == pytest.approx(1.0)
    assert rank_biserial([-1, -2]) == pytest.approx(-1.0)
    assert rank_biserial([1, -1, 2]) == pytest.approx(0.5)
    assert rank_biserial([0, 0, 1]) == pytest.approx(1.0)
    assert math.isnan(rank_biserial([0.0, 0.0]))


def test_rank_biserial_matches_the_wilcoxon_statistic() -> None:
    data = np.random.default_rng(4).normal(0.3, 1.0, size=25)
    positive_rank_sum = float(stats.wilcoxon(data, alternative="greater").statistic)
    total = data.size * (data.size + 1) / 2
    assert rank_biserial(data) == pytest.approx((2 * positive_rank_sum - total) / total)


def test_hodges_lehmann_hand_computed() -> None:
    result = hodges_lehmann([1.0, 2.0, 3.0])
    assert result.estimate == pytest.approx(2.0)
    assert (result.ci_low, result.ci_high) == (1.0, 3.0)
    assert result.achieved_confidence == pytest.approx(0.75)
    assert result.ci_method == "exact"
    assert hodges_lehmann([5.0]).estimate == 5.0
    assert hodges_lehmann([5.0]).achieved_confidence == pytest.approx(0.0)


def test_hodges_lehmann_median_of_walsh_averages() -> None:
    data = np.random.default_rng(6).normal(size=11)
    walsh = [(data[i] + data[j]) / 2 for i in range(11) for j in range(i, 11)]
    assert hodges_lehmann(data).estimate == pytest.approx(float(np.median(walsh)))


@pytest.mark.parametrize("n", [6, 10, 12])
def test_hodges_lehmann_interval_uses_the_exact_signed_rank_distribution(n: int) -> None:
    data = np.random.default_rng(n).normal(0.5, 1.0, size=n)
    walsh = np.sort([(data[i] + data[j]) / 2 for i in range(n) for j in range(i, n)])
    cdf = brute_force_signed_rank_cdf(n)
    cut = max(int(np.sum(cdf <= 0.025 + 1e-12)) - 1, 0)
    result = hodges_lehmann(data)
    assert (result.ci_low, result.ci_high) == (walsh[cut], walsh[-1 - cut])
    assert result.achieved_confidence == pytest.approx(1 - 2 * cdf[cut])
    assert result.achieved_confidence >= 0.95 or cut == 0


def test_hodges_lehmann_exact_interval_coverage() -> None:
    rng = np.random.default_rng(12)
    covered = sum(
        (r := hodges_lehmann(rng.normal(1.0, 1.0, size=15))).ci_low <= 1.0 <= r.ci_high
        for _ in range(500)
    )
    assert 0.93 <= covered / 500 <= 0.985


def test_hodges_lehmann_normal_approximation_for_large_samples() -> None:
    rng = np.random.default_rng(13)
    data = rng.normal(1.0, 1.0, size=120)
    result = hodges_lehmann(data)
    assert result.ci_method == "normal_approximation"
    assert result.ci_low < result.estimate < result.ci_high
    assert result.achieved_confidence == pytest.approx(0.95, abs=0.005)
    wide = hodges_lehmann(data, 0.99)
    assert wide.ci_high - wide.ci_low > result.ci_high - result.ci_low
    covered = sum(
        (r := hodges_lehmann(rng.normal(1.0, 1.0, size=60))).ci_low <= 1.0 <= r.ci_high
        for _ in range(300)
    )
    assert 0.92 <= covered / 300 <= 0.99


def test_hodges_lehmann_switches_method_at_the_documented_size() -> None:
    assert hodges_lehmann(np.arange(50.0)).ci_method == "exact"
    assert hodges_lehmann(np.arange(51.0)).ci_method == "normal_approximation"


def test_location_shift_test_assembles_every_piece() -> None:
    first = np.array([1.0, 2.0, 2.5, 3.0, 0.5, 4.0, 4.5, 6.0, 5.0, 7.0, 2.0, 3.0])
    second = first - np.array(TIED)
    result = location_shift_test(first, second)
    assert result.profile == difference_profile(TIED)
    assert result.profile.n_zero == 3
    assert result.wilcoxon_pratt == wilcoxon_signed_rank(TIED, "pratt")
    assert result.wilcoxon_wilcox == wilcoxon_signed_rank(TIED, "wilcox")
    assert result.wilcoxon_zsplit == wilcoxon_signed_rank(TIED, "zsplit")
    assert result.hodges_lehmann == hodges_lehmann(TIED)
    assert result.rank_biserial == pytest.approx(rank_biserial(TIED))
    assert location_shift_test(first, second, 0.9).hodges_lehmann.confidence == 0.9


def test_location_shift_test_checks_pairing() -> None:
    with pytest.raises(ValueError, match="differ in length"):
        location_shift_test([1.0, 2.0], [1.0])


def test_sign_test_hand_computed() -> None:
    result = median_difference_test([3, 1, -1, 2, 0, 4], [0] * 6)
    assert (result.n_positive, result.n_negative, result.n_zero_dropped) == (4, 1, 1)
    assert result.p_value == pytest.approx(2 * (5 + 1) / 32)
    assert result.median_difference == pytest.approx(1.5)
    assert (result.ci_low, result.ci_high) == (-1.0, 4.0)
    assert result.achieved_confidence == pytest.approx(1 - 2 / 64)
    assert result.profile.n_zero == 1


def test_sign_test_p_value_matches_scipy() -> None:
    rng = np.random.default_rng(14)
    for _ in range(10):
        data = rng.normal(0.2, 1.0, size=40)
        result = median_difference_test(data, np.zeros(40))
        expected = stats.binomtest(int(np.sum(data > 0)), 40, 0.5).pvalue
        assert result.p_value == pytest.approx(expected)


def test_sign_test_interval_uses_binomial_order_statistics() -> None:
    data = np.random.default_rng(15).normal(size=200)
    result = median_difference_test(data, np.zeros(200))
    ordered = np.sort(data)
    cdf = stats.binom.cdf(np.arange(200), 200, 0.5)
    k = int(np.sum(cdf <= 0.025 + 1e-12))
    assert (result.ci_low, result.ci_high) == (ordered[k - 1], ordered[200 - k])
    assert result.achieved_confidence == pytest.approx(1 - 2 * cdf[k - 1])
    assert result.achieved_confidence >= 0.95


def test_sign_test_interval_coverage() -> None:
    rng = np.random.default_rng(16)
    covered = sum(
        (r := median_difference_test(rng.normal(0.5, 1.0, size=25), np.zeros(25))).ci_low
        <= 0.5
        <= r.ci_high
        for _ in range(500)
    )
    assert 0.93 <= covered / 500 <= 0.995


def test_sign_test_degenerate_samples() -> None:
    zeros = median_difference_test([1.0, 1.0], [1.0, 1.0])
    assert zeros.p_value == 1.0
    assert zeros.n_zero_dropped == 2
    single = median_difference_test([2.0], [0.0])
    assert (single.ci_low, single.ci_high, single.achieved_confidence) == (2.0, 2.0, 0.0)
    assert single.p_value == 1.0


def test_results_are_json_serializable() -> None:
    rng = np.random.default_rng(17)
    x, y = rng.normal(size=12), rng.normal(size=12)
    for result in (
        mean_difference_test(x, y, 0, n_bootstrap=50),
        location_shift_test(x, y),
        median_difference_test(x, y),
        mcnemar_exact(x > 0, y > 0),
    ):
        document = result.to_dict()
        assert json.loads(json.dumps(document)) == document


@pytest.mark.parametrize("scale", [1e-131, 1e-200, 1e150])
def test_difference_profile_shape_is_scale_free_even_where_powers_would_overflow(
    scale: float,
) -> None:
    reference = difference_profile([-1.0, 0.0, 0.0, 2.0])
    profile = difference_profile([-scale, 0.0, 0.0, 2.0 * scale])
    assert profile.skewness == pytest.approx(reference.skewness)
    assert profile.excess_kurtosis == pytest.approx(reference.excess_kurtosis)
