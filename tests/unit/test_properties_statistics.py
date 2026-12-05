from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aero_rlmpc.evaluation import statistics as stat
from aero_rlmpc.evaluation.learning import learning_curve_auc, steps_to_threshold

PROFILE = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
RESAMPLES = {"n_bootstrap": 100, "n_permutations": 100}
EXACT_SIZE = 10

value = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)
samples = st.lists(value, min_size=1, max_size=30)
# Values from a coarse grid produce ties and zero differences, the degenerate cases that
# rank-based procedures must handle.
ties = st.lists(st.sampled_from([-1.0, 0.0, 1.0, 2.0]), min_size=1, max_size=EXACT_SIZE)
probability = st.floats(0.0, 1.0)


def pairs(low: int, high: int, elements: st.SearchStrategy[float] = value) -> st.SearchStrategy:
    return st.integers(low, high).flatmap(
        lambda n: st.tuples(
            st.lists(elements, min_size=n, max_size=n), st.lists(elements, min_size=n, max_size=n)
        )
    )


@PROFILE
@given(samples)
def test_descriptive_statistics_are_ordered_and_bounded(values: list[float]) -> None:
    summary = stat.describe(values)
    slack = 1e-9 * (1.0 + max(abs(item) for item in values))
    low, high = min(values), max(values)
    assert summary.n == len(values)
    assert low - slack <= summary.q1 <= summary.median <= summary.q3 <= high + slack
    assert low - slack <= summary.mean <= high + slack
    assert low - slack <= summary.iqm <= high + slack
    assert summary.iqr == pytest.approx(summary.q3 - summary.q1)
    assert math.isnan(summary.sd) == (len(values) == 1)


@PROFILE
@given(samples, st.floats(0.5, 20.0), value)
def test_interquartile_mean_commutes_with_positive_affine_maps(
    values: list[float], scale: float, shift: float
) -> None:
    transformed = [scale * item + shift for item in values]
    expected = scale * stat.interquartile_mean(values) + shift
    tolerance = 1e-9 * (1.0 + abs(expected) + scale * max(abs(item) for item in values))
    assert stat.interquartile_mean(transformed) == pytest.approx(expected, abs=tolerance)


@PROFILE
@given(st.integers(1, 2000).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))))
def test_wilson_interval_brackets_the_estimate_inside_the_unit_interval(
    counts: tuple[int, int],
) -> None:
    successes, n = counts
    narrow = stat.wilson_interval(successes, n, 0.8)
    wide = stat.wilson_interval(successes, n, 0.99)
    assert 0.0 <= narrow.low <= narrow.estimate <= narrow.high <= 1.0
    assert wide.low <= narrow.low + 1e-12
    assert wide.high >= narrow.high - 1e-12
    assert (narrow.low == 0.0) == (successes == 0)
    assert (narrow.high == 1.0) == (successes == n)


@PROFILE
@given(st.lists(probability, min_size=1, max_size=40))
def test_holm_adjustment_is_conservative_monotone_and_order_preserving(
    p_values: list[float],
) -> None:
    result = stat.holm_bonferroni(p_values)
    adjusted = np.array(result.adjusted)
    raw = np.array(p_values)
    assert np.all(adjusted >= raw - 1e-15)
    assert np.all(adjusted <= 1.0)
    order = np.argsort(raw, kind="stable")
    assert np.all(np.diff(adjusted[order]) >= -1e-15)
    assert result.p_values == tuple(p_values)
    assert all(
        flag == (item <= 0.05) for flag, item in zip(result.rejected, result.adjusted, strict=True)
    )
    shuffled = stat.holm_bonferroni(p_values[::-1])
    assert shuffled.adjusted == pytest.approx(result.adjusted[::-1])


@PROFILE
@given(pairs(1, 30, st.booleans()))
def test_mcnemar_partitions_the_pairs_and_ignores_the_order(
    flags: tuple[list[bool], list[bool]],
) -> None:
    first, second = flags
    forward = stat.mcnemar_exact(first, second)
    backward = stat.mcnemar_exact(second, first)
    total = forward.both + forward.first_only + forward.second_only + forward.neither
    assert total == forward.n == len(first)
    assert forward.discordant == forward.first_only + forward.second_only
    assert (forward.first_only, forward.second_only) == (backward.second_only, backward.first_only)
    assert 0.0 <= forward.p_value <= 1.0
    assert forward.p_value == pytest.approx(backward.p_value)


@PROFILE
@given(pairs(1, 30))
def test_probability_of_improvement_is_complementary(
    sample: tuple[list[float], list[float]],
) -> None:
    first, second = sample
    forward = stat.probability_of_improvement(first, second)
    assert 0.0 <= forward <= 1.0
    assert forward + stat.probability_of_improvement(second, first) == pytest.approx(1.0)
    assert stat.probability_of_improvement(first, first) == pytest.approx(0.5)


@PROFILE
@given(pairs(1, EXACT_SIZE))
def test_exact_paired_tests_flip_sign_but_not_significance_when_the_samples_swap(
    sample: tuple[list[float], list[float]],
) -> None:
    first, second = sample
    forward = stat.mean_difference_test(first, second, 1, **RESAMPLES)
    backward = stat.mean_difference_test(second, first, 1, **RESAMPLES)
    assert forward.permutation_method == "exact"
    assert forward.mean_difference == pytest.approx(-backward.mean_difference)
    assert forward.p_value == pytest.approx(backward.p_value)
    assert 0.0 < forward.p_value <= 1.0
    assert forward.ci_low <= forward.ci_high
    assert forward.ci_low <= forward.mean_difference + 1e-9
    assert forward.mean_difference <= forward.ci_high + 1e-9


@PROFILE
@given(pairs(1, EXACT_SIZE, st.sampled_from([-1.0, 0.0, 1.0, 2.0])))
def test_rank_based_tests_survive_ties_and_zero_differences(
    sample: tuple[list[float], list[float]],
) -> None:
    first, second = sample
    shift = stat.location_shift_test(first, second)
    median = stat.median_difference_test(first, second)
    reverse = stat.median_difference_test(second, first)
    for p_value in (
        shift.wilcoxon_pratt.p_value,
        shift.wilcoxon_wilcox.p_value,
        shift.wilcoxon_zsplit.p_value,
        median.p_value,
    ):
        assert 0.0 <= p_value <= 1.0
    low, high = shift.hodges_lehmann.ci_low, shift.hodges_lehmann.ci_high
    assert low <= shift.hodges_lehmann.estimate <= high
    if shift.profile.n_zero == len(first):
        assert math.isnan(shift.rank_biserial)
    else:
        assert -1.0 <= shift.rank_biserial <= 1.0
    assert median.ci_low <= median.median_difference <= median.ci_high
    assert median.n_positive + median.n_negative + median.n_zero_dropped == len(first)
    assert median.p_value == pytest.approx(reverse.p_value)


@PROFILE
@given(ties)
def test_identical_samples_give_no_evidence_of_a_difference(values: list[float]) -> None:
    assert stat.mcnemar_exact(np.array(values) > 0, np.array(values) > 0).p_value == 1.0
    assert stat.median_difference_test(values, values).p_value == 1.0
    assert stat.location_shift_test(values, values).wilcoxon_pratt.p_value == 1.0
    outcome = stat.mean_difference_test(values, values, 3, **RESAMPLES)
    assert outcome.mean_difference == 0.0
    assert outcome.p_value == 1.0
    assert stat.seed_paired_comparison(values, values, 3, **RESAMPLES).sign_flip_p_value == 1.0


@PROFILE
@given(pairs(2, 12), st.integers(0, 2**32))
def test_bootstrap_procedures_are_seeded_and_ordered(
    sample: tuple[list[float], list[float]], seed: int
) -> None:
    first, second = sample
    once = stat.paired_bootstrap(first, second, seed, n_bootstrap=100)
    again = stat.paired_bootstrap(first, second, seed, n_bootstrap=100)
    assert once == again
    groups = stat.independent_seed_groups(first, second, seed, n_bootstrap=100)
    assert groups.ci_low <= groups.ci_high
    # With every value tied the rank statistic is undefined and scipy reports NaN or 1.
    if len(set(first) | set(second)) > 1:
        assert 0.0 <= groups.mann_whitney_p_value <= 1.0
    assert 0.0 <= groups.probability_of_improvement <= 1.0
    seeds = stat.seed_level_bootstrap({"a": first, "b": second}, seed, n_bootstrap=100)
    assert seeds == stat.seed_level_bootstrap({"a": first, "b": second}, seed, n_bootstrap=100)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_every_entry_point_rejects_non_finite_samples(bad: float) -> None:
    clean = [0.0, 1.0, 2.0]
    tainted = [0.0, bad, 2.0]
    for call in (
        lambda: stat.describe(tainted),
        lambda: stat.interquartile_mean(tainted),
        lambda: stat.mcnemar_exact(tainted, clean),
        lambda: stat.paired_t_test(tainted, clean),
        lambda: stat.median_difference_test(tainted, clean),
        lambda: stat.location_shift_test(clean, tainted),
        lambda: stat.mean_difference_test(tainted, clean, 1),
        lambda: stat.paired_bootstrap(clean, tainted, 1),
        lambda: stat.independent_seed_groups(tainted, clean, 1),
        lambda: stat.holm_bonferroni(tainted),
    ):
        with pytest.raises((ValueError, TypeError)):
            call()


@PROFILE
@given(
    st.lists(st.integers(1, 5000), min_size=1, max_size=15, unique=True).map(sorted),
    st.data(),
)
def test_learning_curve_summaries_stay_inside_the_data(
    steps: list[int], data: st.DataObject
) -> None:
    rates = data.draw(st.lists(probability, min_size=len(steps), max_size=len(steps)))
    area = learning_curve_auc(steps, rates)
    assert min(rates) - 1e-12 <= area <= max(rates) + 1e-12
    reached = [steps_to_threshold(steps, rates, level) for level in (0.1, 0.5, 0.9)]
    finite = [item for item in reached if item is not None]
    assert finite == sorted(finite)
    assert all(item in steps for item in finite)
    if reached[1] is None:
        assert reached[2] is None
