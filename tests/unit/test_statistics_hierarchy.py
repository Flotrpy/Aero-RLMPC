from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
from scipy import stats

from aero_rlmpc.evaluation.statistics import (
    hierarchical_bootstrap,
    independent_seed_groups,
    interquartile_mean,
    min_attainable_p_mann_whitney,
    min_attainable_p_signed_rank,
    paired_bootstrap,
    probability_of_improvement,
    seed_level_bootstrap,
    seed_paired_comparison,
    wilcoxon_signed_rank,
)


def test_paired_bootstrap_point_estimates_and_reproducibility() -> None:
    rng = np.random.default_rng(0)
    x, y = rng.normal(1.0, 1.0, size=60), rng.normal(0.5, 1.0, size=60)
    result = paired_bootstrap(x, y, 4, n_bootstrap=800)
    assert result.n == 60
    assert result.mean_first == pytest.approx(float(np.mean(x)))
    assert result.mean_second == pytest.approx(float(np.mean(y)))
    assert result.difference == pytest.approx(float(np.mean(x) - np.mean(y)))
    assert result == paired_bootstrap(x, y, np.random.default_rng(4), n_bootstrap=800)
    assert result != paired_bootstrap(x, y, 5, n_bootstrap=800)
    assert result.first_low < result.mean_first < result.first_high
    assert result.second_low < result.mean_second < result.second_high
    assert result.difference_low < result.difference < result.difference_high


def test_paired_bootstrap_applies_the_same_indices_to_both_controllers() -> None:
    x = np.random.default_rng(1).normal(size=40)
    same = paired_bootstrap(x, x, 0, n_bootstrap=300)
    assert (same.difference_low, same.difference_high) == (0.0, 0.0)
    assert (same.first_low, same.first_high) == (same.second_low, same.second_high)
    shifted = paired_bootstrap(x + 0.25, x, 0, n_bootstrap=300)
    assert shifted.difference_low == pytest.approx(0.25)
    assert shifted.difference_high == pytest.approx(0.25)
    assert shifted.first_high - shifted.first_low > 0.1


def test_paired_bootstrap_is_narrower_than_independent_resampling_for_correlated_pairs() -> None:
    rng = np.random.default_rng(2)
    shared = rng.normal(size=80)
    first, second = shared + 0.1 * rng.normal(size=80), shared + 0.1 * rng.normal(size=80)
    result = paired_bootstrap(first, second, 0, n_bootstrap=2000)
    independent_width = 2 * 1.96 * math.sqrt(np.var(first) / 80 + np.var(second) / 80)
    assert result.difference_high - result.difference_low < 0.3 * independent_width


def test_paired_bootstrap_coverage_is_close_to_nominal() -> None:
    rng = np.random.default_rng(3)
    covered = 0
    for _ in range(300):
        shared = rng.normal(size=40)
        first = shared + 0.5 + rng.normal(size=40)
        second = shared + rng.normal(size=40)
        result = paired_bootstrap(first, second, rng, n_bootstrap=300)
        covered += result.difference_low <= 0.5 <= result.difference_high
    assert 0.90 <= covered / 300 <= 0.99


def test_paired_bootstrap_processes_large_samples_in_chunks() -> None:
    x = np.random.default_rng(4).normal(size=3000)
    result = paired_bootstrap(x, np.zeros(3000), 0, n_bootstrap=1500)
    half_width = (result.first_high - result.first_low) / 2
    assert half_width == pytest.approx(1.96 * float(np.std(x)) / math.sqrt(3000), rel=0.15)


def test_paired_bootstrap_validation() -> None:
    with pytest.raises(ValueError, match="differ in length"):
        paired_bootstrap([1.0, 2.0], [1.0], 0)
    with pytest.raises(ValueError, match="n_bootstrap must be at least 1"):
        paired_bootstrap([1.0], [1.0], 0, n_bootstrap=0)
    with pytest.raises(ValueError, match="confidence must lie in"):
        paired_bootstrap([1.0], [1.0], 0, confidence=0.0)
    with pytest.raises(TypeError, match="rng must be a Generator"):
        paired_bootstrap([1.0], [1.0], "0")  # type: ignore[arg-type]


def test_seed_level_bootstrap_point_estimates() -> None:
    low = np.array([0.1, 0.2, 0.4, 0.3, 0.5])
    high = np.array([0.6, 0.9, 0.7, 0.8, 1.0])
    result = seed_level_bootstrap({"id_test": low, "ood_wind": high}, 0, n_bootstrap=500)
    pooled = np.concatenate([low, high])
    assert result.seeds_per_stratum == (("id_test", 5), ("ood_wind", 5))
    assert result.mean == pytest.approx(float(np.mean(pooled)))
    assert result.iqm == pytest.approx(interquartile_mean(pooled))
    assert result.mean_low < result.mean < result.mean_high
    assert result.iqm_low < result.iqm < result.iqm_high
    assert (result.n_bootstrap, result.confidence) == (500, 0.95)


def test_seed_level_bootstrap_resamples_within_strata() -> None:
    result = seed_level_bootstrap(
        {"a": [0.0, 0.0, 0.0, 0.0], "b": [10.0, 10.0, 10.0, 10.0]}, 0, n_bootstrap=200
    )
    assert (result.mean_low, result.mean_high) == (5.0, 5.0)
    assert (result.iqm_low, result.iqm_high) == (5.0, 5.0)


def test_seed_level_bootstrap_single_stratum_and_unequal_strata() -> None:
    values = np.random.default_rng(5).normal(size=10)
    single = seed_level_bootstrap(values, 3, n_bootstrap=400)
    wrapped = seed_level_bootstrap({"all": values}, 3, n_bootstrap=400)
    assert single == wrapped
    assert single.seeds_per_stratum == (("all", 10),)
    unequal = seed_level_bootstrap({"a": values[:4], "b": values[4:]}, 3, n_bootstrap=200)
    assert unequal.seeds_per_stratum == (("a", 4), ("b", 6))


def test_seed_level_bootstrap_matches_a_manual_replicate() -> None:
    values = np.array([0.2, 0.9, 0.4, 0.7, 0.1, 0.6, 0.3])
    result = seed_level_bootstrap(values, np.random.default_rng(8), n_bootstrap=1)
    draw = values[np.random.default_rng(8).integers(0, values.size, size=(1, values.size))][0]
    assert result.mean_low == result.mean_high == pytest.approx(float(np.mean(draw)))
    assert result.iqm_low == result.iqm_high == pytest.approx(interquartile_mean(draw))


def test_seed_level_bootstrap_interval_scale_and_reproducibility() -> None:
    values = np.random.default_rng(6).normal(size=40)
    result = seed_level_bootstrap(values, 1, n_bootstrap=3000)
    half_width = (result.mean_high - result.mean_low) / 2
    assert half_width == pytest.approx(1.96 * float(np.std(values)) / math.sqrt(40), rel=0.15)
    assert result == seed_level_bootstrap(values, np.random.default_rng(1), n_bootstrap=3000)
    more = seed_level_bootstrap(np.tile(values, 4), 1, n_bootstrap=3000)
    assert more.mean_high - more.mean_low < result.mean_high - result.mean_low


@pytest.mark.parametrize(
    ("per_seed", "error", "match"),
    [
        ({}, ValueError, "at least one stratum"),
        ({"a": []}, ValueError, "needs at least 1 values"),
        ({"a": [[1.0, 2.0]]}, ValueError, "one-dimensional"),
        ({"a": [1.0, math.nan]}, ValueError, "must be finite"),
    ],
)
def test_seed_level_bootstrap_validation(
    per_seed: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        seed_level_bootstrap(per_seed, 0)


def synthetic_levels(seeds: int, episodes: int, seed_sd: float, episode_sd: float, rng: Any):
    seed_effect = seed_sd * rng.normal(size=(seeds, 1))
    episode_effect = episode_sd * rng.normal(size=(1, episodes))
    return 1.0 + seed_effect + episode_effect + 0.1 * rng.normal(size=(seeds, episodes))


def test_hierarchical_bootstrap_is_labelled_as_a_sensitivity_analysis() -> None:
    rng = np.random.default_rng(7)
    learned = synthetic_levels(5, 40, 0.3, 0.5, rng)
    reference = np.zeros(40)
    result = hierarchical_bootstrap(learned, reference, 0, n_bootstrap=400)
    assert result.analysis == "sensitivity"
    assert result.mode == "paired_reference"
    assert (result.n_seeds_first, result.n_seeds_second, result.n_episodes) == (5, 5, 40)
    assert result.difference == pytest.approx(float(np.mean(learned)))
    assert result.ci_low < result.difference < result.ci_high
    assert result == hierarchical_bootstrap(learned, reference, 0, n_bootstrap=400)


def test_hierarchical_bootstrap_independent_groups_mode() -> None:
    rng = np.random.default_rng(9)
    first = synthetic_levels(5, 30, 0.3, 0.5, rng)
    second = synthetic_levels(8, 30, 0.3, 0.5, rng)
    result = hierarchical_bootstrap(first, second, 0, n_bootstrap=400)
    assert result.mode == "independent_groups"
    assert (result.n_seeds_first, result.n_seeds_second) == (5, 8)
    assert result.difference == pytest.approx(float(np.mean(first) - np.mean(second)))
    assert result.ci_low < result.difference < result.ci_high


def test_hierarchical_bootstrap_matches_manual_replicates() -> None:
    rng = np.random.default_rng(10)
    learned = synthetic_levels(4, 12, 0.3, 0.5, rng)
    reference = rng.normal(size=12)
    result = hierarchical_bootstrap(learned, reference, np.random.default_rng(2), n_bootstrap=1)
    manual = np.random.default_rng(2)
    seeds = manual.integers(0, 4, size=(1, 4))
    episodes = manual.integers(0, 12, size=(1, 4, 12))
    expected = np.mean((learned - reference)[seeds[0][:, None], episodes[0]])
    assert result.ci_low == result.ci_high == pytest.approx(float(expected))

    second = synthetic_levels(6, 12, 0.3, 0.5, rng)
    result = hierarchical_bootstrap(learned, second, np.random.default_rng(3), n_bootstrap=1)
    manual = np.random.default_rng(3)
    seeds_first = manual.integers(0, 4, size=(1, 4))
    episodes = manual.integers(0, 12, size=(1, 6, 12))
    seeds_second = manual.integers(0, 6, size=(1, 6))
    expected = np.mean(learned[seeds_first[0][:, None], episodes[0, :4]]) - np.mean(
        second[seeds_second[0][:, None], episodes[0]]
    )
    assert result.ci_low == result.ci_high == pytest.approx(float(expected))


def test_hierarchical_bootstrap_shares_episode_indices_across_controllers() -> None:
    profile = np.random.default_rng(11).normal(size=25)
    identical = np.tile(profile, (5, 1))
    result = hierarchical_bootstrap(identical, identical.copy(), 0, n_bootstrap=200)
    assert result.mode == "independent_groups"
    assert (result.ci_low, result.ci_high) == (0.0, 0.0)
    shifted = hierarchical_bootstrap(identical + 1.0, profile, 0, n_bootstrap=200)
    assert (shifted.ci_low, shifted.ci_high) == (pytest.approx(1.0), pytest.approx(1.0))


def test_hierarchical_bootstrap_adds_episode_variation_to_seed_variation() -> None:
    rng = np.random.default_rng(12)
    seed_means = 1.0 + 0.3 * rng.normal(size=6)
    constant_within_seed = np.repeat(seed_means[:, None], 30, axis=1)
    reference = np.zeros(30)
    seed_only = seed_level_bootstrap(seed_means, 0, n_bootstrap=4000)
    flat = hierarchical_bootstrap(constant_within_seed, reference, 0, n_bootstrap=4000)
    assert flat.ci_high - flat.ci_low == pytest.approx(
        seed_only.mean_high - seed_only.mean_low, rel=0.15
    )
    noisy = constant_within_seed + rng.normal(size=(6, 30))
    wider = hierarchical_bootstrap(noisy, reference, 0, n_bootstrap=4000)
    assert wider.ci_high - wider.ci_low > flat.ci_high - flat.ci_low


def test_hierarchical_bootstrap_processes_many_slots_in_chunks() -> None:
    data = np.random.default_rng(13).normal(size=(10, 300))
    result = hierarchical_bootstrap(data, np.zeros(300), 0, n_bootstrap=1500)
    assert result.ci_low < float(np.mean(data)) < result.ci_high


@pytest.mark.parametrize(
    ("first", "second", "match"),
    [
        ([1.0, 2.0], [1.0, 2.0], "non-empty"),
        (np.ones((2, 3)), np.ones(4), "same number of episodes"),
        (np.ones((2, 3)), np.ones((2, 4)), "same number of episodes"),
        (np.full((2, 3), math.nan), np.ones(3), "must be finite"),
        (np.ones((2, 3)), np.full(3, math.nan), "must be finite"),
    ],
)
def test_hierarchical_bootstrap_validation(first: Any, second: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        hierarchical_bootstrap(first, second, 0)


def test_minimum_attainable_p_values() -> None:
    assert min_attainable_p_signed_rank(5) == 0.0625
    assert min_attainable_p_signed_rank(10) == pytest.approx(2 / 1024)
    assert min_attainable_p_signed_rank(1) == 1.0
    assert min_attainable_p_mann_whitney(5, 5) == pytest.approx(2 / 252)
    assert min_attainable_p_mann_whitney(3, 3) == pytest.approx(0.1)
    assert min_attainable_p_mann_whitney(1, 1) == 1.0
    for call, args in (
        (min_attainable_p_signed_rank, (0,)),
        (min_attainable_p_mann_whitney, (0, 3)),
    ):
        with pytest.raises(ValueError, match="must be at least 1"):
            call(*args)
    with pytest.raises(TypeError, match="n must be an integer"):
        min_attainable_p_signed_rank(True)


def test_minimum_attainable_p_values_are_the_exact_test_minima() -> None:
    separated = seed_paired_comparison([1.0, 2.0, 3.0, 4.0, 5.0], 0.0, 0)
    assert separated.sign_flip_p_value == min_attainable_p_signed_rank(5)
    assert separated.wilcoxon_pratt.p_value == pytest.approx(min_attainable_p_signed_rank(5))
    ranks = independent_seed_groups([1, 2, 3, 4, 5], [6, 7, 8, 9, 10], 0, n_bootstrap=10)
    assert ranks.mann_whitney_p_value == pytest.approx(min_attainable_p_mann_whitney(5, 5))


def test_seed_paired_comparison_hand_computed() -> None:
    result = seed_paired_comparison([1.0, 2.0, 3.0, 4.0, 5.0], 0.0, 1, n_bootstrap=600)
    assert result.n_seeds == 5
    assert result.mean_difference == pytest.approx(3.0)
    assert result.permutation_method == "exact"
    assert result.sign_flip_p_value == pytest.approx(0.0625)
    assert result.min_attainable_p == 0.0625
    assert result.wilcoxon_pratt == wilcoxon_signed_rank([1.0, 2.0, 3.0, 4.0, 5.0], "pratt")
    assert result.ci_low <= 3.0 <= result.ci_high
    assert result.profile.n == 5
    assert result.confidence == 0.95


def test_seed_paired_comparison_references() -> None:
    learned = np.array([0.8, 0.9, 0.85, 0.95, 0.7, 0.9])
    scalar = seed_paired_comparison(learned, 0.8, 2, n_bootstrap=100)
    vector = seed_paired_comparison(learned, np.full(6, 0.8), 2, n_bootstrap=100)
    assert scalar == vector
    assert scalar.mean_difference == pytest.approx(float(np.mean(learned) - 0.8))
    assert scalar.profile.n_zero == 1
    with pytest.raises(ValueError, match="broadcast"):
        seed_paired_comparison(learned, [0.1, 0.2], 2)


def test_seed_paired_comparison_switches_to_monte_carlo_for_many_seeds() -> None:
    learned = np.random.default_rng(14).normal(0.5, 1.0, size=20)
    result = seed_paired_comparison(learned, 0.0, 3, n_bootstrap=100, n_permutations=500)
    assert result.permutation_method == "monte_carlo"
    assert 0.0 < result.sign_flip_p_value <= 1.0
    assert result.min_attainable_p == pytest.approx(2.0**-19)


def test_probability_of_improvement() -> None:
    assert probability_of_improvement([3, 5], [4, 1]) == pytest.approx(0.75)
    assert probability_of_improvement([1], [1]) == pytest.approx(0.5)
    assert probability_of_improvement([1, 2], [5, 6]) == 0.0
    rng = np.random.default_rng(15)
    x, y = rng.integers(0, 5, size=12), rng.integers(0, 5, size=9)
    expected = float(stats.mannwhitneyu(x, y).statistic) / (12 * 9)
    assert probability_of_improvement(x, y) == pytest.approx(expected)


def test_independent_groups_match_scipy() -> None:
    rng = np.random.default_rng(16)
    for first, second in (
        (rng.normal(0.5, 1.0, size=10), rng.normal(0.0, 1.5, size=12)),
        (rng.normal(size=5), rng.normal(1.0, 1.0, size=5)),
        (rng.integers(0, 4, size=8).astype(float), rng.integers(0, 4, size=7).astype(float)),
    ):
        result = independent_seed_groups(first, second, 0, n_bootstrap=100)
        rank = stats.mannwhitneyu(first, second, alternative="two-sided")
        welch = stats.ttest_ind(first, second, equal_var=False)
        assert result.mann_whitney_u == pytest.approx(float(rank.statistic))
        assert result.mann_whitney_p_value == pytest.approx(float(rank.pvalue))
        assert result.welch_t == pytest.approx(float(welch.statistic))
        assert result.welch_p_value == pytest.approx(float(welch.pvalue))
        assert result.welch_df == pytest.approx(float(welch.df))
        assert result.probability_of_improvement == pytest.approx(
            float(rank.statistic) / (first.size * second.size)
        )
        assert result.difference == pytest.approx(float(np.mean(first) - np.mean(second)))
        assert (result.n_first, result.n_second) == (first.size, second.size)
        assert result.min_attainable_p == pytest.approx(
            min_attainable_p_mann_whitney(first.size, second.size)
        )


def test_independent_groups_bootstrap_interval() -> None:
    rng = np.random.default_rng(17)
    first, second = rng.normal(1.0, 1.0, size=8), rng.normal(0.0, 1.0, size=8)
    result = independent_seed_groups(first, second, 5, n_bootstrap=2000)
    assert result.ci_low < result.difference < result.ci_high
    assert result == independent_seed_groups(
        first, second, np.random.default_rng(5), n_bootstrap=2000
    )
    assert result != independent_seed_groups(first, second, 6, n_bootstrap=2000)
    expected_half_width = 1.96 * math.sqrt(np.var(first) / 8 + np.var(second) / 8)
    assert (result.ci_high - result.ci_low) / 2 == pytest.approx(expected_half_width, rel=0.25)


def test_independent_groups_bootstrap_coverage() -> None:
    rng = np.random.default_rng(18)
    covered = 0
    for _ in range(300):
        first, second = rng.normal(0.5, 1.0, size=10), rng.normal(0.0, 1.0, size=10)
        result = independent_seed_groups(first, second, rng, n_bootstrap=300)
        covered += result.ci_low <= 0.5 <= result.ci_high
    assert 0.86 <= covered / 300 <= 0.99


def test_independent_groups_validation() -> None:
    with pytest.raises(ValueError, match="needs at least 2 values"):
        independent_seed_groups([1.0], [1.0, 2.0], 0)
    with pytest.raises(ValueError, match="needs at least 2 values"):
        independent_seed_groups([1.0, 2.0], [1.0], 0)


def test_hierarchy_results_serialize_to_json() -> None:
    rng = np.random.default_rng(19)
    data = rng.normal(size=(4, 10))
    for result in (
        paired_bootstrap(data[0], data[1], 0, n_bootstrap=20),
        seed_level_bootstrap(data[0], 0, n_bootstrap=20),
        hierarchical_bootstrap(data, data[0], 0, n_bootstrap=20),
        seed_paired_comparison(data[0], 0.0, 0, n_bootstrap=20),
        independent_seed_groups(data[0], data[1], 0, n_bootstrap=20),
    ):
        document = result.to_dict()
        assert all(isinstance(key, str) for key in document)
        assert isinstance(json.loads(json.dumps(document)), dict)
