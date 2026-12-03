from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize_scalar

from aero_rlmpc.evaluation.statistics import (
    holm_bonferroni,
    noninferiority_paired_proportions,
)


def flags(n: int, only_first: int, only_second: int, both: int = 0) -> tuple[Any, Any]:
    first = [True] * only_first + [False] * only_second + [True] * both
    second = [False] * only_first + [True] * only_second + [True] * both
    padding = [False] * (n - len(first))
    return np.array(first + padding), np.array(second + padding)


def score_z(b: int, c: int, n: int, margin: float) -> float:
    neither = n - b - c

    def negative_log_likelihood(q: float) -> float:
        first_only, none = q + margin, 1.0 - 2.0 * q - margin
        if q <= 0.0 or first_only <= 0.0 or none <= 0.0:
            return 1e9
        return -(b * math.log(first_only) + c * math.log(q) + neither * math.log(none))

    q = minimize_scalar(
        negative_log_likelihood,
        bounds=(1e-12, (1.0 - margin) / 2.0 - 1e-12),
        method="bounded",
        options={"xatol": 1e-13},
    ).x
    return (b - c - n * margin) / math.sqrt(n * (2.0 * q + margin - margin**2))


def test_margin_is_required_and_has_no_default() -> None:
    first, second = flags(100, 3, 2)
    with pytest.raises(ValueError, match="margin is required"):
        noninferiority_paired_proportions(first, second, margin=None)
    with pytest.raises(TypeError, match="missing 1 required keyword-only argument"):
        noninferiority_paired_proportions(first, second)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"margin": 0.0}, ValueError, "margin must lie in"),
        ({"margin": 1.0}, ValueError, "margin must lie in"),
        ({"margin": -0.02}, ValueError, "margin must lie in"),
        ({"margin": math.nan}, ValueError, "margin must lie in"),
        ({"margin": "0.02"}, TypeError, "margin must be a number"),
        ({"margin": True}, TypeError, "margin must be a number"),
        ({"margin": 0.02, "alpha": 0.0}, ValueError, "alpha must be"),
        ({"margin": 0.02, "alpha": 0.5}, ValueError, "alpha must be"),
        ({"margin": 0.02, "alpha": True}, ValueError, "alpha must be"),
        ({"margin": 0.02, "alpha": "a"}, ValueError, "alpha must be"),
    ],
)
def test_margin_and_alpha_validation(
    kwargs: dict[str, Any], error: type[Exception], match: str
) -> None:
    first, second = flags(100, 3, 2)
    with pytest.raises(error, match=match):
        noninferiority_paired_proportions(first, second, **kwargs)


def test_paired_inputs_are_checked() -> None:
    with pytest.raises(ValueError, match="differ in length"):
        noninferiority_paired_proportions([True, False], [True], margin=0.05)
    with pytest.raises(ValueError, match="booleans or 0/1"):
        noninferiority_paired_proportions([0.3, 0.1], [0, 1], margin=0.05)


def test_no_discordant_pairs_hand_computed() -> None:
    first, second = flags(200, 0, 0, both=4)
    result = noninferiority_paired_proportions(first, second, margin=0.02)
    assert result.z == pytest.approx(-math.sqrt(200 * 0.02 / 0.98))
    assert result.p_value == pytest.approx(float(stats.norm.cdf(-math.sqrt(200 * 0.02 / 0.98))))
    assert result.noninferior is True
    assert result.discordant == 0
    assert result.difference == 0.0
    assert result.wald_upper == 0.0
    assert (result.treatment_rate, result.control_rate) == (0.02, 0.02)
    smaller = noninferiority_paired_proportions(*flags(100, 0, 0), margin=0.02)
    assert smaller.noninferior is False


@pytest.mark.parametrize(
    ("n", "b", "c", "margin"),
    [(100, 5, 1, 0.05), (200, 10, 8, 0.03), (60, 1, 8, 0.1), (500, 20, 20, 0.02), (50, 0, 3, 0.1)],
)
def test_score_statistic_matches_numerical_constrained_maximum_likelihood(
    n: int, b: int, c: int, margin: float
) -> None:
    result = noninferiority_paired_proportions(*flags(n, b, c), margin=margin)
    assert result.z == pytest.approx(score_z(b, c, n, margin), rel=1e-6)
    assert result.p_value == pytest.approx(float(stats.norm.cdf(result.z)))
    assert result.method == "tango_score"


def test_wald_upper_bound_hand_computed() -> None:
    result = noninferiority_paired_proportions(*flags(100, 5, 1), margin=0.05)
    assert result.difference == pytest.approx(0.04)
    standard_error = math.sqrt(6 - 16 / 100) / 100
    assert result.wald_upper == pytest.approx(0.04 + stats.norm.ppf(0.975) * standard_error)
    assert (result.treatment_only, result.control_only, result.discordant) == (5, 1, 6)
    assert (result.n, result.margin, result.alpha) == (100, 0.05, 0.025)


def test_direction_larger_margin_and_worse_treatment() -> None:
    base = noninferiority_paired_proportions(*flags(200, 6, 6), margin=0.05)
    wider = noninferiority_paired_proportions(*flags(200, 6, 6), margin=0.08)
    worse = noninferiority_paired_proportions(*flags(200, 12, 6), margin=0.05)
    better = noninferiority_paired_proportions(*flags(200, 2, 6), margin=0.05)
    assert wider.p_value < base.p_value < worse.p_value
    assert better.p_value < base.p_value
    assert better.difference < 0.0 < worse.difference


def test_alpha_controls_the_decision() -> None:
    first, second = flags(200, 6, 6)
    strict = noninferiority_paired_proportions(first, second, margin=0.05, alpha=0.001)
    loose = noninferiority_paired_proportions(first, second, margin=0.05, alpha=0.2)
    assert strict.noninferior is False
    assert loose.noninferior is True
    assert strict.p_value == loose.p_value


def test_type_one_error_is_controlled_on_the_margin_boundary() -> None:
    rng = np.random.default_rng(20)
    n, margin, repetitions = 200, 0.05, 2000
    for control_only in (0.0, 0.02, 0.05):
        cells = rng.multinomial(
            n,
            [control_only + margin, control_only, 1 - 2 * control_only - margin],
            size=repetitions,
        )
        rejected = np.mean(
            [
                noninferiority_paired_proportions(
                    *flags(n, int(b), int(c)), margin=margin
                ).noninferior
                for b, c, _ in cells
            ]
        )
        assert rejected <= 0.04


def test_power_is_high_when_the_treatment_is_not_worse() -> None:
    rng = np.random.default_rng(21)
    n, repetitions = 400, 300
    cells = rng.multinomial(n, [0.03, 0.03, 0.94], size=repetitions)
    rejected = np.mean(
        [
            noninferiority_paired_proportions(*flags(n, int(b), int(c)), margin=0.05).noninferior
            for b, c, _ in cells
        ]
    )
    assert rejected > 0.8


def test_result_serializes() -> None:
    document = noninferiority_paired_proportions(*flags(100, 5, 1), margin=0.05).to_dict()
    assert json.loads(json.dumps(document)) == document
    assert document["method"] == "tango_score"


def independent_holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def test_holm_hand_computed() -> None:
    result = holm_bonferroni([0.01, 0.04, 0.03])
    assert result.adjusted == (pytest.approx(0.03), pytest.approx(0.06), pytest.approx(0.06))
    assert result.rejected == (True, False, False)
    assert result.p_values == (0.01, 0.04, 0.03)
    assert result.alpha == 0.05
    five = holm_bonferroni([0.001, 0.008, 0.012, 0.2, 0.9], alpha=0.05)
    assert five.adjusted == (
        pytest.approx(0.005),
        pytest.approx(0.032),
        pytest.approx(0.036),
        pytest.approx(0.4),
        pytest.approx(0.9),
    )
    assert five.rejected == (True, True, True, False, False)


def test_holm_matches_an_independent_implementation() -> None:
    rng = np.random.default_rng(22)
    for size in (1, 2, 5, 12):
        p_values = rng.random(size).tolist()
        result = holm_bonferroni(p_values)
        assert list(result.adjusted) == pytest.approx(independent_holm(p_values))
        assert all(a >= p for a, p in zip(result.adjusted, p_values, strict=True))


def test_holm_caps_at_one_handles_ties_and_boundaries() -> None:
    assert holm_bonferroni([0.9, 0.8]).adjusted == (1.0, 1.0)
    assert holm_bonferroni([0.02, 0.02, 0.02]).adjusted == (
        pytest.approx(0.06),
        pytest.approx(0.06),
        pytest.approx(0.06),
    )
    zero = holm_bonferroni([0.0, 0.5])
    assert zero.adjusted == (0.0, 0.5)
    assert zero.rejected == (True, False)
    assert holm_bonferroni([0.05]).rejected == (True,)
    assert holm_bonferroni([0.05], alpha=0.01).rejected == (False,)


def test_holm_controls_the_family_wise_error_rate() -> None:
    rng = np.random.default_rng(23)
    any_rejection = np.mean([any(holm_bonferroni(rng.random(5)).rejected) for _ in range(4000)])
    assert any_rejection <= 0.06


@pytest.mark.parametrize(
    ("p_values", "alpha", "error", "match"),
    [
        ([], 0.05, ValueError, "needs at least 1 values"),
        ([0.5, 1.2], 0.05, ValueError, r"must lie in \[0, 1\]"),
        ([-0.1], 0.05, ValueError, r"must lie in \[0, 1\]"),
        ([math.nan], 0.05, ValueError, "must be finite"),
        ([0.5], 0.0, ValueError, "alpha must be"),
        ([0.5], 1.0, ValueError, "alpha must be"),
        ([0.5], True, ValueError, "alpha must be"),
    ],
)
def test_holm_validation(
    p_values: list[float], alpha: Any, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        holm_bonferroni(p_values, alpha)


def test_holm_result_serializes() -> None:
    document = holm_bonferroni([0.01, 0.2]).to_dict()
    assert json.loads(json.dumps(document))["rejected"] == [True, False]
