from __future__ import annotations

import math

import pytest

from aero_rlmpc.evaluation.statistics import independent_seed_groups


def test_identical_seed_groups_do_not_warn_and_leave_welch_undefined() -> None:
    result = independent_seed_groups([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], 0, n_bootstrap=50)
    assert math.isnan(result.welch_t)
    assert math.isnan(result.welch_p_value)
    assert result.difference == 0.0
    assert (result.ci_low, result.ci_high) == (0.0, 0.0)
    p_value = result.mann_whitney_p_value
    assert math.isnan(p_value) or p_value == pytest.approx(1.0)


def test_one_constant_group_still_gives_a_welch_test() -> None:
    result = independent_seed_groups([1.0, 1.0, 1.0], [0.0, 0.5, 1.0], 0, n_bootstrap=50)
    assert not math.isnan(result.welch_p_value)
    assert result.difference == pytest.approx(0.5)
