from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aero_rlmpc.evaluation.learning import (
    AGGREGATE_COLUMNS,
    CURVE_COLUMNS,
    SUMMARY_COLUMNS,
    aggregate_curves,
    curve_summary_table,
    learning_curve_auc,
    read_learning_curve,
    steps_to_threshold,
    summarize_curve,
)
from aero_rlmpc.utils.config import ConfigError

STEPS = [0, 25_000, 50_000, 75_000, 100_000]


def make_curve(success: list[float], steps: list[int] | None = None) -> pd.DataFrame:
    grid = STEPS[: len(success)] if steps is None else steps
    return pd.DataFrame(
        {
            "timesteps": grid,
            "episodes": 10,
            "success_rate": success,
            "mean_return": 0.0,
            "mean_episode_length": 100.0,
            "seed_first": 50_000,
            "seed_last": 50_009,
        },
        columns=list(CURVE_COLUMNS),
    )


def test_curve_columns_match_the_training_callback() -> None:
    from aero_rlmpc.training.callbacks import CURVE_COLUMNS as TRAINING_COLUMNS

    assert CURVE_COLUMNS == TRAINING_COLUMNS


def test_read_learning_curve_sorts_and_keeps_the_last_duplicate(tmp_path: Path) -> None:
    frame = make_curve([0.1, 0.2, 0.9, 0.5], [0, 25_000, 50_000, 25_000])
    path = tmp_path / "learning_curve.csv"
    frame.to_csv(path, index=False, encoding="utf-8")
    curve = read_learning_curve(path)
    assert list(curve["timesteps"]) == [0, 25_000, 50_000]
    assert list(curve["success_rate"]) == [0.1, 0.5, 0.9]
    assert list(curve.index) == [0, 1, 2]


def test_read_learning_curve_rejects_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        read_learning_curve(tmp_path / "missing.csv")
    wrong = tmp_path / "wrong.csv"
    wrong.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="columns must be"):
        read_learning_curve(wrong)
    empty = tmp_path / "empty.csv"
    empty.write_text(",".join(CURVE_COLUMNS) + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="no evaluations"):
        read_learning_curve(empty)


def test_steps_to_threshold_is_the_first_step_at_or_above() -> None:
    assert steps_to_threshold(STEPS, [0.0, 0.5, 0.8, 0.7, 0.9], 0.8) == 50_000
    assert steps_to_threshold(STEPS, [0.9, 0.0, 0.0, 0.0, 0.0], 0.9) == 0
    assert steps_to_threshold(STEPS, [0.0, 0.1, 0.2, 0.3, 0.79], 0.8) is None
    assert steps_to_threshold(STEPS, [0.0, 0.1, 0.2, 0.3, 1.0], 1) == 100_000


@pytest.mark.parametrize(
    ("threshold", "error"),
    [(0.0, ValueError), (1.5, ValueError), ("0.5", TypeError), (True, TypeError)],
)
def test_steps_to_threshold_validates_the_threshold(threshold: Any, error: type[Exception]) -> None:
    with pytest.raises(error, match="threshold"):
        steps_to_threshold(STEPS, [0.0] * 5, threshold)


@pytest.mark.parametrize(
    ("steps", "values", "match"),
    [
        ([], [], "non-empty"),
        ([[0, 1]], [[0.0, 1.0]], "one-dimensional"),
        ([0, 1], [0.0], "must match"),
        ([0, math.nan], [0.0, 1.0], "finite"),
        ([0, 1], [0.0, math.inf], "finite"),
        ([0, 0], [0.0, 1.0], "strictly increasing"),
        ([1, 0], [0.0, 1.0], "strictly increasing"),
    ],
)
def test_curves_are_validated(steps: Any, values: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        learning_curve_auc(steps, values)
    with pytest.raises(ValueError, match=match):
        steps_to_threshold(steps, values, 0.5)


def test_auc_hand_computed() -> None:
    assert learning_curve_auc([0, 10], [0.0, 1.0]) == pytest.approx(0.5)
    assert learning_curve_auc([0, 10, 30], [0.0, 1.0, 1.0]) == pytest.approx((5 + 20) / 30)
    assert learning_curve_auc(STEPS, [0.0, 0.2, 0.4, 0.8, 1.0]) == pytest.approx(
        (0.1 + 0.3 + 0.6 + 0.9) / 4
    )


def test_auc_is_the_constant_for_a_constant_curve_and_normalized_by_the_range() -> None:
    assert learning_curve_auc(STEPS, [0.7] * 5) == pytest.approx(0.7)
    assert learning_curve_auc([100, 200, 400], [0.3] * 3) == pytest.approx(0.3)
    unequal = learning_curve_auc([0, 1, 10], [0.0, 1.0, 0.0])
    assert unequal == pytest.approx((0.5 + 4.5) / 10)


def test_auc_of_a_single_evaluation_is_its_value() -> None:
    assert learning_curve_auc([5], [0.25]) == 0.25


def test_auc_matches_numpy_trapezoid() -> None:
    rng = np.random.default_rng(0)
    steps = np.cumsum(rng.integers(1, 5, 12)).astype(float)
    values = rng.random(12)
    assert learning_curve_auc(steps, values) == pytest.approx(
        np.trapezoid(values, steps) / (steps[-1] - steps[0])
    )


def test_summarize_curve() -> None:
    summary = summarize_curve(make_curve([0.0, 0.5, 0.9, 0.6, 0.7]), 0.9)
    assert summary.n_evaluations == 5
    assert summary.final_step == 100_000
    assert summary.final_success == 0.7
    assert summary.peak_success == 0.9
    assert summary.steps_to_threshold == 50_000
    assert summary.auc == pytest.approx(learning_curve_auc(STEPS, [0.0, 0.5, 0.9, 0.6, 0.7]))


def test_curve_summary_table_marks_censored_runs() -> None:
    table = curve_summary_table(
        {2: make_curve([0.0, 0.1, 0.2, 0.3, 0.4]), 0: make_curve([0.0, 0.9, 1.0, 1.0, 1.0])}, 0.8
    )
    assert tuple(table.columns) == SUMMARY_COLUMNS
    assert list(table["training_seed"]) == [0, 2]
    assert table["steps_to_threshold"][0] == 25_000
    assert math.isnan(table["steps_to_threshold"][1])
    assert list(table["reached_threshold"]) == [True, False]
    assert table["reached_threshold"].dtype == bool


def test_aggregate_curves_mean_sd_and_interval() -> None:
    curves = {
        0: make_curve([0.0, 0.2, 0.4, 0.6, 0.8]),
        1: make_curve([0.2, 0.4, 0.6, 0.8, 1.0]),
        2: make_curve([0.1, 0.3, 0.5, 0.7, 0.9]),
    }
    table = aggregate_curves(curves, 0, n_bootstrap=2500)
    assert tuple(table.columns) == AGGREGATE_COLUMNS
    assert list(table["timesteps"]) == STEPS
    assert list(table["n_seeds"]) == [3] * 5
    np.testing.assert_allclose(table["mean"], [0.1, 0.3, 0.5, 0.7, 0.9])
    np.testing.assert_allclose(table["sd"], [0.1] * 5)
    assert (table["ci_low"] <= table["mean"]).all()
    assert (table["mean"] <= table["ci_high"]).all()
    assert (table["ci_low"] >= 0.0).all()
    again = aggregate_curves(curves, 0, n_bootstrap=2500)
    pd.testing.assert_frame_equal(table, again)


def test_aggregate_curves_single_seed_and_other_column() -> None:
    curve = make_curve([0.0, 0.5])
    curve["mean_return"] = [-5.0, 3.0]
    table = aggregate_curves({4: curve}, np.random.default_rng(1), "mean_return", n_bootstrap=1500)
    assert list(table["mean"]) == [-5.0, 3.0]
    assert list(table["ci_low"]) == [-5.0, 3.0]
    assert list(table["ci_high"]) == [-5.0, 3.0]
    assert table["sd"].isna().all()


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"column": "seed_first"}, ValueError, "column"),
        ({"n_bootstrap": 0}, ValueError, "n_bootstrap"),
        ({"n_bootstrap": True}, ValueError, "n_bootstrap"),
        ({"confidence": 1.0}, ValueError, "confidence"),
        ({"confidence": "0.9"}, TypeError, "confidence"),
    ],
)
def test_aggregate_curves_validation(
    kwargs: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        aggregate_curves({0: make_curve([0.0, 1.0])}, 0, **kwargs)


def test_aggregate_curves_requires_curves_on_one_grid() -> None:
    with pytest.raises(ValueError, match="at least one"):
        aggregate_curves({}, 0)
    with pytest.raises(ValueError, match="different evaluation steps"):
        aggregate_curves({0: make_curve([0.0, 1.0]), 1: make_curve([0.0, 1.0], [0, 10])}, 0)
