from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.controllers import Controller
from aero_rlmpc.evaluation.metrics import METRIC_COLUMNS
from aero_rlmpc.evaluation.runner import (
    ID_COLUMNS,
    RECORD_COLUMNS,
    EvaluationSpec,
    evaluate,
    paired_columns,
    read_records,
    records_to_frame,
    split_seeds,
    write_records,
)

HOVER = [0.5, 0.0]
TIMING_COLUMNS = ["step_time_mean", "step_time_p95", "solve_time_mean", "solve_time_p95"]


class Fixed(Controller):
    def __init__(self, action: ArrayLike = HOVER, diagnostics: dict[str, Any] | None = None):
        self.action = np.asarray(action, dtype=np.float64)
        self.diagnostics = {} if diagnostics is None else diagnostics
        self.reset_seeds: list[int | None] = []
        self.first_observations: list[NDArray[np.float64]] = []
        self._fresh = False

    def reset(self, seed: int | None = None) -> None:
        self.reset_seeds.append(seed)
        self._fresh = True

    def act(self, observation: ArrayLike) -> tuple[NDArray[np.float64], dict[str, Any]]:
        if self._fresh:
            self.first_observations.append(np.array(observation))
            self._fresh = False
        return self.action, {**self.diagnostics, "ignored": 1}


def spec(controller: str = "fixed", seeds: tuple[int, ...] = (50000, 50001), **kwargs: Any):
    return EvaluationSpec(controller, kwargs.pop("split", "calm_nominal"), seeds, **kwargs)


def comparable(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(columns=TIMING_COLUMNS)


def test_split_seeds_follow_the_configured_ranges(fast_configs: Path) -> None:
    assert split_seeds("validation", 3) == (50000, 50001, 50002)
    assert split_seeds("calm_nominal") == tuple(range(500000, 500050))
    assert split_seeds("id_test", 200, fast_configs) == tuple(range(100000, 100200))


def test_split_seeds_refuse_train_unknown_and_bad_counts() -> None:
    with pytest.raises(ValueError, match="cannot be evaluated"):
        split_seeds("train")
    with pytest.raises(ValueError, match="unknown split"):
        split_seeds("mystery")
    for bad in (0, 51, -1):
        with pytest.raises(ValueError, match=r"n must lie in \[1, 50\]"):
            split_seeds("validation", bad)
    for bad_type in (True, 2.0, "2"):
        with pytest.raises(TypeError, match="n must be an integer"):
            split_seeds("validation", bad_type)  # type: ignore[arg-type]


def test_spec_normalizes_and_validates() -> None:
    item = EvaluationSpec("ppo", "id_test", [100000, 100001], training_seed=3)
    assert item.episode_seeds == (100000, 100001)
    assert item.training_seed == 3
    assert EvaluationSpec("c1", "id_test", (1,)).training_seed is None


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"controller": ""}, ValueError, "controller must be a non-empty string"),
        ({"controller": None}, ValueError, "controller must be a non-empty string"),
        ({"split": ""}, ValueError, "split must be a non-empty string"),
        ({"split": "train"}, ValueError, "cannot be evaluated"),
        ({"episode_seeds": "123"}, TypeError, "sequence of integers"),
        ({"episode_seeds": ()}, ValueError, "must not be empty"),
        ({"episode_seeds": (1, 1)}, ValueError, "must be unique"),
        ({"episode_seeds": (1.5,)}, TypeError, "seed must be an integer"),
        ({"episode_seeds": (-1,)}, ValueError, "seed must satisfy"),
        ({"training_seed": -2}, ValueError, "seed must satisfy"),
        ({"training_seed": True}, TypeError, "seed must be an integer"),
    ],
)
def test_spec_validation(kwargs: dict[str, Any], error: type[Exception], match: str) -> None:
    values: dict[str, Any] = {
        "controller": "c",
        "split": "id_test",
        "episode_seeds": (100000,),
    }
    values.update(kwargs)
    with pytest.raises(error, match=match):
        EvaluationSpec(**values)


def test_evaluate_returns_one_record_per_seed(fast_configs: Path) -> None:
    controller = Fixed()
    records = evaluate(lambda: controller, spec(training_seed=7), fast_configs)
    assert [item.episode_seed for item in records] == [50000, 50001]
    assert {item.controller for item in records} == {"fixed"}
    assert {item.training_seed for item in records} == {7}
    assert {item.split for item in records} == {"calm_nominal"}
    assert {item.wind_level for item in records} == {"calm"}
    assert controller.reset_seeds == [50000, 50001]
    first = records[0].metrics
    assert first.failure_category == "timeout"
    assert first.steps == 40
    assert first.duration == pytest.approx(2.0)
    assert first.control_effort == pytest.approx(0.0, abs=1e-12)
    assert first.control_smoothness == 0.0
    assert first.step_time_mean > 0.0
    assert math.isnan(first.touchdown_speed)
    assert math.isnan(first.fallback_count)


def test_evaluate_records_a_hard_touchdown(fast_configs: Path) -> None:
    records = evaluate(lambda: Fixed([0.0, 0.0]), spec(), fast_configs)
    metrics = records[0].metrics
    assert metrics.failure_category == "hard_touchdown"
    assert metrics.success is False
    assert metrics.touchdown_speed > 0.1
    assert metrics.terminal_speed > 0.1
    assert metrics.control_effort > 0.0


def test_evaluate_keeps_only_the_recorded_diagnostics(fast_configs: Path) -> None:
    diagnostics = {"solve_time": 0.25, "fallback_used": True}
    records = evaluate(lambda: Fixed(diagnostics=diagnostics), spec(), fast_configs)
    metrics = records[0].metrics
    assert metrics.solve_time_mean == pytest.approx(0.25)
    assert metrics.fallback_count == 40.0
    assert math.isnan(metrics.residual_mean_throttle)


def test_same_seed_gives_identical_records(fast_configs: Path) -> None:
    first = records_to_frame(evaluate(Fixed, spec(), fast_configs))
    second = records_to_frame(evaluate(Fixed, spec(), fast_configs))
    pd.testing.assert_frame_equal(comparable(first), comparable(second), check_exact=True)


def test_different_controllers_face_identical_conditions(fast_configs: Path) -> None:
    hover, other = Fixed(), Fixed([0.45, 0.1])
    evaluate(lambda: hover, spec("hover"), fast_configs)
    evaluate(lambda: other, spec("other"), fast_configs)
    assert hover.reset_seeds == other.reset_seeds == [50000, 50001]
    for left, right in zip(hover.first_observations, other.first_observations, strict=True):
        np.testing.assert_array_equal(left, right)
    assert not np.array_equal(hover.first_observations[0], hover.first_observations[1])


def test_evaluate_rejects_train_seeds_wrong_types_and_bad_factories(fast_configs: Path) -> None:
    with pytest.raises(ValueError, match="overlap the 'train' range"):
        evaluate(Fixed, spec(seeds=(3, 50000)), fast_configs)
    with pytest.raises(TypeError, match="spec must be EvaluationSpec"):
        evaluate(Fixed, "spec", fast_configs)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must return a Controller"):
        evaluate(lambda: object(), spec(), fast_configs)  # type: ignore[arg-type, return-value]


def test_configs_without_a_train_range_still_evaluate(fast_configs: Path, tmp_path: Path) -> None:
    configs = tmp_path / "configs"
    shutil.copytree(fast_configs, configs)
    path = configs / "env" / "splits.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    del document["seed_splits"]["train"]
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    records = evaluate(Fixed, spec(seeds=(3,)), configs)
    assert [item.episode_seed for item in records] == [3]


def test_frame_has_stable_columns_and_dtypes(fast_configs: Path) -> None:
    frame = records_to_frame(evaluate(Fixed, spec(training_seed=2), fast_configs))
    assert tuple(frame.columns) == RECORD_COLUMNS
    assert (*ID_COLUMNS, *METRIC_COLUMNS) == RECORD_COLUMNS
    assert len(frame) == 2
    assert frame["success"].dtype == bool
    assert frame["steps"].dtype == np.int64
    assert frame["episode_seed"].dtype == np.int64
    assert str(frame["training_seed"].dtype) == "Int64"
    assert frame["fallback_count"].dtype == np.float64
    assert list(frame["failure_category"]) == ["timeout", "timeout"]


def test_empty_frame_and_missing_training_seed(fast_configs: Path) -> None:
    empty = records_to_frame([])
    assert tuple(empty.columns) == RECORD_COLUMNS
    assert empty.empty
    frame = records_to_frame(evaluate(Fixed, spec(seeds=(50000,)), fast_configs))
    assert frame["training_seed"].isna().all()


def test_csv_round_trip_preserves_values_nan_and_dtypes(fast_configs: Path, tmp_path: Path) -> None:
    records = evaluate(Fixed, spec(training_seed=4), fast_configs) + evaluate(
        lambda: Fixed([0.0, 0.0]), spec("crash"), fast_configs
    )
    frame = records_to_frame(records)
    path = write_records(frame, tmp_path / "nested" / "records.csv")
    assert path.read_bytes().count(b"\r") == 0
    loaded = read_records(path)
    pd.testing.assert_frame_equal(loaded, frame, check_exact=True)
    assert loaded["touchdown_speed"].isna().sum() == 2
    assert loaded["training_seed"].isna().sum() == 2


def test_csv_round_trip_of_an_empty_frame(tmp_path: Path) -> None:
    path = write_records(records_to_frame([]), tmp_path / "empty.csv")
    pd.testing.assert_frame_equal(read_records(path), records_to_frame([]))


def test_csv_preserves_full_float_precision(fast_configs: Path, tmp_path: Path) -> None:
    frame = records_to_frame(evaluate(Fixed, spec(), fast_configs))
    frame.loc[0, "terminal_miss"] = 0.1 + 0.2
    frame.loc[1, "terminal_miss"] = 1 / 3
    loaded = read_records(write_records(frame, tmp_path / "precise.csv"))
    assert list(loaded["terminal_miss"]) == [0.1 + 0.2, 1 / 3]


def test_write_and_read_check_columns(fast_configs: Path, tmp_path: Path) -> None:
    frame = records_to_frame(evaluate(Fixed, spec(), fast_configs))
    with pytest.raises(ValueError, match="frame: columns must be"):
        write_records(frame.drop(columns=["steps"]), tmp_path / "bad.csv")
    path = tmp_path / "bad_read.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns must be"):
        read_records(path)


def test_paired_columns_align_on_episode_seed(fast_configs: Path) -> None:
    left = records_to_frame(evaluate(Fixed, spec("a"), fast_configs))
    right = records_to_frame(evaluate(lambda: Fixed([0.0, 0.0]), spec("b"), fast_configs))
    first, second = paired_columns(left, right.iloc[::-1], "terminal_speed")
    np.testing.assert_array_equal(first, left["terminal_speed"].to_numpy())
    np.testing.assert_array_equal(second, right["terminal_speed"].to_numpy())
    flags, _ = paired_columns(left, right, "success")
    assert flags.dtype == np.float64


def test_paired_columns_reject_misaligned_or_ambiguous_frames(fast_configs: Path) -> None:
    left = records_to_frame(evaluate(Fixed, spec("a"), fast_configs))
    other = records_to_frame(evaluate(Fixed, spec("b", seeds=(50000, 50002)), fast_configs))
    with pytest.raises(ValueError, match="same episode seeds"):
        paired_columns(left, other, "terminal_speed")
    with pytest.raises(ValueError, match="repeats episode seeds"):
        paired_columns(pd.concat([left, left]), left, "terminal_speed")
    with pytest.raises(ValueError, match="unknown column"):
        paired_columns(left, left, "nonsense")
    with pytest.raises(ValueError, match="first: columns must be"):
        paired_columns(left.drop(columns=["steps"]), left, "terminal_speed")
