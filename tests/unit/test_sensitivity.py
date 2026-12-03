from __future__ import annotations

import math
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.controllers import Controller
from aero_rlmpc.envs import LandingConfig, load_env_config
from aero_rlmpc.evaluation.runner import EvaluationSpec, evaluate, records_to_frame, split_seeds
from aero_rlmpc.evaluation.sensitivity import (
    DEFAULT_D_PAD,
    DEFAULT_V_SOFT,
    SENSITIVITY_COLUMNS,
    ThresholdSet,
    frozen_thresholds,
    rescore,
    rescore_success,
    threshold_grid,
)

LANDING = LandingConfig()


class Descender(Controller):
    def __init__(self, speed: float) -> None:
        self.speed = speed

    def reset(self, seed: int | None = None) -> None:
        return None

    def act(self, observation: ArrayLike) -> tuple[NDArray[np.float64], dict[str, Any]]:
        obs = np.asarray(observation)
        tilt = np.clip(-(0.05 * obs[0] + 0.3 * obs[2]), -0.3, 0.3)
        throttle = np.clip(0.5 - 2.0 * (obs[3] + self.speed), 0.0, 1.0)
        torque = np.clip(-8.0 * (obs[4] - tilt) - 4.0 * obs[5], -1.0, 1.0)
        return np.array([throttle, torque]), {}


class Fixed(Controller):
    def __init__(self, *action: float) -> None:
        self.action = np.array(action)

    def reset(self, seed: int | None = None) -> None:
        return None

    def act(self, observation: ArrayLike) -> tuple[NDArray[np.float64], dict[str, Any]]:
        return self.action, {}


CONTROLLERS: dict[str, Callable[[], Controller]] = {
    "slow": lambda: Descender(0.09),
    "medium": lambda: Descender(0.12),
    "fast": lambda: Descender(0.20),
    "hover": lambda: Fixed(0.5, 0.0),
    "spin": lambda: Fixed(0.5, 1.0),
}


def run_all(config_dir: Path | None = None, n: int = 4) -> pd.DataFrame:
    seeds = split_seeds("calm_nominal", n)
    frames = [
        records_to_frame(evaluate(factory, EvaluationSpec(name, "calm_nominal", seeds), config_dir))
        for name, factory in CONTROLLERS.items()
    ]
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def recorded() -> pd.DataFrame:
    return run_all()


def synthetic(rows: list[tuple[Any, ...]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=[
            "controller",
            "training_seed",
            "split",
            "touchdown_miss",
            "touchdown_speed",
            "touchdown_abs_theta",
            "touchdown_abs_omega",
        ],
    ).astype({"training_seed": "Int64"})


def test_frozen_thresholds_come_from_the_landing_config(repo_root: Path) -> None:
    landing = load_env_config(repo_root / "configs" / "env" / "default.yaml").landing
    assert frozen_thresholds(landing) == ThresholdSet(0.10, 0.05, 0.15, 0.3)
    with pytest.raises(TypeError, match="landing must be LandingConfig"):
        frozen_thresholds("landing")  # type: ignore[arg-type]


def test_default_grid_covers_the_documented_levels() -> None:
    grid = threshold_grid(LANDING)
    assert DEFAULT_V_SOFT == (0.05, 0.10, 0.20)
    assert DEFAULT_D_PAD == (0.025, 0.05, 0.10)
    assert len(grid) == 9
    assert (grid[0].v_soft, grid[0].d_pad) == (0.05, 0.025)
    assert (grid[1].v_soft, grid[1].d_pad) == (0.05, 0.05)
    assert (grid[-1].v_soft, grid[-1].d_pad) == (0.20, 0.10)
    assert {(item.tilt, item.rate) for item in grid} == {(LANDING.tilt, LANDING.rate)}
    assert frozen_thresholds(LANDING) in grid


def test_custom_grid_and_validation() -> None:
    grid = threshold_grid(LANDING, v_soft=[0.3], d_pad=(0.01, 0.02))
    assert [(item.v_soft, item.d_pad) for item in grid] == [(0.3, 0.01), (0.3, 0.02)]
    with pytest.raises(ValueError, match="v_soft must not be empty"):
        threshold_grid(LANDING, v_soft=[])
    with pytest.raises(ValueError, match="d_pad must not repeat"):
        threshold_grid(LANDING, d_pad=[0.1, 0.1])
    with pytest.raises(TypeError, match="v_soft must be a sequence"):
        threshold_grid(LANDING, v_soft="0.1")
    with pytest.raises(ValueError, match=r"d_pad\[1\] must be positive"):
        threshold_grid(LANDING, d_pad=[0.1, 0.0])
    with pytest.raises(TypeError, match=r"v_soft\[0\] must be a number"):
        threshold_grid(LANDING, v_soft=[True])


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("v_soft", 0.0, ValueError),
        ("d_pad", -1.0, ValueError),
        ("tilt", math.nan, ValueError),
        ("rate", math.inf, ValueError),
        ("rate", "0.3", TypeError),
        ("tilt", True, TypeError),
    ],
)
def test_threshold_set_validation(field: str, value: object, error: type[Exception]) -> None:
    values: dict[str, Any] = {"v_soft": 0.1, "d_pad": 0.05, "tilt": 0.15, "rate": 0.3}
    values[field] = value
    with pytest.raises(error, match=field):
        ThresholdSet(**values)


def test_rescore_boundaries_are_inclusive_and_each_criterion_matters() -> None:
    nan = math.nan
    frame = synthetic(
        [
            ("c", 1, "s", 0.05, 0.10, 0.15, 0.3),
            ("c", 1, "s", 0.0501, 0.10, 0.15, 0.3),
            ("c", 1, "s", 0.05, 0.1001, 0.15, 0.3),
            ("c", 1, "s", 0.05, 0.10, 0.1501, 0.3),
            ("c", 1, "s", 0.05, 0.10, 0.15, 0.3001),
            ("c", 1, "s", nan, nan, nan, nan),
        ]
    )
    flags = rescore(frame, frozen_thresholds(LANDING))
    assert flags.tolist() == [True, False, False, False, False, False]
    loose = rescore(frame, ThresholdSet(0.2, 0.1, 0.2, 0.4))
    assert loose.tolist() == [True] * 5 + [False]


def test_rescore_checks_inputs() -> None:
    frame = synthetic([("c", 1, "s", 0.01, 0.01, 0.01, 0.01)])
    with pytest.raises(TypeError, match="thresholds must be ThresholdSet"):
        rescore(frame, 0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing columns"):
        rescore(frame.drop(columns=["touchdown_speed"]), frozen_thresholds(LANDING))
    with pytest.raises(ValueError, match="missing columns"):
        rescore_success(frame.drop(columns=["split"]), threshold_grid(LANDING))
    with pytest.raises(ValueError, match="grid must not be empty"):
        rescore_success(frame, [])


def test_rescore_success_counts_per_controller_seed_and_split() -> None:
    rows = [
        ("a", pd.NA, "s", 0.01, 0.04, 0.0, 0.0),
        ("a", pd.NA, "s", 0.03, 0.08, 0.0, 0.0),
        ("a", pd.NA, "s", math.nan, math.nan, math.nan, math.nan),
        ("b", 0, "s", 0.2, 0.30, 0.0, 0.0),
        ("b", 0, "s", 0.01, 0.15, 0.0, 0.0),
        ("b", 1, "s", 0.01, 0.01, 0.0, 0.0),
    ]
    table = rescore_success(synthetic(rows), threshold_grid(LANDING))
    assert tuple(table.columns) == SENSITIVITY_COLUMNS
    assert len(table) == 9 * 3
    assert str(table["training_seed"].dtype) == "Int64"

    def rate(controller: str, seed: Any, v_soft: float, d_pad: float) -> float:
        mask = (table["controller"] == controller) & (table["v_soft"] == v_soft)
        mask &= table["d_pad"] == d_pad
        mask &= table["training_seed"].isna() if seed is None else table["training_seed"] == seed
        row = table[mask]
        assert len(row) == 1
        return float(row["success_rate"].iloc[0])

    assert rate("a", None, 0.05, 0.025) == pytest.approx(1 / 3)
    assert rate("a", None, 0.10, 0.05) == pytest.approx(2 / 3)
    assert rate("a", None, 0.20, 0.10) == pytest.approx(2 / 3)
    assert rate("b", 0, 0.10, 0.10) == 0.0
    assert rate("b", 0, 0.20, 0.10) == pytest.approx(0.5)
    assert rate("b", 1, 0.05, 0.025) == 1.0
    sample = table[(table["controller"] == "a")].iloc[0]
    assert (sample["n"], sample["tilt"], sample["rate"]) == (3, LANDING.tilt, LANDING.rate)


def test_success_rates_never_decrease_when_thresholds_loosen() -> None:
    rng = np.random.default_rng(0)
    rows = [("c", 0, "s", rng.uniform(0, 0.2), rng.uniform(0, 0.3), 0.0, 0.0) for _ in range(200)]
    table = rescore_success(synthetic(rows), threshold_grid(LANDING))
    pivot = table.pivot(index="v_soft", columns="d_pad", values="success_rate")
    assert (pivot.diff(axis=0).dropna() >= 0).all().all()
    assert (pivot.diff(axis=1).dropna(axis=1) >= 0).all().all()


def test_rescoring_at_the_frozen_thresholds_reproduces_the_recorded_success(
    recorded: pd.DataFrame,
) -> None:
    flags = rescore(recorded, frozen_thresholds(LANDING))
    assert flags.tolist() == recorded["success"].tolist()
    categories = set(recorded["failure_category"])
    assert {"none", "hard_touchdown", "timeout", "tilt_limit"} <= categories
    table = rescore_success(recorded, [frozen_thresholds(LANDING)])
    totals = recorded.groupby("controller")["success"].sum()
    for _, row in table.iterrows():
        assert row["successes"] == totals[row["controller"]]


def test_loosening_the_thresholds_flips_borderline_landings(recorded: pd.DataFrame) -> None:
    table = rescore_success(recorded, threshold_grid(LANDING))

    def total(v_soft: float, d_pad: float) -> int:
        mask = (table["v_soft"] == v_soft) & (table["d_pad"] == d_pad)
        return int(table.loc[mask, "successes"].sum())

    assert total(0.20, 0.10) > total(0.10, 0.05) > total(0.05, 0.025)


@pytest.mark.slow
@pytest.mark.parametrize("thresholds", [(0.20, 0.10), (0.05, 0.025)])
def test_rescoring_matches_direct_reevaluation(
    recorded: pd.DataFrame, thresholds: tuple[float, float], repo_root: Path, tmp_path: Path
) -> None:
    v_soft, d_pad = thresholds
    configs = tmp_path / "configs"
    shutil.copytree(repo_root / "configs", configs)
    path = configs / "env" / "default.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["env"]["landing"]["soft_speed"] = v_soft
    document["env"]["landing"]["pad_half_width"] = d_pad
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    direct = run_all(configs)
    scored = rescore(recorded, ThresholdSet(v_soft, d_pad, LANDING.tilt, LANDING.rate))
    assert scored.tolist() == direct["success"].tolist()
    assert recorded["success"].tolist() != direct["success"].tolist()
