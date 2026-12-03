from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from aero_rlmpc.controllers import BaselineController, load_baseline_gains, load_mpc_controller
from aero_rlmpc.dynamics import load_vehicle_params
from aero_rlmpc.envs import load_env_config
from aero_rlmpc.evaluation.runner import (
    EvaluationSpec,
    evaluate,
    paired_columns,
    records_to_frame,
    split_seeds,
)


def baseline(configs: Path) -> BaselineController:
    return BaselineController.from_config(
        load_baseline_gains(configs / "controllers" / "baseline.yaml"),
        load_env_config(configs / "env" / "default.yaml"),
        load_vehicle_params(configs / "env" / "vehicle.yaml"),
    )


def paired_frames(configs: Path, n: int = 2):
    seeds = split_seeds("calm_nominal", n)
    c1 = evaluate(lambda: baseline(configs), EvaluationSpec("C1", "calm_nominal", seeds), configs)
    c2 = evaluate(
        lambda: load_mpc_controller(configs), EvaluationSpec("C2", "calm_nominal", seeds), configs
    )
    return records_to_frame(c1), records_to_frame(c2)


@pytest.mark.slow
def test_c1_and_c2_are_paired_on_calm_nominal_seeds(fast_configs: Path) -> None:
    c1, c2 = paired_frames(fast_configs)
    assert list(c1["episode_seed"]) == list(c2["episode_seed"]) == [500000, 500001]
    assert list(c1["controller"]) == ["C1", "C1"]
    assert list(c2["controller"]) == ["C2", "C2"]
    assert list(c1["wind_level"]) == list(c2["wind_level"]) == ["calm", "calm"]
    first, second = paired_columns(c1, c2, "terminal_miss")
    assert first.shape == second.shape == (2,)
    assert np.all(np.isfinite(first)) and np.all(np.isfinite(second))
    assert c1["solve_time_mean"].isna().all()
    assert (c2["solve_time_mean"] > 0.0).all()
    assert (c2["fallback_count"] >= 0.0).all()
    assert (c1["steps"] == c2["steps"]).all()


@pytest.mark.slow
def test_c1_and_c2_land_on_calm_nominal_seeds_with_the_frozen_configs(repo_root: Path) -> None:
    c1, c2 = paired_frames(repo_root / "configs")
    assert list(c1["episode_seed"]) == list(c2["episode_seed"])
    assert c1["success"].all()
    assert c2["success"].all()
    assert (c1["touchdown_speed"] <= 0.1).all()
    assert not math.isnan(c2["step_time_p95"].iloc[0])
