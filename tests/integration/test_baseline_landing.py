from __future__ import annotations

from pathlib import Path

import pytest

from aero_rlmpc.controllers import BaselineController, load_baseline_gains
from aero_rlmpc.envs import DescentEnv, make_env
from aero_rlmpc.evaluation import run_episodes

VALIDATION_SEEDS = range(50000, 50005)


@pytest.fixture(scope="module")
def frozen_controller(repo_root: Path) -> BaselineController:
    gains = load_baseline_gains(repo_root / "configs" / "controllers" / "baseline.yaml")
    return BaselineController.from_config(gains, make_env("calm_nominal").config)


def test_frozen_gains_land_in_calm_nominal_validation_seeds(
    frozen_controller: BaselineController,
) -> None:
    env: DescentEnv = make_env("calm_nominal")
    results = run_episodes(env, frozen_controller, VALIDATION_SEEDS)
    assert [item.outcome for item in results] == ["success"] * len(VALIDATION_SEEDS)
    assert all(item.soft_violation_steps == 0 for item in results)
