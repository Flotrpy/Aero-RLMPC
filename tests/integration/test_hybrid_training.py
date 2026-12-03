from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from aero_rlmpc.controllers import ResidualConfig, load_mpc_controller
from aero_rlmpc.envs import make_env
from aero_rlmpc.evaluation.manifest import read_manifest
from aero_rlmpc.evaluation.rollout import run_episodes
from aero_rlmpc.training import (
    HybridTrainingConfig,
    PPOTrainingConfig,
    list_checkpoints,
    train_hybrid,
    validation_seeds,
)

pytestmark = pytest.mark.slow


def smoke_config() -> HybridTrainingConfig:
    return HybridTrainingConfig(
        PPOTrainingConfig(
            n_steps=512,
            batch_size=64,
            n_epochs=4,
            total_timesteps=2048,
            checkpoint_freq=1024,
            eval_freq=1024,
            eval_episodes=3,
            train_split="calm_nominal",
            validation_split="calm_nominal",
        ),
        ResidualConfig(),
    )


def test_two_thousand_step_hybrid_smoke_run_starts_at_the_mpc_curve_point(tmp_path: Path) -> None:
    result = train_hybrid(smoke_config(), 0, tmp_path / "run")
    assert result.steps_completed == 2048
    assert read_manifest(tmp_path / "run").status == "completed"
    assert [item.step for item in list_checkpoints(tmp_path / "run")] == [1024, 2048]
    lines = (tmp_path / "run" / "learning_curve.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 3
    first = lines[1].split(",")
    reference = run_episodes(make_env("calm_nominal"), load_mpc_controller(), validation_seeds(3))
    assert float(first[2]) == np.mean([item.success for item in reference])
    assert float(first[3]) == pytest.approx(
        np.mean([item.total_reward for item in reference]), rel=1e-5
    )
    assert float(first[4]) == np.mean([item.steps for item in reference])


def test_subprocess_vector_environments_train_the_hybrid(tmp_path: Path) -> None:
    base = smoke_config()
    ppo = dataclasses.replace(
        base.ppo,
        n_envs=2,
        n_steps=32,
        batch_size=16,
        total_timesteps=64,
        checkpoint_freq=64,
        eval_freq=64,
        eval_episodes=1,
        vec_env="subproc",
    )
    result = train_hybrid(HybridTrainingConfig(ppo, base.residual), 0, tmp_path / "run")
    assert result.steps_completed == 64
