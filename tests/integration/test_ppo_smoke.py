from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from aero_rlmpc.controllers.ppo import PPOController
from aero_rlmpc.evaluation.manifest import read_manifest
from aero_rlmpc.training import (
    PPOTrainingConfig,
    list_checkpoints,
    run_throughput_benchmark,
    train_ppo,
)

pytestmark = pytest.mark.slow


def smoke_config() -> PPOTrainingConfig:
    return PPOTrainingConfig(
        n_steps=512,
        batch_size=64,
        n_epochs=4,
        total_timesteps=2048,
        checkpoint_freq=1024,
        eval_freq=1024,
        eval_episodes=3,
        train_split="calm_nominal",
        validation_split="calm_nominal",
    )


def test_two_thousand_step_training_smoke_run(tmp_path: Path) -> None:
    result = train_ppo(smoke_config(), 0, tmp_path / "run")
    assert result.steps_completed == 2048
    manifest = read_manifest(tmp_path / "run")
    assert manifest.status == "completed"
    assert [item.step for item in list_checkpoints(tmp_path / "run")] == [1024, 2048]
    rows = (tmp_path / "run" / "learning_curve.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1 + 3
    controller = PPOController.from_run_dir(tmp_path / "run")
    action, _ = controller.act([0.0, 2.0, 0.0, -0.5, 0.0, 0.0, 1.0])
    assert 0.0 <= action[0] <= 1.0
    assert -1.0 <= action[1] <= 1.0


def test_resume_extends_a_smoke_run_from_its_checkpoint(tmp_path: Path) -> None:
    config = smoke_config()
    run_dir = tmp_path / "run"
    train_ppo(config, 1, run_dir)
    for checkpoint in list_checkpoints(run_dir)[1:]:
        for path in sorted(checkpoint.path.iterdir()):
            path.unlink()
        checkpoint.path.rmdir()
    resumed = train_ppo(config, 1, run_dir, resume=True)
    assert resumed.resumed_from == 1024
    assert resumed.steps_completed == 2048
    assert read_manifest(run_dir).resumes == 1


def test_subprocess_vector_environments_train(tmp_path: Path) -> None:
    config = dataclasses.replace(
        smoke_config(),
        n_envs=2,
        n_steps=32,
        batch_size=16,
        total_timesteps=64,
        checkpoint_freq=64,
        eval_freq=64,
        eval_episodes=1,
        vec_env="subproc",
    )
    assert train_ppo(config, 0, tmp_path / "run").steps_completed == 64


def test_real_throughput_benchmark(tmp_path: Path) -> None:
    config = dataclasses.replace(
        smoke_config(), n_steps=32, batch_size=16, total_timesteps=64, eval_episodes=1
    )
    result = run_throughput_benchmark(
        config, episodes=1, train_steps=64, today="2026-12-02", hybrid_steps=64
    )
    for key in ("c1", "c2", "c3", "c4"):
        assert result[key]["env_steps_per_second"] > 0.0
    assert result["c2"]["solve_time_seconds"]["p95"] > 0.0
    json.dumps(result)
