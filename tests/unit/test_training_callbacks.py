from __future__ import annotations

import csv
import dataclasses
import json
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from aero_rlmpc.evaluation.manifest import new_manifest, read_manifest, write_manifest
from aero_rlmpc.training.callbacks import (
    CURVE_COLUMNS,
    RunCheckpointCallback,
    ValidationCallback,
    evaluate_on_validation,
)
from aero_rlmpc.training.checkpoints import (
    Checkpoint,
    capture_rng_state,
    checkpoint_name,
    latest_checkpoint,
    list_checkpoints,
    load_checkpoint_state,
    restore_rng_state,
    save_checkpoint,
    save_final,
)
from aero_rlmpc.training.config import PPOTrainingConfig
from aero_rlmpc.training.envs import (
    make_training_vec_env,
    make_validation_vec_env,
    validation_seeds,
)


@dataclasses.dataclass
class Parts:
    config: PPOTrainingConfig
    model: PPO
    train_env: VecNormalize
    validation_env: VecNormalize
    run_dir: Path


@pytest.fixture
def parts(tiny_config: PPOTrainingConfig, tmp_path: Path) -> Any:
    torch.set_num_threads(1)
    train_env = make_training_vec_env(tiny_config, 0)
    validation_env = make_validation_vec_env(tiny_config, train_env)
    model = PPO(
        "MlpPolicy",
        train_env,
        n_steps=tiny_config.n_steps,
        batch_size=tiny_config.batch_size,
        n_epochs=1,
        seed=0,
        device="cpu",
        policy_kwargs={"net_arch": {"pi": [8], "vf": [8]}},
    )
    run_dir = tmp_path / "run"
    write_manifest(run_dir, new_manifest("ppo", 0, {}, 96, "cpu"))
    yield Parts(tiny_config, model, train_env, validation_env, run_dir)
    train_env.close()
    validation_env.close()


def read_curve(run_dir: Path) -> list[dict[str, str]]:
    with open(run_dir / "learning_curve.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_rng_state_round_trips_through_json() -> None:
    random.seed(1)
    np.random.seed(2)  # noqa: NPY002
    torch.manual_seed(3)
    state = json.loads(json.dumps(capture_rng_state()))
    expected = (random.random(), np.random.rand(), torch.rand(1).item())  # noqa: NPY002
    random.seed(9)
    np.random.seed(9)  # noqa: NPY002
    torch.manual_seed(9)
    restore_rng_state(state)
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected  # noqa: NPY002


def test_checkpoint_names_are_zero_padded_and_validated() -> None:
    assert checkpoint_name(50_000) == "step_000000050000"
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="step"):
            checkpoint_name(bad)  # type: ignore[arg-type]


def test_save_checkpoint_writes_model_statistics_rng_and_step(parts: Parts) -> None:
    parts.train_env.reset()
    parts.train_env.step(np.zeros((1, 2)))
    checkpoint = save_checkpoint(parts.model, parts.train_env, parts.run_dir, 32)
    assert checkpoint.step == 32
    assert checkpoint.path == parts.run_dir / "checkpoints" / "step_000000000032"
    assert checkpoint.model_path.name == "model.zip"
    assert checkpoint.model_path.is_file()
    assert checkpoint.normalization_path.is_file()
    assert checkpoint.state_path.is_file()
    assert [path.name for path in (parts.run_dir / "checkpoints").iterdir()] == [
        "step_000000000032"
    ]
    state = load_checkpoint_state(checkpoint)
    assert state["num_timesteps"] == 32
    assert set(state["rng"]) == {"python", "numpy", "torch"}
    with open(checkpoint.normalization_path, "rb") as handle:
        stored = pickle.load(handle)
    np.testing.assert_array_equal(stored.obs_rms.mean, parts.train_env.obs_rms.mean)
    reloaded = PPO.load(checkpoint.model_path, device="cpu")
    for name, value in parts.model.policy.state_dict().items():
        assert torch.equal(reloaded.policy.state_dict()[name], value)


def test_saving_the_same_step_again_replaces_the_checkpoint(parts: Parts) -> None:
    first = save_checkpoint(parts.model, parts.train_env, parts.run_dir, 32)
    staging = first.path.with_name(first.path.name + ".tmp")
    staging.mkdir()
    (staging / "leftover").write_text("x", encoding="utf-8")
    second = save_checkpoint(parts.model, parts.train_env, parts.run_dir, 32)
    assert second == first
    assert sorted(path.name for path in first.path.parent.iterdir()) == [first.path.name]
    assert sorted(path.name for path in first.path.iterdir()) == [
        "model.zip",
        "state.json",
        "vecnormalize.pkl",
    ]


def test_latest_checkpoint_orders_numerically_and_ignores_incomplete_ones(
    tmp_path: Path,
) -> None:
    assert latest_checkpoint(tmp_path) is None
    assert list_checkpoints(tmp_path) == []
    root = tmp_path / "checkpoints"
    for name in ("step_000000000009", "step_000000000100", "step_000000000010"):
        (root / name).mkdir(parents=True)
    (root / "step_000000009999.tmp").mkdir()
    (root / "notes").mkdir()
    (root / "step_000000050000").write_text("not a directory", encoding="utf-8")
    assert [item.step for item in list_checkpoints(tmp_path)] == [9, 10, 100]
    latest = latest_checkpoint(tmp_path)
    assert latest == Checkpoint(100, root / "step_000000000100")


def test_empty_checkpoint_directory_has_no_latest(tmp_path: Path) -> None:
    (tmp_path / "checkpoints").mkdir()
    assert latest_checkpoint(tmp_path) is None


def test_save_final_writes_model_and_statistics(parts: Parts) -> None:
    final = save_final(parts.model, parts.train_env, parts.run_dir)
    assert final.path == parts.run_dir / "final"
    assert final.step == parts.model.num_timesteps
    assert final.model_path.is_file()
    assert final.normalization_path.is_file()
    save_final(parts.model, parts.train_env, parts.run_dir)


def test_checkpoint_callback_saves_at_each_frequency_multiple(parts: Parts) -> None:
    callback = RunCheckpointCallback(parts.run_dir, parts.train_env, 32)
    parts.model.learn(96, callback=callback)
    assert [item.step for item in list_checkpoints(parts.run_dir)] == [32, 64, 96]
    manifest = read_manifest(parts.run_dir)
    assert manifest.checkpoints == tuple(f"checkpoints/step_{step:012d}" for step in (32, 64, 96))
    assert manifest.steps_completed == 96
    state = load_checkpoint_state(list_checkpoints(parts.run_dir)[1])
    assert state["num_timesteps"] == 64


def test_checkpoint_callback_does_not_repeat_after_resuming(parts: Parts) -> None:
    parts.model.learn(32, callback=RunCheckpointCallback(parts.run_dir, parts.train_env, 32))
    parts.model.learn(
        32,
        callback=RunCheckpointCallback(parts.run_dir, parts.train_env, 32),
        reset_num_timesteps=False,
    )
    assert [item.step for item in list_checkpoints(parts.run_dir)] == [32, 64]


def test_checkpoint_callback_validates_frequency(parts: Parts) -> None:
    for bad in (0, True, 2.5):
        with pytest.raises(ValueError, match="checkpoint_freq"):
            RunCheckpointCallback(parts.run_dir, parts.train_env, bad)  # type: ignore[arg-type]


def test_evaluation_is_deterministic_and_uses_the_given_seeds(parts: Parts) -> None:
    seeds = validation_seeds(2)
    first = evaluate_on_validation(parts.model, parts.validation_env, seeds)
    second = evaluate_on_validation(parts.model, parts.validation_env, seeds)
    assert first == second
    assert first.episodes == 2
    assert (first.seed_first, first.seed_last) == (50_000, 50_001)
    assert 0.0 <= first.success_rate <= 1.0
    assert first.mean_episode_length >= 1.0
    scenario = parts.validation_env.venv.envs[0].unwrapped.scenario  # type: ignore[attr-defined]
    assert scenario.episode_seed in (50_000, 50_001)


def test_evaluation_does_not_change_the_training_statistics(parts: Parts) -> None:
    parts.train_env.reset()
    before = parts.train_env.obs_rms.count
    evaluate_on_validation(parts.model, parts.validation_env, validation_seeds(1))
    assert parts.train_env.obs_rms.count == before


def test_evaluation_rejects_empty_seed_lists(parts: Parts) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_on_validation(parts.model, parts.validation_env, ())


def test_validation_callback_writes_learning_curve_rows(parts: Parts) -> None:
    seeds = validation_seeds(parts.config.eval_episodes)
    callback = ValidationCallback(parts.run_dir, parts.validation_env, seeds, 32)
    parts.model.learn(64, callback=callback)
    rows = read_curve(parts.run_dir)
    assert tuple(rows[0]) == CURVE_COLUMNS
    assert [int(row["timesteps"]) for row in rows] == [0, 32, 64]
    for row in rows:
        assert int(row["episodes"]) == 1
        assert 0.0 <= float(row["success_rate"]) <= 1.0
        assert float(row["mean_episode_length"]) >= 1.0
        assert float(row["mean_return"]) == float(row["mean_return"])
        assert (int(row["seed_first"]), int(row["seed_last"])) == (50_000, 50_000)


def test_validation_callback_logs_a_final_point_and_appends_on_resume(parts: Parts) -> None:
    seeds = validation_seeds(1)
    callback = ValidationCallback(parts.run_dir, parts.validation_env, seeds, 48)
    parts.model.learn(64, callback=callback)
    assert [int(row["timesteps"]) for row in read_curve(parts.run_dir)] == [0, 48, 64]
    parts.model.learn(
        64,
        callback=ValidationCallback(parts.run_dir, parts.validation_env, seeds, 48),
        reset_num_timesteps=False,
    )
    steps = [int(row["timesteps"]) for row in read_curve(parts.run_dir)]
    assert steps == [0, 48, 64, 96, 128]
    text = (parts.run_dir / "learning_curve.csv").read_text(encoding="utf-8")
    assert text.count("timesteps") == 1


def test_validation_callback_only_touches_validation_seeds(parts: Parts, repo_root: Path) -> None:
    from aero_rlmpc.utils import load_seed_splits

    splits = load_seed_splits(repo_root / "configs" / "env" / "splits.yaml")
    seeds = validation_seeds(parts.config.eval_episodes)
    assert set(seeds) <= set(splits["validation"])
    parts.model.learn(
        32, callback=ValidationCallback(parts.run_dir, parts.validation_env, seeds, 32)
    )
    for row in read_curve(parts.run_dir):
        assert int(row["seed_first"]) in splits["validation"]
        assert int(row["seed_last"]) in splits["validation"]


def test_validation_callback_validates_frequency(parts: Parts) -> None:
    for bad in (0, True, 2.5):
        with pytest.raises(ValueError, match="eval_freq"):
            ValidationCallback(parts.run_dir, parts.validation_env, (50_000,), bad)  # type: ignore[arg-type]
