from __future__ import annotations

import dataclasses
import pickle
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO

from aero_rlmpc.controllers import OBSERVATION_DIM
from aero_rlmpc.controllers.ppo import ObservationNormalizer, PPOController, load_normalizer
from aero_rlmpc.envs import make_env, rescale_action
from aero_rlmpc.evaluation.rollout import run_episode
from aero_rlmpc.training.checkpoints import latest_checkpoint
from aero_rlmpc.training.config import PPOTrainingConfig
from aero_rlmpc.training.envs import make_training_vec_env
from aero_rlmpc.training.train import train_ppo
from aero_rlmpc.utils import ConfigError


@pytest.fixture(scope="module")
def tiny() -> PPOTrainingConfig:
    return PPOTrainingConfig(
        n_steps=32,
        batch_size=16,
        n_epochs=1,
        net_arch_pi=(8,),
        net_arch_vf=(8,),
        total_timesteps=64,
        checkpoint_freq=32,
        eval_freq=32,
        eval_episodes=1,
        train_split="calm_nominal",
        validation_split="calm_nominal",
    )


@pytest.fixture(scope="module")
def run_dir(tiny: PPOTrainingConfig, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ppo_runs") / "normalized"
    train_ppo(tiny, 0, path)
    return path


@pytest.fixture(scope="module")
def raw_run_dir(tiny: PPOTrainingConfig, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ppo_runs") / "raw"
    train_ppo(dataclasses.replace(tiny, norm_obs=False), 0, path)
    return path


def sample_observation(seed: int = 1) -> np.ndarray:
    return make_env("calm_nominal").reset(options={"episode_seed": seed})[0]


def test_controller_acts_inside_the_box_and_is_deterministic(run_dir: Path) -> None:
    controller = PPOController.from_run_dir(run_dir)
    observation = sample_observation()
    action, info = controller.act(observation)
    assert action.shape == (2,)
    assert 0.0 <= action[0] <= 1.0
    assert -1.0 <= action[1] <= 1.0
    again, other = controller.act(observation)
    np.testing.assert_array_equal(action, again)
    np.testing.assert_array_equal(info["policy_action"], other["policy_action"])
    assert np.all(np.abs(info["policy_action"]) <= 1.0)
    np.testing.assert_allclose(action, rescale_action(info["policy_action"]))
    fresh = PPOController.from_run_dir(run_dir)
    np.testing.assert_array_equal(fresh.act(observation)[0], action)


def test_observations_use_the_frozen_training_statistics(
    run_dir: Path, tiny: PPOTrainingConfig
) -> None:
    controller = PPOController.from_run_dir(run_dir)
    observation = sample_observation(2)
    action, info = controller.act(observation)
    reference_env = make_training_vec_env(
        tiny, 0, normalization_path=run_dir / "final" / "vecnormalize.pkl"
    )
    expected = reference_env.normalize_obs(observation[None, :].copy())[0]
    np.testing.assert_allclose(info["normalized_observation"], expected)
    model = PPO.load(run_dir / "final" / "model.zip", device="cpu")
    batch_action, _ = model.predict(expected[None, :], deterministic=True)
    np.testing.assert_allclose(action, rescale_action(batch_action[0]))
    reference_env.close()
    assert controller.normalizer is not None
    before = controller.normalizer.mean.copy()
    controller.act(observation * 5.0)
    np.testing.assert_array_equal(controller.normalizer.mean, before)


def test_normalized_observations_are_clipped() -> None:
    normalizer = ObservationNormalizer(np.zeros(7), np.ones(7), 1e-8, 10.0)
    result = normalizer.normalize(np.full(7, 1e3))
    np.testing.assert_array_equal(result, np.full(7, 10.0))


def test_runs_without_observation_normalization(raw_run_dir: Path) -> None:
    controller = PPOController.from_run_dir(raw_run_dir)
    assert controller.normalizer is None
    observation = sample_observation()
    _, info = controller.act(observation)
    np.testing.assert_array_equal(info["normalized_observation"], observation)


def test_latest_checkpoint_and_explicit_paths(run_dir: Path) -> None:
    observation = sample_observation()
    latest = PPOController.from_run_dir(run_dir, "latest")
    checkpoint = latest_checkpoint(run_dir)
    assert checkpoint is not None
    from_checkpoint = PPOController.from_files(checkpoint.model_path, checkpoint.normalization_path)
    np.testing.assert_array_equal(latest.act(observation)[0], from_checkpoint.act(observation)[0])
    final = PPOController.from_run_dir(run_dir)
    explicit = PPOController.from_files(
        run_dir / "final" / "model.zip", run_dir / "final" / "vecnormalize.pkl"
    )
    np.testing.assert_array_equal(explicit.act(observation)[0], final.act(observation)[0])


def test_source_selection_is_validated(run_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="source"):
        PPOController.from_run_dir(run_dir, "best")
    with pytest.raises(ConfigError, match="no checkpoint"):
        PPOController.from_run_dir(tmp_path, "latest")


def test_reset_only_validates_the_seed(run_dir: Path) -> None:
    controller = PPOController.from_run_dir(run_dir)
    assert controller.reset() is None
    assert controller.reset(3) is None
    with pytest.raises(ValueError, match="seed"):
        controller.reset(-1)
    with pytest.raises(TypeError, match="seed"):
        controller.reset(1.5)  # type: ignore[arg-type]


def test_observations_are_validated(run_dir: Path) -> None:
    controller = PPOController.from_run_dir(run_dir)
    with pytest.raises(ValueError, match="shape"):
        controller.act(np.zeros(OBSERVATION_DIM - 1))
    with pytest.raises(ValueError, match="finite"):
        controller.act(np.full(OBSERVATION_DIM, np.nan))


def test_constructor_and_loader_reject_wrong_objects(run_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="PPO"):
        PPOController("model")  # type: ignore[arg-type]
    model = PPO.load(run_dir / "final" / "model.zip", device="cpu")
    with pytest.raises(TypeError, match="ObservationNormalizer"):
        PPOController(model, "stats")  # type: ignore[arg-type]
    other = tmp_path / "other.pkl"
    with open(other, "wb") as handle:
        pickle.dump({"mean": 0}, handle)
    with pytest.raises(TypeError, match="VecNormalize"):
        load_normalizer(other)


def test_controller_drives_the_environment(run_dir: Path) -> None:
    controller = PPOController.from_run_dir(run_dir)
    env = make_env("calm_nominal")
    result = run_episode(env, controller, 50_000, max_steps=20)
    assert result.steps == 20
    assert result.outcome == "max_steps"
    assert np.isfinite(result.total_reward)
