from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from aero_rlmpc.envs import (
    ACTION_BOX_HIGH,
    ACTION_BOX_LOW,
    ActionRescaleWrapper,
    DescentEnv,
    make_env,
    rescale_action,
)
from aero_rlmpc.training import envs as training_envs
from aero_rlmpc.training.config import PPOTrainingConfig
from aero_rlmpc.training.envs import (
    TRAINING_SEED_OFFSET,
    EpisodeSeedWrapper,
    TrainingEnvFactory,
    TrainingEpisodeSeeds,
    make_training_vec_env,
    make_validation_vec_env,
    validation_seeds,
)
from aero_rlmpc.utils import ConfigError, load_seed_splits


def episode_seeds(venv: VecNormalize) -> list[int]:
    return [env.unwrapped.scenario.episode_seed for env in venv.venv.envs]  # type: ignore[attr-defined]


def test_action_box_matches_the_environment() -> None:
    env = make_env("calm_nominal")
    np.testing.assert_array_equal(env.action_space.low, ACTION_BOX_LOW)
    np.testing.assert_array_equal(env.action_space.high, ACTION_BOX_HIGH)


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ([-1.0, -1.0], [0.0, -1.0]),
        ([1.0, 1.0], [1.0, 1.0]),
        ([0.0, 0.0], [0.5, 0.0]),
        ([-1.0, 1.0], [0.0, 1.0]),
        ([0.5, -0.5], [0.75, -0.5]),
        ([-3.0, 7.0], [0.0, 1.0]),
    ],
)
def test_rescale_maps_unit_square_to_the_action_box(
    unit: list[float], expected: list[float]
) -> None:
    np.testing.assert_allclose(rescale_action(unit), expected)


def test_rescale_accepts_explicit_bounds() -> None:
    np.testing.assert_allclose(rescale_action([0.0], [2.0], [4.0]), [3.0])


def test_wrapper_spaces_and_mapping() -> None:
    env = ActionRescaleWrapper(make_env("calm_nominal"))
    assert isinstance(env.action_space, spaces.Box)
    np.testing.assert_array_equal(env.action_space.low, [-1.0, -1.0])
    np.testing.assert_array_equal(env.action_space.high, [1.0, 1.0])
    assert env.action_space.dtype == np.float64
    env.reset(options={"episode_seed": 1})
    for action, applied in (
        ([-1.0, -1.0], [0.0, -1.0]),
        ([1.0, 1.0], [1.0, 1.0]),
        ([0.0, 0.0], [0.5, 0.0]),
    ):
        _, _, terminated, truncated, info = env.step(np.array(action))
        np.testing.assert_allclose(info["action_applied"], applied)
        if terminated or truncated:
            env.reset(options={"episode_seed": 1})


class OpenBox(gym.Env[np.ndarray, np.ndarray]):
    observation_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64)

    def __init__(self, action_space: spaces.Space[Any]) -> None:
        self.action_space = action_space


def test_wrapper_rejects_unsupported_action_spaces() -> None:
    with pytest.raises(TypeError, match="Box"):
        ActionRescaleWrapper(OpenBox(spaces.Discrete(2)))
    with pytest.raises(ValueError, match="finite"):
        ActionRescaleWrapper(OpenBox(spaces.Box(-np.inf, 1.0, shape=(2,), dtype=np.float64)))
    with pytest.raises(ValueError, match="finite"):
        ActionRescaleWrapper(OpenBox(spaces.Box(-1.0, np.inf, shape=(2,), dtype=np.float64)))


def test_training_seeds_are_deterministic_and_distinct() -> None:
    first = list(itertools.islice(TrainingEpisodeSeeds(3), 20))
    assert first == list(itertools.islice(TrainingEpisodeSeeds(3), 20))
    assert len(set(first)) == 20
    for other in (
        TrainingEpisodeSeeds(4),
        TrainingEpisodeSeeds(3, env_index=1),
        TrainingEpisodeSeeds(3, segment=1),
    ):
        assert list(itertools.islice(other, 20)) != first


def test_training_seeds_are_disjoint_from_every_split(repo_root: Path) -> None:
    splits = load_seed_splits(repo_root / "configs" / "env" / "splits.yaml")
    highest = max(pool.stop for pool in splits.values())
    assert highest <= TRAINING_SEED_OFFSET
    seen: set[int] = set()
    for training_seed in range(10):
        for env_index in range(2):
            stream = TrainingEpisodeSeeds(training_seed, env_index)
            seen.update(itertools.islice(stream, 200))
    assert len(seen) == 10 * 2 * 200
    for name, pool in splits.items():
        assert not seen & set(pool), name
    assert min(seen) >= TRAINING_SEED_OFFSET
    assert max(seen) < 2**63


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"training_seed": -1}, ValueError),
        ({"training_seed": 1.5}, TypeError),
        ({"training_seed": 0, "env_index": -1}, ValueError),
        ({"training_seed": 0, "segment": True}, ValueError),
        ({"training_seed": 0, "segment": 1.0}, ValueError),
    ],
)
def test_training_seeds_validate_arguments(kwargs: dict[str, Any], error: type[Exception]) -> None:
    with pytest.raises(error):
        TrainingEpisodeSeeds(**kwargs)


def test_seed_wrapper_injects_and_respects_episode_seeds() -> None:
    env = EpisodeSeedWrapper(make_env("calm_nominal"), iter([500_000, 500_001, 500_002]))
    _, info = env.reset()
    assert info["episode_seed"] == 500_000
    _, info = env.reset(seed=3)
    assert info["episode_seed"] == 500_001
    _, info = env.reset(options={"episode_seed": 7})
    assert info["episode_seed"] == 7
    _, info = env.reset()
    assert info["episode_seed"] == 500_002


def test_training_env_factory_uses_the_training_stream() -> None:
    factory = TrainingEnvFactory("calm_nominal", None, 2, 1, 0)
    env = factory()
    _, info = env.reset()
    expected = next(TrainingEpisodeSeeds(2, 1, 0))
    assert info["episode_seed"] == expected
    assert info["split"] == "calm_nominal"
    assert env.action_space.shape == (2,)
    with pytest.raises(dataclasses.FrozenInstanceError):
        factory.split = "train"  # type: ignore[misc]


def test_training_vec_env_is_normalized_and_seeded(
    tiny_config: PPOTrainingConfig, repo_root: Path
) -> None:
    venv = make_training_vec_env(tiny_config, 5, config_dir=repo_root / "configs")
    assert isinstance(venv, VecNormalize)
    assert isinstance(venv.venv, DummyVecEnv)
    assert venv.training
    assert venv.norm_obs
    assert not venv.norm_reward
    assert venv.num_envs == 1
    assert venv.observation_space.shape == (7,)
    assert venv.action_space.shape == (2,)
    observation = venv.reset()
    assert observation.shape == (1, 7)
    assert np.all(np.abs(observation) <= tiny_config.clip_obs)
    assert episode_seeds(venv) == [next(TrainingEpisodeSeeds(5, 0, 0))]
    _, reward, done, _ = venv.step(np.zeros((1, 2)))
    assert reward.shape == done.shape == (1,)
    assert venv.obs_rms.count > 1.0
    venv.close()


def test_training_vec_env_supports_several_envs_and_overrides(
    tiny_config: PPOTrainingConfig,
) -> None:
    venv = make_training_vec_env(tiny_config, 1, split="train", n_envs=3, segment=2)
    venv.reset()
    seeds = episode_seeds(venv)
    assert venv.num_envs == 3
    assert seeds == [next(TrainingEpisodeSeeds(1, index, 2)) for index in range(3)]
    assert len(set(seeds)) == 3
    assert [env.unwrapped.scenario.split for env in venv.venv.envs] == ["train"] * 3  # type: ignore[attr-defined]
    venv.close()


@pytest.mark.parametrize("n_envs", [0, -1, True, 1.5])
def test_training_vec_env_rejects_bad_env_counts(
    tiny_config: PPOTrainingConfig, n_envs: Any
) -> None:
    with pytest.raises(ValueError, match="n_envs"):
        make_training_vec_env(tiny_config, 0, n_envs=n_envs)


def test_training_vec_env_rejects_bad_seeds(tiny_config: PPOTrainingConfig) -> None:
    with pytest.raises(ValueError, match="seed"):
        make_training_vec_env(tiny_config, -1)


def test_training_vec_env_without_observation_normalization(
    tiny_config: PPOTrainingConfig,
) -> None:
    config = dataclasses.replace(tiny_config, norm_obs=False, norm_reward=True)
    venv = make_training_vec_env(config, 0)
    assert not venv.norm_obs
    assert venv.norm_reward
    validation = make_validation_vec_env(config, venv)
    assert not validation.norm_obs
    assert not hasattr(validation, "obs_rms")
    venv.close()
    validation.close()


def test_subprocess_vec_env_is_selected_by_config(
    tiny_config: PPOTrainingConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[list[Any]] = []

    class RecordingVecEnv(DummyVecEnv):
        def __init__(self, factories: list[Any]) -> None:
            built.append(factories)
            super().__init__(factories)

    monkeypatch.setattr(training_envs, "SubprocVecEnv", RecordingVecEnv)
    config = dataclasses.replace(tiny_config, vec_env="subproc", n_envs=2, batch_size=16)
    venv = make_training_vec_env(config, 4)
    assert len(built) == 1
    assert all(isinstance(factory, TrainingEnvFactory) for factory in built[0])
    assert [factory.env_index for factory in built[0]] == [0, 1]
    venv.close()


def test_validation_seeds_come_from_the_validation_range(repo_root: Path) -> None:
    assert validation_seeds(3) == (50_000, 50_001, 50_002)
    assert validation_seeds(50, repo_root / "configs")[-1] == 50_049
    assert validation_seeds(2, seed_split="calm_nominal") == (500_000, 500_001)


@pytest.mark.parametrize("episodes", [0, 51])
def test_validation_seeds_reject_bad_counts(episodes: int) -> None:
    with pytest.raises(ConfigError, match="episodes"):
        validation_seeds(episodes)


def test_validation_seeds_reject_unknown_seed_splits() -> None:
    with pytest.raises(ConfigError, match="no 'nope' seed split"):
        validation_seeds(1, seed_split="nope")


def test_validation_env_shares_training_statistics_and_cycles_seeds(
    tiny_config: PPOTrainingConfig,
) -> None:
    config = dataclasses.replace(tiny_config, eval_episodes=3)
    training = make_training_vec_env(config, 0)
    validation = make_validation_vec_env(config, training)
    assert isinstance(validation, VecNormalize)
    assert not validation.training
    assert validation.norm_obs
    assert not validation.norm_reward
    assert validation.obs_rms is training.obs_rms
    training.reset()
    training.step(np.zeros((1, 2)))
    before = validation.obs_rms.count
    seen = []
    for _ in range(4):
        validation.reset()
        seen.append(episode_seeds(validation)[0])
    assert seen == [50_000, 50_001, 50_002, 50_000]
    assert validation.obs_rms.count == before == training.obs_rms.count
    training.close()
    validation.close()


def test_validation_env_uses_requested_conditions(tiny_config: PPOTrainingConfig) -> None:
    training = make_training_vec_env(tiny_config, 0)
    validation = make_validation_vec_env(
        tiny_config, training, split="validation", seed_split="validation"
    )
    validation.reset()
    assert validation.venv.envs[0].unwrapped.scenario.split == "validation"  # type: ignore[attr-defined]
    default = make_validation_vec_env(tiny_config, training)
    default.reset()
    assert default.venv.envs[0].unwrapped.scenario.split == "calm_nominal"  # type: ignore[attr-defined]
    assert isinstance(default.venv.envs[0].unwrapped, DescentEnv)  # type: ignore[attr-defined]
    for env in (training, validation, default):
        env.close()
