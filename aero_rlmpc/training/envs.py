from __future__ import annotations

import itertools
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

from aero_rlmpc.controllers.mpc import load_mpc_controller
from aero_rlmpc.controllers.residual import ResidualConfig
from aero_rlmpc.envs import (
    ActionRescaleWrapper,
    ResidualActionWrapper,
    default_config_dir,
    make_env,
)
from aero_rlmpc.training.config import PPOTrainingConfig
from aero_rlmpc.utils import ConfigError, load_seed_splits, validate_seed

TRAINING_SEED_OFFSET = 10**9
TRAINING_SEED_SPAN = 2**62
VALIDATION_SEED_SPLIT = "validation"


class TrainingEpisodeSeeds:
    def __init__(self, training_seed: int, env_index: int = 0, segment: int = 0) -> None:
        for name, value in (("env_index", env_index), ("segment", segment)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        sequence = np.random.SeedSequence(
            validate_seed(training_seed), spawn_key=(env_index, segment)
        )
        self._rng = np.random.Generator(np.random.PCG64(sequence))

    def __iter__(self) -> Iterator[int]:
        return self

    def __next__(self) -> int:
        return TRAINING_SEED_OFFSET + int(self._rng.integers(0, TRAINING_SEED_SPAN))


class EpisodeSeedWrapper(gym.Wrapper[Any, Any, Any, Any]):
    def __init__(self, env: gym.Env[Any, Any], seeds: Iterator[int]) -> None:
        super().__init__(env)
        self._seeds = seeds

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        merged = {} if options is None else dict(options)
        if "episode_seed" not in merged:
            merged["episode_seed"] = next(self._seeds)
        return self.env.reset(seed=seed, options=merged)


def _policy_interface(
    env: gym.Env[Any, Any],
    config_dir: str | os.PathLike[str] | None,
    residual: ResidualConfig | None,
) -> gym.Env[Any, Any]:
    if residual is None:
        return ActionRescaleWrapper(env)
    return ResidualActionWrapper(env, load_mpc_controller(config_dir), residual)


@dataclass(frozen=True)
class TrainingEnvFactory:
    split: str
    config_dir: str | os.PathLike[str] | None
    training_seed: int
    env_index: int
    segment: int
    residual: ResidualConfig | None = None

    def __call__(self) -> gym.Env[Any, Any]:
        seeds = TrainingEpisodeSeeds(self.training_seed, self.env_index, self.segment)
        env = EpisodeSeedWrapper(make_env(self.split, self.config_dir), seeds)
        return _policy_interface(env, self.config_dir, self.residual)


@dataclass(frozen=True)
class ValidationEnvFactory:
    split: str
    config_dir: str | os.PathLike[str] | None
    seeds: tuple[int, ...]
    residual: ResidualConfig | None = None

    def __call__(self) -> gym.Env[Any, Any]:
        env = EpisodeSeedWrapper(make_env(self.split, self.config_dir), itertools.cycle(self.seeds))
        return _policy_interface(env, self.config_dir, self.residual)


def validation_seeds(
    episodes: int,
    config_dir: str | os.PathLike[str] | None = None,
    seed_split: str = VALIDATION_SEED_SPLIT,
) -> tuple[int, ...]:
    root = default_config_dir() if config_dir is None else Path(config_dir)
    pools = load_seed_splits(root / "env" / "splits.yaml")
    if seed_split not in pools:
        raise ConfigError(f"splits.yaml has no {seed_split!r} seed split")
    pool = pools[seed_split]
    if not 1 <= episodes <= len(pool):
        raise ConfigError(
            f"episodes must lie in [1, {len(pool)}] for {seed_split!r}, got {episodes}"
        )
    return tuple(pool[:episodes])


def make_training_vec_env(
    config: PPOTrainingConfig,
    training_seed: int,
    split: str | None = None,
    config_dir: str | os.PathLike[str] | None = None,
    n_envs: int | None = None,
    segment: int = 0,
    normalization_path: str | os.PathLike[str] | None = None,
    residual: ResidualConfig | None = None,
) -> VecNormalize:
    count = config.n_envs if n_envs is None else n_envs
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"n_envs must be a positive integer, got {count!r}")
    seed = validate_seed(training_seed)
    conditions = config.train_split if split is None else split
    factories = [
        TrainingEnvFactory(conditions, config_dir, seed, index, segment, residual)
        for index in range(count)
    ]
    venv: VecEnv = (
        SubprocVecEnv(factories) if config.vec_env == "subproc" else DummyVecEnv(factories)
    )
    venv.seed(seed)
    if normalization_path is not None:
        restored = VecNormalize.load(os.fspath(normalization_path), venv)
        restored.training = True
        return restored
    return VecNormalize(
        venv,
        training=True,
        norm_obs=config.norm_obs,
        norm_reward=config.norm_reward,
        clip_obs=config.clip_obs,
        gamma=config.gamma,
    )


def make_validation_vec_env(
    config: PPOTrainingConfig,
    training_env: VecNormalize,
    config_dir: str | os.PathLike[str] | None = None,
    split: str | None = None,
    seed_split: str = VALIDATION_SEED_SPLIT,
    residual: ResidualConfig | None = None,
) -> VecNormalize:
    seeds = validation_seeds(config.eval_episodes, config_dir, seed_split)
    conditions = config.validation_split if split is None else split
    venv = DummyVecEnv([ValidationEnvFactory(conditions, config_dir, seeds, residual)])
    validation = VecNormalize(
        venv,
        training=False,
        norm_obs=config.norm_obs,
        norm_reward=False,
        clip_obs=config.clip_obs,
        gamma=config.gamma,
    )
    if config.norm_obs:
        validation.obs_rms = training_env.obs_rms
    return validation
