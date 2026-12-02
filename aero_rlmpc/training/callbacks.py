from __future__ import annotations

import csv
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from aero_rlmpc.evaluation.manifest import read_manifest, update_manifest
from aero_rlmpc.training.checkpoints import CHECKPOINT_DIR, CURVE_FILE, save_checkpoint

CURVE_COLUMNS = (
    "timesteps",
    "episodes",
    "success_rate",
    "mean_return",
    "mean_episode_length",
    "seed_first",
    "seed_last",
)


@dataclass(frozen=True)
class ValidationMetrics:
    episodes: int
    success_rate: float
    mean_return: float
    mean_episode_length: float
    seed_first: int
    seed_last: int


def evaluate_on_validation(
    model: PPO, env: VecNormalize, seeds: Sequence[int]
) -> ValidationMetrics:
    if not seeds:
        raise ValueError("seeds must be non-empty")
    returns: list[float] = []
    lengths: list[int] = []
    successes = 0
    for seed in seeds:
        env.set_options({"episode_seed": int(seed)})
        observation = env.reset()
        total = 0.0
        steps = 0
        done = False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, rewards, dones, infos = env.step(action)
            total += float(rewards[0])
            steps += 1
            done = bool(dones[0])
        successes += infos[0]["outcome"] == "success"
        returns.append(total)
        lengths.append(steps)
    return ValidationMetrics(
        episodes=len(seeds),
        success_rate=successes / len(seeds),
        mean_return=float(np.mean(returns)),
        mean_episode_length=float(np.mean(lengths)),
        seed_first=int(seeds[0]),
        seed_last=int(seeds[-1]),
    )


def _check_frequency(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


class RunCheckpointCallback(BaseCallback):
    def __init__(
        self, run_dir: str | os.PathLike[str], vec_normalize: VecNormalize, checkpoint_freq: int
    ) -> None:
        super().__init__()
        self._run_dir = Path(run_dir)
        self._vec_normalize = vec_normalize
        self._freq = _check_frequency("checkpoint_freq", checkpoint_freq)
        self._bucket = 0

    def _on_training_start(self) -> None:
        self._bucket = self.num_timesteps // self._freq

    def _on_step(self) -> bool:
        bucket = self.num_timesteps // self._freq
        if bucket > self._bucket:
            self._bucket = bucket
            checkpoint = save_checkpoint(
                self.model, self._vec_normalize, self._run_dir, self.num_timesteps
            )
            known = read_manifest(self._run_dir).checkpoints
            update_manifest(
                self._run_dir,
                steps_completed=self.num_timesteps,
                checkpoints=(*known, f"{CHECKPOINT_DIR}/{checkpoint.path.name}"),
            )
        return True


class ValidationCallback(BaseCallback):
    def __init__(
        self,
        run_dir: str | os.PathLike[str],
        validation_env: VecNormalize,
        seeds: Sequence[int],
        eval_freq: int,
    ) -> None:
        super().__init__()
        self._path = Path(run_dir) / CURVE_FILE
        self._env = validation_env
        self._seeds = tuple(seeds)
        self._freq = _check_frequency("eval_freq", eval_freq)
        self._bucket = 0
        self._last_logged = -1

    def _on_training_start(self) -> None:
        self._bucket = self.num_timesteps // self._freq
        if self.num_timesteps == 0:
            self._record()

    def _on_step(self) -> bool:
        bucket = self.num_timesteps // self._freq
        if bucket > self._bucket:
            self._bucket = bucket
            self._record()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps != self._last_logged:
            self._record()

    def _record(self) -> None:
        metrics = evaluate_on_validation(self.model, self._env, self._seeds)
        self._last_logged = self.num_timesteps
        self._path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self._path.exists()
        with open(self._path, "a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(CURVE_COLUMNS)
            writer.writerow(
                [
                    self.num_timesteps,
                    metrics.episodes,
                    metrics.success_rate,
                    metrics.mean_return,
                    metrics.mean_episode_length,
                    metrics.seed_first,
                    metrics.seed_last,
                ]
            )
