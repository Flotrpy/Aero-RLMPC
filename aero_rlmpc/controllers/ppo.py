from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from aero_rlmpc.controllers.base import Controller, as_observation
from aero_rlmpc.envs.wrappers import rescale_action
from aero_rlmpc.training.checkpoints import (
    FINAL_DIR,
    MODEL_FILE,
    NORMALIZATION_FILE,
    latest_checkpoint,
)
from aero_rlmpc.utils import ConfigError, validate_seed

RUN_SOURCES = ("final", "latest")


@dataclass(frozen=True, eq=False)
class ObservationNormalizer:
    mean: NDArray[np.float64]
    var: NDArray[np.float64]
    epsilon: float
    clip_obs: float

    def normalize(self, observation: NDArray[np.float64]) -> NDArray[np.float64]:
        scaled = (observation - self.mean) / np.sqrt(self.var + self.epsilon)
        return np.clip(scaled, -self.clip_obs, self.clip_obs)


def load_normalizer(path: str | os.PathLike[str]) -> ObservationNormalizer | None:
    with open(path, "rb") as handle:
        stats = pickle.load(handle)
    if not isinstance(stats, VecNormalize):
        raise TypeError(f"{os.fspath(path)} does not hold VecNormalize statistics")
    if not stats.norm_obs:
        return None
    return ObservationNormalizer(
        mean=np.array(stats.obs_rms.mean, dtype=np.float64),
        var=np.array(stats.obs_rms.var, dtype=np.float64),
        epsilon=float(stats.epsilon),
        clip_obs=float(stats.clip_obs),
    )


class PPOController(Controller):
    def __init__(self, model: PPO, normalizer: ObservationNormalizer | None = None) -> None:
        if not isinstance(model, PPO):
            raise TypeError(f"model must be a PPO model, got {type(model).__name__}")
        if normalizer is not None and not isinstance(normalizer, ObservationNormalizer):
            raise TypeError(
                f"normalizer must be an ObservationNormalizer or None, got "
                f"{type(normalizer).__name__}"
            )
        self._model = model
        self._normalizer = normalizer

    @classmethod
    def from_files(
        cls,
        model_path: str | os.PathLike[str],
        normalization_path: str | os.PathLike[str],
        device: str = "cpu",
    ) -> PPOController:
        return cls(PPO.load(model_path, device=device), load_normalizer(normalization_path))

    @classmethod
    def from_run_dir(
        cls, run_dir: str | os.PathLike[str], source: str = "final", device: str = "cpu"
    ) -> PPOController:
        if source not in RUN_SOURCES:
            raise ValueError(f"source must be one of {list(RUN_SOURCES)}, got {source!r}")
        if source == "final":
            folder = Path(run_dir) / FINAL_DIR
            model_path, normalization_path = folder / MODEL_FILE, folder / NORMALIZATION_FILE
        else:
            checkpoint = latest_checkpoint(run_dir)
            if checkpoint is None:
                raise ConfigError(f"no checkpoint found in {os.fspath(run_dir)}")
            model_path, normalization_path = checkpoint.model_path, checkpoint.normalization_path
        return cls.from_files(model_path, normalization_path, device)

    @property
    def normalizer(self) -> ObservationNormalizer | None:
        return self._normalizer

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            validate_seed(seed)

    def act(self, observation: ArrayLike) -> tuple[NDArray[np.float64], dict[str, Any]]:
        raw = as_observation(observation)
        features = raw if self._normalizer is None else self._normalizer.normalize(raw)
        policy_action, _ = self._model.predict(features, deterministic=True)
        policy_action = np.asarray(policy_action, dtype=np.float64)
        diagnostics = {"policy_action": policy_action.copy(), "normalized_observation": features}
        return rescale_action(policy_action), diagnostics
