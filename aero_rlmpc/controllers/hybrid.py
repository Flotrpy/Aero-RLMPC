from __future__ import annotations

import os
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from stable_baselines3 import PPO

from aero_rlmpc.controllers.base import Controller, as_observation
from aero_rlmpc.controllers.mpc import MPCController, load_mpc_controller, solution_diagnostics
from aero_rlmpc.controllers.ppo import ObservationNormalizer, load_normalizer, resolve_run_files
from aero_rlmpc.controllers.residual import (
    RESIDUAL_ACTION_DIM,
    ResidualConfig,
    combine,
    residual_observation,
)
from aero_rlmpc.training.train import load_hybrid_run_config
from aero_rlmpc.utils import validate_seed


class HybridController(Controller):
    def __init__(
        self,
        model: PPO,
        normalizer: ObservationNormalizer | None,
        mpc: MPCController,
        config: ResidualConfig,
    ) -> None:
        if not isinstance(model, PPO):
            raise TypeError(f"model must be a PPO model, got {type(model).__name__}")
        if normalizer is not None and not isinstance(normalizer, ObservationNormalizer):
            raise TypeError(
                f"normalizer must be an ObservationNormalizer or None, got "
                f"{type(normalizer).__name__}"
            )
        if not isinstance(mpc, MPCController):
            raise TypeError(f"mpc must be an MPCController, got {type(mpc).__name__}")
        if not isinstance(config, ResidualConfig):
            raise TypeError(f"config must be a ResidualConfig, got {type(config).__name__}")
        if model.observation_space.shape != (config.observation_dim,):
            raise ValueError(
                f"model must observe the {config.observation_dim}-D residual observation, "
                f"got shape {model.observation_space.shape}"
            )
        if model.action_space.shape != (RESIDUAL_ACTION_DIM,):
            raise ValueError(
                f"model must output a {RESIDUAL_ACTION_DIM}-D residual, "
                f"got shape {model.action_space.shape}"
            )
        self._model = model
        self._normalizer = normalizer
        self._mpc = mpc
        self._config = config
        self._beta = config.beta

    @classmethod
    def from_run_dir(
        cls,
        run_dir: str | os.PathLike[str],
        source: str = "final",
        device: str = "cpu",
        config_dir: str | os.PathLike[str] | None = None,
    ) -> HybridController:
        model_path, normalization_path = resolve_run_files(run_dir, source)
        return cls(
            PPO.load(model_path, device=device),
            load_normalizer(normalization_path),
            load_mpc_controller(config_dir),
            load_hybrid_run_config(run_dir).residual,
        )

    @property
    def config(self) -> ResidualConfig:
        return self._config

    @property
    def mpc(self) -> MPCController:
        return self._mpc

    @property
    def normalizer(self) -> ObservationNormalizer | None:
        return self._normalizer

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            validate_seed(seed)
        self._mpc.reset(seed)

    def act(self, observation: ArrayLike) -> tuple[NDArray[np.float64], dict[str, Any]]:
        raw = as_observation(observation)
        solution = self._mpc.solve(raw)
        features = residual_observation(
            raw,
            solution.action,
            solution.predicted_next_state,
            solution.fallback_used,
            self._config.include_mpc_features,
        )
        normalized = features if self._normalizer is None else self._normalizer.normalize(features)
        policy_action, _ = self._model.predict(normalized, deterministic=True)
        policy_action = np.asarray(policy_action, dtype=np.float64)
        action, combined = combine(solution.action, policy_action, self._beta)
        self._mpc.set_previous_action(action)
        diagnostics = {
            **solution_diagnostics(solution),
            **combined,
            "policy_action": policy_action.copy(),
            "residual_observation": features,
            "normalized_observation": normalized,
        }
        return action, diagnostics
