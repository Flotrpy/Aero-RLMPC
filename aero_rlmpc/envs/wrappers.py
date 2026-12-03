from __future__ import annotations

from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.controllers.residual import (
    RESIDUAL_ACTION_DIM,
    ResidualConfig,
    combine,
    residual_observation,
)

if TYPE_CHECKING:
    from aero_rlmpc.controllers.mpc import MPCController

ACTION_BOX_LOW = np.array([0.0, -1.0])
ACTION_BOX_HIGH = np.array([1.0, 1.0])


def rescale_action(
    action: ArrayLike,
    low: ArrayLike = ACTION_BOX_LOW,
    high: ArrayLike = ACTION_BOX_HIGH,
) -> NDArray[np.float64]:
    unit = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    lower = np.asarray(low, dtype=np.float64)
    upper = np.asarray(high, dtype=np.float64)
    return lower + 0.5 * (unit + 1.0) * (upper - lower)


class ActionRescaleWrapper(gym.ActionWrapper[Any, NDArray[np.float64], NDArray[np.float64]]):
    def __init__(self, env: gym.Env[Any, NDArray[np.float64]]) -> None:
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, spaces.Box):
            raise TypeError(f"action space must be a Box, got {type(space).__name__}")
        if not (np.all(np.isfinite(space.low)) and np.all(np.isfinite(space.high))):
            raise ValueError("action space bounds must be finite")
        self._low = space.low.astype(np.float64)
        self._high = space.high.astype(np.float64)
        self.action_space = spaces.Box(-1.0, 1.0, shape=space.shape, dtype=np.float64)

    def action(self, action: NDArray[np.float64]) -> NDArray[np.float64]:
        return rescale_action(action, self._low, self._high)


class ResidualActionWrapper(gym.Wrapper[Any, Any, Any, Any]):
    def __init__(
        self,
        env: gym.Env[Any, Any],
        mpc: MPCController,
        config: ResidualConfig | None = None,
    ) -> None:
        super().__init__(env)
        residual = ResidualConfig() if config is None else config
        if not isinstance(residual, ResidualConfig):
            raise TypeError(f"config must be a ResidualConfig, got {type(residual).__name__}")
        self._mpc = mpc
        self._config = residual
        self._beta = residual.beta
        self._u_base: NDArray[np.float64] | None = None
        self._fallback = False
        self._solve_time = 0.0
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(residual.observation_dim,), dtype=np.float64
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(RESIDUAL_ACTION_DIM,), dtype=np.float64)

    @property
    def mpc(self) -> MPCController:
        return self._mpc

    @property
    def config(self) -> ResidualConfig:
        return self._config

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        observation, info = self.env.reset(seed=seed, options=options)
        self._mpc.reset(info["episode_seed"])
        features = self._observe(observation)
        return features, {**info, "u_base": self._u_base, "fallback": self._fallback}

    def step(
        self, action: ArrayLike
    ) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        if self._u_base is None:
            raise RuntimeError("step() called before reset()")
        command, diagnostics = combine(self._u_base, action, self._beta)
        logged = {
            "u_base": diagnostics["u_base"],
            "residual": diagnostics["residual"],
            "scaled_residual": diagnostics["scaled_residual"],
            "fallback": self._fallback,
            "clip_active": diagnostics["clip_active"],
            "non_finite_output": diagnostics["non_finite_output"],
            "mpc_solve_time": self._solve_time,
        }
        self._mpc.set_previous_action(command)
        observation, reward, terminated, truncated, info = self.env.step(command)
        return self._observe(observation), reward, terminated, truncated, {**info, **logged}

    def _observe(self, observation: NDArray[np.float64]) -> NDArray[np.float64]:
        solution = self._mpc.solve(observation)
        self._u_base = solution.action
        self._fallback = solution.fallback_used
        self._solve_time = solution.solve_time
        return residual_observation(
            observation,
            solution.action,
            solution.predicted_next_state,
            solution.fallback_used,
            self._config.include_mpc_features,
        )
