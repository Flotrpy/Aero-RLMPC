from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import ArrayLike, NDArray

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
