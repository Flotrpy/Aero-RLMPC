from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.dynamics import STATE_DIM

OBSERVATION_DIM = STATE_DIM + 1


def as_observation(observation: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(observation, dtype=np.float64)
    if array.shape != (OBSERVATION_DIM,):
        raise ValueError(f"observation must have shape ({OBSERVATION_DIM},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("observation must be finite")
    return array


class Controller(ABC):
    @abstractmethod
    def reset(self, seed: int | None = None) -> None: ...

    @abstractmethod
    def act(self, observation: ArrayLike) -> tuple[NDArray[np.float64], dict[str, Any]]: ...
