from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from aero_rlmpc.atmosphere._checks import require_non_negative, require_positive


class OUTurbulence:
    def __init__(self, sigma: float, time_constant: float, vertical_ratio: float = 0.5) -> None:
        self._sigma = require_non_negative("sigma", sigma)
        self._time_constant = require_positive("time_constant", time_constant)
        self._vertical_ratio = require_non_negative("vertical_ratio", vertical_ratio)
        self._std = np.array([self._sigma, self._vertical_ratio * self._sigma])
        self._value = np.zeros(2)

    @property
    def sigma(self) -> float:
        return self._sigma

    @property
    def time_constant(self) -> float:
        return self._time_constant

    @property
    def vertical_ratio(self) -> float:
        return self._vertical_ratio

    @property
    def value(self) -> NDArray[np.float64]:
        return self._value.copy()

    def reset(self, rng: np.random.Generator) -> None:
        self._value = self._std * rng.standard_normal(2)

    def advance(self, rng: np.random.Generator, dt: float) -> None:
        period = require_positive("dt", dt)
        decay = math.exp(-period / self._time_constant)
        gain = math.sqrt(-math.expm1(-2.0 * period / self._time_constant))
        self._value = decay * self._value + gain * self._std * rng.standard_normal(2)
