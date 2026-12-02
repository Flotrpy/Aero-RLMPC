from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from aero_rlmpc.atmosphere.gusts import OneMinusCosineGust
from aero_rlmpc.atmosphere.turbulence import OUTurbulence
from aero_rlmpc.atmosphere.wind import PowerLawShear


class WindModel:
    def __init__(
        self,
        shear: PowerLawShear,
        turbulence: OUTurbulence,
        gust: OneMinusCosineGust,
        rng: np.random.Generator,
    ) -> None:
        for name, value, expected in (
            ("shear", shear, PowerLawShear),
            ("turbulence", turbulence, OUTurbulence),
            ("gust", gust, OneMinusCosineGust),
            ("rng", rng, np.random.Generator),
        ):
            if not isinstance(value, expected):
                raise TypeError(f"{name} must be {expected.__name__}, got {type(value).__name__}")
        self._shear = shear
        self._turbulence = turbulence
        self._gust = gust
        self._rng = rng
        self._time = 0.0
        turbulence.reset(rng)
        self._held = self._hold()

    @property
    def shear(self) -> PowerLawShear:
        return self._shear

    @property
    def turbulence(self) -> OUTurbulence:
        return self._turbulence

    @property
    def gust(self) -> OneMinusCosineGust:
        return self._gust

    @property
    def time(self) -> float:
        return self._time

    @property
    def held(self) -> NDArray[np.float64]:
        return self._held.copy()

    def __call__(self, z: float) -> NDArray[np.float64]:
        return np.array([self._shear(z) + self._held[0], self._held[1]])

    def advance(self, dt: float) -> None:
        self._turbulence.advance(self._rng, dt)
        self._time += dt
        self._held = self._hold()

    def _hold(self) -> NDArray[np.float64]:
        turbulence = self._turbulence.value
        return np.array([turbulence[0] + self._gust(self._time), turbulence[1]])
