from __future__ import annotations

import math
from dataclasses import dataclass

from aero_rlmpc.atmosphere._checks import require_non_negative, require_positive
from aero_rlmpc.atmosphere.density import require_finite


@dataclass(frozen=True)
class OneMinusCosineGust:
    amplitude: float
    onset: float
    half_duration: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "amplitude", require_finite("amplitude", self.amplitude))
        object.__setattr__(self, "onset", require_non_negative("onset", self.onset))
        object.__setattr__(
            self, "half_duration", require_positive("half_duration", self.half_duration)
        )

    @property
    def end(self) -> float:
        return self.onset + 2.0 * self.half_duration

    def __call__(self, t: float) -> float:
        if not self.onset <= t <= self.end:
            return 0.0
        phase = math.pi * (t - self.onset) / self.half_duration
        return 0.5 * self.amplitude * (1.0 - math.cos(phase))


NO_GUST = OneMinusCosineGust(amplitude=0.0, onset=0.0, half_duration=1.0)
