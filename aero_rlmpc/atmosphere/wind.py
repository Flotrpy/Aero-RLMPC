from __future__ import annotations

from dataclasses import dataclass

from aero_rlmpc.atmosphere._checks import require_non_negative, require_positive
from aero_rlmpc.atmosphere.density import require_finite


@dataclass(frozen=True)
class PowerLawShear:
    mean_speed: float
    exponent: float
    reference_altitude: float = 1.0
    min_altitude: float = 0.05

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean_speed", require_finite("mean_speed", self.mean_speed))
        object.__setattr__(self, "exponent", require_non_negative("exponent", self.exponent))
        object.__setattr__(
            self,
            "reference_altitude",
            require_positive("reference_altitude", self.reference_altitude),
        )
        object.__setattr__(
            self, "min_altitude", require_positive("min_altitude", self.min_altitude)
        )

    def __call__(self, z: float) -> float:
        ratio = max(float(z), self.min_altitude) / self.reference_altitude
        return self.mean_speed * ratio**self.exponent
